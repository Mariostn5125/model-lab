"""Synthetic suite scoring, bounded schemas, mock endpoints and privacy canaries."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from modellab.cli import main
from modellab.domain import Result
from modellab.engines import GenerationResponse, ToolCall
from modellab.suites import reasoning, tools
from modellab.suites.schema import CaseError, check_schema, equal, matches, read_json
import tests.test_speed_endpoint as endpoint_fixtures

ROOT = Path(__file__).resolve().parents[1]
CANARY = 'synthetic-private-canary'


def document(suite):
    return json.loads((ROOT / 'suites' / 'data' / (suite + '.json')).read_text())


class SchemaTests(unittest.TestCase):
    def test_subset_and_type_boundaries(self):
        schema = {'type':'object', 'properties': {
            'name':{'type':'string','minLength':1,'maxLength':4},
            'values':{'type':'array','items':{'type':'integer','minimum':0,'maximum':2}},
            'flag':{'type':'boolean'}, 'note':{'type':'null'}},
            'required':['name','values'], 'additionalProperties':False}
        check_schema(schema)
        good = {'name':'cube','values':[0,2,1.0], 'flag':True, 'note':None}
        self.assertTrue(matches(good,schema))
        for invalid in ({**good,'name':''}, {**good,'name':'longer'}, {**good,'values':[3]},
                        {**good,'values':[True]}, {**good,'flag':1}, {**good,'note':'null'},
                        {**good,'extra':0}, {'name':'cube'}):
            self.assertFalse(matches(invalid,schema))
        self.assertFalse(equal(True,1))
        self.assertTrue(equal(1,1.0))
        self.assertFalse(equal({'flag':True},{'flag':1}))

    def test_unsupported_keywords_fail_recursively_before_run(self):
        for key in ('pattern','$ref','oneOf','format','default','title','minItems'):
            schema = {'type':'object','properties':{'value':{'type':'string',key:'synthetic'}}}
            with self.subTest(key=key), self.assertRaises(CaseError):
                check_schema(schema)
        for schema in ({'type':['string','null']}, {'type':'string','minimum':1},
                       {'type':'object','required':['missing']}, {'type':'object','additionalProperties':{}},
                       {'type':'number','minimum':float('inf')}, {'type':'integer','minimum':True},
                       {'type':'string','minLength':3,'maxLength':2}, {'type':'boolean','enum':[1]},
                       {'type':'integer','enum':[1,1.0]}):
            with self.subTest(schema=schema), self.assertRaises(CaseError):
                check_schema(schema)

    def test_all_builtin_cases_validate_and_exact_answers_pass(self):
        tool_cases = tools.load_cases(document('tools'))
        reasoning_cases = reasoning.load_cases(document('reasoning'))
        self.assertEqual(len(tool_cases),12)
        self.assertEqual(len(reasoning_cases),12)
        for case in tool_cases:
            response = GenerationResponse(text='synthetic response', tool_calls=tuple(
                ToolCall(str(index), call['name'], call['arguments']) for index,call in enumerate(reversed(case.expected))))
            self.assertTrue(tools.evaluate(case,response).passed)
        for case in reasoning_cases:
            self.assertTrue(reasoning.evaluate(case,GenerationResponse(text=case.answer)).passed)

    def test_multicall_multiplicity_and_extra_calls(self):
        case = tools.load_cases(document('tools'))[4]
        one = ToolCall('synthetic-a',case.expected[0]['name'],case.expected[0]['arguments'])
        for calls in ((one,), (one,one), (one,one,one)):
            score = tools.evaluate(case,GenerationResponse(tool_calls=calls))
            self.assertFalse(score.passed)
        self.assertFalse(tools.evaluate(case,GenerationResponse()).passed)

    def test_versioned_reasoning_normalization_is_exact(self):
        self.assertEqual(reasoning.normalize(' YES\n','casefold-v1'),'yes')
        self.assertEqual(reasoning.normalize(' AbC ','trim-v1'),'AbC')
        for value in ('12.00','1.2e1','+12','00012'):
            self.assertEqual(reasoning.normalize(value,'numeric-v1'),reasoning.normalize('12','numeric-v1'))
        for value in ('12 units','answer: 12','NaN','Infinity','1/4','1,000','1e999999999'):
            with self.assertRaises(CaseError):
                reasoning.normalize(value,'numeric-v1')
        case = reasoning.load_cases(document('reasoning'))[-1]
        self.assertFalse(reasoning.evaluate(case,GenerationResponse(text='abc')).passed)
        self.assertFalse(reasoning.evaluate(case,GenerationResponse(text='AbC explanation')).passed)

    def test_case_files_reject_bad_version_unknown_fields_and_references(self):
        value = document('tools')
        for change in ('version','extra','duplicate','bad_expected','keyword'):
            bad = deepcopy(value)
            if change == 'version': bad['schema_version'] = 2
            if change == 'extra': bad['cases'][0]['extra'] = CANARY
            if change == 'duplicate': bad['cases'][1]['id'] = bad['cases'][0]['id']
            if change == 'bad_expected': bad['cases'][0]['expected_calls'][0]['arguments'] = {'item':'unknown'}
            if change == 'keyword': bad['cases'][0]['tools'][0]['parameters']['pattern'] = CANARY
            with self.subTest(change=change), self.assertRaises(CaseError) as caught:
                tools.load_cases(bad)
            self.assertNotIn(CANARY,str(caught.exception))
        bad = document('reasoning')
        bad['cases'][0]['normalization'] = 'future-v99'
        with self.assertRaises(CaseError): reasoning.load_cases(bad)

    def test_duplicate_json_fields_and_oversized_input(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as folder:
            path = Path(folder)/'synthetic.json'
            for raw in ('{"cases":[],"cases":[]}', '{"count":NaN}', '[' * 1100, 'x' * (4*1024*1024+1)):
                path.write_text(raw)
                with self.assertRaises(CaseError): read_json(path)


class SuiteEndpointCases:
    def fixtures(self):
        self.directory = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.cases = document('tools')
        self.modes = {}
        self.calls = []

    def reply(self, route, body):
        self.calls.append((route, body))
        if route == '/v1/models':
            return 200,'application/json',json.dumps({'data':[{'id':'synthetic-model'}]}).encode()
        prompt = body['messages'][0]['content']
        row = next(row for row in self.cases['cases'] if row['prompt'] == prompt)
        mode = self.modes.get(row['id'],'correct')
        if mode == 'http_error': return 500,'application/json',CANARY.encode()
        if self.cases['suite'] == 'reasoning':
            answer = row['answer']
            if mode == 'wrong': answer = 'wrong synthetic answer'
            if mode == 'number_variant': answer = '+1.200e1'
            if mode == 'case_variant': answer = ' YES \n'
            message = {'role':'assistant','content':answer}
        else:
            expected = deepcopy(row['expected_calls'])
            if mode == 'missing': expected = []
            if mode == 'wrong_function': expected = [{'name':'other_function','arguments':{}}]
            if mode == 'schema_violation': expected[0]['arguments'] = {'item':True}
            calls = [{'id':f'synthetic-call-{i}', 'type':'function', 'function':{'name':call['name'],
                     'arguments':'{bad' if mode == 'malformed' else json.dumps(call['arguments'])}} for i,call in enumerate(expected)]
            message = {'role':'assistant','content':'synthetic response', 'tool_calls':calls}
        value = {'choices':[{'index':0,'message':message,'finish_reason':'tool_calls' if message.get('tool_calls') else 'stop'}]}
        return 200,'application/json',json.dumps(value).encode()

    def execute(self, *, builtin=False):
        case_path = self.root/'synthetic-cases.json'
        case_path.write_text(json.dumps(self.cases))
        output = StringIO()
        args = ['run',self.cases['suite'],'--model','synthetic-model','--base-url',self.base_url,
                '--api-key','','--runs-dir',str(self.root/'runs')]
        if not builtin: args += ['--cases',str(case_path)]
        with redirect_stdout(output): code = main(args)
        directory = next((self.root/'runs').iterdir())
        result = Result.from_dict(json.loads((directory/'results.json').read_text())[0])
        for path in directory.iterdir():
            stored = path.read_text()
            self.assertNotIn(CANARY,stored)
            self.assertNotIn(self.base_url,stored)
            self.assertNotIn(str(case_path),stored)
            self.assertNotIn('synthetic-model',stored)
            for row in self.cases['cases']:
                self.assertNotIn(row['id'],stored)
                self.assertNotIn(row['prompt'],stored)
        self.assertNotIn(CANARY,output.getvalue())
        return code,result,directory

    def test_tool_known_scores_and_no_execution(self):
        base = document('tools')['cases']
        rows = [deepcopy(base[0]) for _ in range(5)] + [deepcopy(base[3]),deepcopy(base[4])]
        for index,row in enumerate(rows):
            row['id'] = f'{CANARY}-{index}'
            row['prompt'] += f' Synthetic case {index} {CANARY}.'
            row['tools'].append({'name':'other_function','parameters':{'type':'object','properties':{},'additionalProperties':False}})
        self.cases['cases'] = rows
        for row,mode in zip(rows,('correct','wrong_function','missing','malformed','schema_violation','correct','correct')):
            self.modes[row['id']] = mode
        code,result,_ = self.execute()
        self.assertEqual(code,0)
        values = {name:metric.value for name,metric in result.metrics.items()}
        self.assertEqual(values['evaluated_count'],7)
        self.assertEqual(values['passed_count'],3)
        self.assertEqual(values['wrong_count'],2)
        self.assertEqual(values['invalid_outputs'],2)
        self.assertEqual(values['pass_rate'],3/7)
        self.assertEqual(values['failure_count'],0)
        self.assertTrue(all(body['tool_choice'] == 'auto' for route,body in self.calls if route == '/v1/chat/completions'))

    def test_reasoning_exact_numeric_casefold_and_transport_failure(self):
        self.cases = document('reasoning')
        rows = self.cases['cases']
        self.modes[rows[0]['id']] = 'number_variant'
        self.modes[rows[6]['id']] = 'case_variant'
        self.modes[rows[10]['id']] = 'wrong'
        self.modes[rows[11]['id']] = 'http_error'
        code,result,directory = self.execute()
        self.assertEqual(code,3)
        self.assertEqual(result.metrics['evaluated_count'].value,11)
        self.assertEqual(result.metrics['passed_count'].value,10)
        self.assertEqual(result.metrics['pass_rate'].value,10/11)
        self.assertEqual(result.metrics['failure_count'].value,1)
        self.assertEqual(json.loads((directory/'manifest.json').read_text())['status'],'partial')

    def test_builtin_tools_command_has_twelve_passing_cases(self):
        code,result,_ = self.execute(builtin=True)
        self.assertEqual(code,0)
        self.assertEqual(result.metrics['case_count'].value,12)
        self.assertEqual(result.metrics['pass_rate'].value,1)

    def test_builtin_reasoning_command_has_twelve_passing_cases(self):
        self.cases = document('reasoning')
        code,result,_ = self.execute(builtin=True)
        self.assertEqual(code,0)
        self.assertEqual(result.metrics['case_count'].value,12)
        self.assertEqual(result.metrics['pass_rate'].value,1)

    def test_unsupported_schema_keyword_rejected_without_requests_or_results(self):
        self.cases['cases'][0]['tools'][0]['parameters']['pattern'] = CANARY
        path = self.root/'synthetic-invalid.json'
        path.write_text(json.dumps(self.cases))
        stderr = StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as caught:
            main(['run','tools','--model','synthetic-model','--base-url',self.base_url,'--api-key','',
                  '--cases',str(path),'--runs-dir',str(self.root/'runs')])
        self.assertEqual(caught.exception.code,2)
        self.assertNotIn(CANARY,stderr.getvalue())
        self.assertEqual(self.calls,[])
        self.assertFalse((self.root/'runs').exists())


class MemorySuiteTests(SuiteEndpointCases, unittest.TestCase):
    def setUp(self):
        self.fixtures()
        self.base_url = 'http://example.com'
        transport = patch('modellab.engines.openai.build_opener',return_value=self)
        transport.start()
        self.addCleanup(transport.stop)

    open = endpoint_fixtures.MemorySpeedEndpointTests.open

    def test_interruption_writes_only_partial_aggregate(self):
        reply = self.reply
        generations = 0

        def interrupted_reply(route, body):
            nonlocal generations
            if route == '/v1/chat/completions':
                generations += 1
                if generations == 2:
                    raise KeyboardInterrupt()
            return reply(route, body)

        self.reply = interrupted_reply
        code,result,directory = self.execute()
        self.assertEqual(code,3)
        self.assertEqual(result.metrics['evaluated_count'].value,1)
        self.assertEqual(result.metrics['unattempted_count'].value,11)
        rows = json.loads((directory/'results.json').read_text())
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['case_group_id'],'tools-aggregate')
        self.assertEqual(json.loads((directory/'manifest.json').read_text())['reason_code'],'interrupted')


class HttpSuiteTests(SuiteEndpointCases, unittest.TestCase):
    setUp = endpoint_fixtures.HttpSpeedEndpointTests.setUp
    stop_server = endpoint_fixtures.HttpSpeedEndpointTests.stop_server


if __name__ == '__main__':
    unittest.main()
