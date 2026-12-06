"""Synthetic suite scoring, bounded schemas, mock endpoints and privacy canaries."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import csv
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from modellab import privacy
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
        legacy = tools.load_cases(document('tools-v1'))
        tool_cases = tools.load_cases(document('tools'))
        reasoning_cases = reasoning.load_cases(document('reasoning'))
        self.assertEqual(len(legacy),12)
        self.assertEqual(len(tool_cases),60)
        self.assertEqual(len(reasoning_cases),12)
        self.assertEqual({case.category for case in tool_cases}, set(privacy.TOOL_CATEGORIES))
        for case in (*legacy, *tool_cases):
            response = GenerationResponse(text='synthetic response', tool_calls=tuple(
                ToolCall(str(index), call['name'], call['arguments']) for index,call in enumerate(reversed(case.expected))))
            self.assertTrue(tools.evaluate(case,response).passed)
            if case.category == 'multiple':
                self.assertIn(len(case.tools), range(4, 9))
            if case.category == 'long_tool_lists':
                self.assertGreaterEqual(len(case.tools), 20)
        for case in reasoning_cases:
            self.assertTrue(reasoning.evaluate(case,GenerationResponse(text=case.answer)).passed)

    def test_multicall_multiplicity_and_extra_calls(self):
        case = tools.load_cases(document('tools-v1'))[4]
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
        value = document('tools-v1')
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

    def test_v2_history_and_tolerance_rules_validate_before_requests(self):
        value = document('tools')
        cases = {case['id']: case for case in value['cases']}
        history = cases['v2-kiln-followup']
        numeric = cases['v2-nested-tolerance']
        changes = (
            {**history, 'history': history['history'][:-1]},
            {**history, 'history': [*history['history'][:-1], {**history['history'][-1], 'tool_call_id': CANARY}]},
            {**history, 'history': history['history'] + history['history'][1:]},
            {**history, 'category': CANARY},
            {key: item for key, item in history.items() if key != 'history'},
        )
        for bad in changes:
            with self.assertRaises(CaseError) as caught:
                tools.load_cases({**value, 'cases': [bad]})
            self.assertNotIn(CANARY, str(caught.exception))
        tolerance = numeric['expected_calls'][0]['tolerances'][0]
        for rules in ([tolerance, tolerance], [{**tolerance, 'absolute': True}], [{**tolerance, 'absolute': -1}],
                      [{**tolerance, 'path': ['curve', 'id']}], [{**tolerance, 'path': ['curve', 'points', False, 'y']}],
                      [{**tolerance, 'path': ['curve', 'points', 2, 'y']}], [{**tolerance, 'absolute': float('nan')}]):
            bad = deepcopy(numeric)
            bad['expected_calls'][0]['tolerances'] = rules
            with self.subTest(rules=rules), self.assertRaises(CaseError):
                tools.load_cases({**value, 'cases': [bad]})

    def test_overlapping_tolerance_windows_find_a_complete_order_independent_match(self):
        row = document('tools')['cases'][0]
        row['category'] = 'parallel'
        expected = row['expected_calls'][0]
        expected['arguments']['tint_fraction'] = 0.3
        expected['tolerances'][0]['absolute'] = 0.1
        row['expected_calls'].append({**expected, 'arguments': {**expected['arguments'], 'tint_fraction': 0.5}})
        case, = tools.load_cases({'schema_version': 2, 'suite': 'tools', 'cases': [row]})
        calls = tuple(ToolCall(str(index), expected['name'], {'tile': 'mica', 'tint_fraction': value})
                      for index, value in enumerate((0.4, 0.2)))
        for ordering in (calls, calls[::-1]):
            self.assertTrue(tools.evaluate(case, GenerationResponse(tool_calls=ordering)).passed)
        self.assertFalse(tools.evaluate(case, GenerationResponse(tool_calls=(calls[1], calls[1]))).passed)

    def test_tolerance_is_per_path_and_does_not_override_schema(self):
        cases = {case.id: case for case in tools.load_cases(document('tools'))}
        case = cases['v2-nested-tolerance']
        expected = case.expected[0]
        for first, second, passes in ((0.3333, 0.9, True), (0.3332, 0.9, False),
                                       (0.3333, 0.90001, False), ('0.3333', 0.9, False)):
            arguments = deepcopy(expected['arguments'])
            arguments['curve']['points'][0]['y'] = first
            arguments['curve']['points'][1]['y'] = second
            self.assertEqual(tools.evaluate(case, GenerationResponse(tool_calls=(
                ToolCall('synthetic-call', expected['name'], arguments),))).passed, passes)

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
        self.cases = document('tools-v1')
        self.modes = {}
        self.tool_responses = {}
        self.calls = []

    def reply(self, route, body):
        self.calls.append((route, body))
        if route == '/v1/models':
            return 200,'application/json',json.dumps({'data':[{'id':'synthetic-model'}]}).encode()
        prompt = body['messages'][-1]['content']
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
            expected = deepcopy(self.tool_responses.get(row['id'], row['expected_calls']))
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
        base = document('tools-v1')['cases']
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

    def test_builtin_tools_command_has_sixty_passing_cases(self):
        self.cases = document('tools')
        code,result,directory = self.execute(builtin=True)
        self.assertEqual(code,0)
        self.assertEqual(result.metrics['case_count'].value,60)
        self.assertEqual(result.metrics['pass_rate'].value,1)
        self.assertEqual(json.loads((directory/'manifest.json').read_text())['suite'], 'tools-v2')
        self.assertEqual(result.settings.engine_options['suite'], 'tools-v2')

    def test_v2_mock_endpoint_pass_and_fail_in_every_category(self):
        value = document('tools')
        selected = {case['category']: case for case in reversed(value['cases'])}
        selected['nested_arrays'] = next(case for case in value['cases'] if case['id'] == 'v2-nested-tolerance')
        rows = []
        invalid_categories = {'enums_bounds', 'type_coercion'}
        for category in privacy.TOOL_CATEGORIES:
            row = selected[category]
            rejected = {**row, 'id': row['id'] + '-fail', 'prompt': row['prompt'] + ' Check the request carefully.'}
            accepted_calls = deepcopy(row['expected_calls'][::-1])
            rejected_calls = deepcopy(row['expected_calls'])
            if category == 'simple':
                accepted_calls[0]['arguments']['tint_fraction'] = 0.3286
                rejected_calls[0]['arguments']['tint_fraction'] = 0.33
            elif category in ('multiple', 'long_tool_lists'):
                rejected_calls[0]['name'] = next(tool['name'] for tool in row['tools'] if tool['name'] != rejected_calls[0]['name'])
            elif category == 'parallel':
                rejected_calls[-1] = rejected_calls[0]
            elif category == 'parallel_multiple':
                rejected_calls.pop()
            elif category in ('irrelevance', 'missing_info'):
                args = {'tray': 'synthetic-tray', 'celsius': 20} if category == 'irrelevance' else {'batch': 'flint', 'count': 6}
                rejected_calls = [{'name': row['tools'][0]['name'], 'arguments': args}]
            elif category == 'nested_arrays':
                accepted_calls[0]['arguments']['curve']['points'][0]['y'] = 0.3333
                rejected_calls[0]['arguments']['curve']['points'].reverse()
            elif category == 'enums_bounds':
                rejected_calls[0]['arguments']['pressure'] = 121
            elif category == 'type_coercion':
                rejected_calls[0]['arguments']['count'] = '42'
            elif category == 'multi_turn':
                rejected_calls[0]['arguments']['reference'] = 'ember-8'
            self.tool_responses[row['id']] = accepted_calls
            self.tool_responses[rejected['id']] = rejected_calls
            rows.extend((row, rejected))
        self.cases = {**value, 'cases': rows}
        code, result, directory = self.execute()
        self.assertEqual(code, 0)
        self.assertEqual(result.metrics['pass_rate'].value, 0.5)
        self.assertEqual(result.metrics['invalid_outputs'].value, len(invalid_categories))
        for category in privacy.TOOL_CATEGORIES:
            expected = {'evaluated_count': 2, 'passed_count': 1, 'pass_rate': 0.5,
                        'invalid_outputs': int(category in invalid_categories)}
            for key, value in expected.items():
                self.assertEqual(result.metrics[f'tools_{category}_{key}'].value, value, category)
        requests = [body for route, body in self.calls if route == '/v1/chat/completions']
        self.assertTrue(all(body['tool_choice'] == 'auto' for body in requests))
        self.assertEqual(len(requests[-3]['tools']), 24)
        earlier, assistant, tool_result, followup = requests[-1]['messages']
        self.assertEqual([msg['role'] for msg in (earlier, assistant, tool_result, followup)],
                         ['user', 'assistant', 'tool', 'user'])
        history_call, = assistant['tool_calls']
        self.assertEqual(history_call['id'], tool_result['tool_call_id'])
        self.assertEqual(history_call['function']['name'], 'lookup_kiln_card')
        self.assertEqual(json.loads(history_call['function']['arguments']), {'card': 'reed card'})
        self.assertEqual(json.loads(tool_result['content'])['active_ref'], 'ember-08')
        for path in directory.iterdir():
            self.assertNotIn('ember-08', path.read_text())
            self.assertNotIn('synthetic-history-', path.read_text())
        with redirect_stdout(StringIO()):
            self.assertEqual(main(['report', '--runs-dir', str(directory.parent)]), 0)
        reader = csv.DictReader(StringIO((directory.parent/'results.csv').read_text()))
        csv_row, = reader
        columns = list(privacy.TOOL_CATEGORY_UNITS)
        self.assertEqual([name for name in reader.fieldnames if name in privacy.TOOL_CATEGORY_UNITS], columns)
        self.assertEqual(csv_row['tools_multi_turn_pass_rate'], '0.5')
        self.assertEqual(csv_row['suite'], 'tools-v2')
        self.assertIn('| Multi turn | 2 | 1 | 0 | 0.5 |', (directory/'report.md').read_text())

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

    def test_builtin_categories_are_reported_below_the_private_threshold(self):
        self.cases = document('tools')
        for row in self.cases['cases'][2:]:
            self.modes[row['id']] = 'http_error'
        code, result, directory = self.execute(builtin=True)
        self.assertEqual(code, 3)
        self.assertEqual(result.sample_count, 2)
        manifest = json.loads((directory/'manifest.json').read_text())
        self.assertEqual(manifest['source'], 'synthetic_builtin')
        self.assertIsNone(manifest['min_count'])
        self.assertTrue(privacy.TOOL_CATEGORY_UNITS.keys() <= result.metrics.keys())
        with redirect_stdout(StringIO()):
            self.assertEqual(main(['report', '--runs-dir', str(directory.parent)]), 0)
        markdown = (directory/'report.md').read_text()
        self.assertIn('| Simple | 2 | 2 | 0 | 1.0 |', markdown)
        self.assertIn('| Multi turn | 0 | 0 | 0 | n/a |', markdown)
        self.assertNotIn('suppressed this group', markdown)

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

    def test_v1_and_v2_runs_keep_distinct_versions_in_report_and_retries(self):
        self.cases['cases'] = self.cases['cases'][:1]
        code, result, directory = self.execute()
        self.assertEqual(code, 0)
        self.assertEqual(result.settings.engine_options['suite'], 'tools-v1')
        self.cases = document('tools')
        self.cases['cases'] = self.cases['cases'][:1]
        source = self.root/'synthetic-cases.json'
        source.write_text(json.dumps(self.cases))
        args = ['run', 'tools', '--model', 'synthetic-model', '--base-url', self.base_url, '--api-key', '',
                '--cases', str(source), '--runs-dir', str(directory.parent)]
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as caught:
            main([*args, '--retry-of', directory.name])
        self.assertEqual(caught.exception.code, 2)
        self.assertEqual(len(list(directory.parent.iterdir())), 1)
        with redirect_stdout(StringIO()):
            self.assertEqual(main(args), 0)
            self.assertEqual(main(['report', '--runs-dir', str(directory.parent)]), 0)
        with (directory.parent/'results.csv').open(newline='', encoding='utf-8') as handle:
            rows = {row['suite']: row for row in csv.DictReader(handle)}
        self.assertEqual(rows['tools-v1']['tools_simple_pass_rate'], '')
        self.assertEqual(rows['tools-v2']['tools_simple_pass_rate'], '1.0')


class HttpSuiteTests(SuiteEndpointCases, unittest.TestCase):
    setUp = endpoint_fixtures.HttpSpeedEndpointTests.setUp
    stop_server = endpoint_fixtures.HttpSpeedEndpointTests.stop_server


if __name__ == '__main__':
    unittest.main()
