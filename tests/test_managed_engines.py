"""Synthetic executable probes and servers, created only inside the workspace."""

from contextlib import redirect_stdout, redirect_stderr
from dataclasses import replace
import hashlib
from io import StringIO
import json
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from modellab.cli import main
from modellab.engines import GenerationRequest, Message, Support, ErrorCode
from modellab.engines.llama_cpp import LlamaCppAdapter, ServerSettings, ServerError, LaunchCode
from modellab.engines.ik_llama_cpp import IkLlamaCppAdapter
from tests.test_engines import MemoryResponse

ROOT = Path(__file__).resolve().parents[1]
HELP = '''--model FNAME  local model
--ctx-size N  context
--host ADDR  bind address
--port N  port
--alias NAME  model alias
--n-gpu-layers N  layers
--tensor-split N,N  fractions
--override-tensor PATTERN=TYPE  tensor placement
--cpu-moe  expert weights on CPU
--cache-type-k TYPE  f16 q8_0 q4_0
--cache-type-v TYPE  f16 q8_0 q4_0
--flash-attn MODE  on off auto
--spec-type TYPE  none mtp
--spec-draft-n-max N  draft count
--jinja  templates
'''
IK_HELP = '''-m FNAME  local model
-c N  context
--host ADDR  bind address
--port N  port
--alias NAME  model alias
-ngl N  layers
-ts N,N  fractions
-ot PATTERN=TYPE  tensor placement
-ctk TYPE  f16 q8_0 q4_0
-ctv TYPE  f16 q8_0 q4_0
-fa  enable flash attention
--no-flash-attn  disable flash attention
--spec-type TYPE  none mtp
--draft-max N  draft count
--jinja  templates
'''
SERVER = r'''
import json, os, signal, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
root = Path(__file__).parent
settings = json.loads((root / 'settings.json').read_text())
if '--version' in sys.argv:
    if settings.get('version_timeout'): time.sleep(10)
    if settings.get('probe_exit'): sys.exit(9)
    if settings.get('huge'): print('x' * 300000)
    else: print(settings.get('version', 'version: 1234 (abcdef12)'))
    sys.exit(0)
if '--help' in sys.argv:
    print(settings['help'])
    sys.exit(0)
(root / 'argv.json').write_text(json.dumps(sys.argv[1:]))
(root / 'pid.json').write_text(json.dumps(os.getpid()))
if settings.get('exit'): sys.exit(17)
if settings.get('ignore_term'):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    (root / 'ready.json').write_text('true')
if settings.get('hang'):
    while True: time.sleep(1)
args = sys.argv[1:]
def get(flag): return args[args.index(flag) + 1]
alias = get('--alias')
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def reply(self, body, status=200):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        try: self.wfile.write(data)
        except BrokenPipeError: pass
    def do_GET(self):
        if self.path == '/health':
            self.reply({'status':'loading' if settings.get('unready') else 'ok'}, 503 if settings.get('unready') else 200)
        elif self.path == '/v1/models': self.reply({'data':[{'id':alias}]})
        else: self.reply({}, 404)
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        if self.path == '/apply-template': self.reply({'prompt':body['messages'][0]['content'] + ' template'})
        elif self.path == '/tokenize': self.reply({'tokens':[0] * len(body['content'].split())})
        else:
            (root / 'request.json').write_text(json.dumps(body))
            size = len(body['messages'][0]['content'].split()) + 1
            self.reply({'choices':[{'index':0,'message':{'role':'assistant','content':'12'},'finish_reason':'length'}],
                        'usage':{'prompt_tokens':size,'completion_tokens':body['max_tokens'],'total_tokens':size+body['max_tokens']},
                        'timings':{'prompt_n':size,'prompt_ms':1000,'predicted_n':body['max_tokens'],'predicted_ms':1000}})
HTTPServer((get('--host'), int(get('--port'))), Handler).serve_forever()
'''


class ManagedTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(dir=ROOT / 'tests')
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.binary = self.root / 'fake server'
        self.binary.write_text('#!' + sys.executable + '\n' + SERVER)
        self.binary.chmod(0o700)
        self.model = self.root / 'synthetic $(not-a-command); model.gguf'
        self.model.write_bytes(b'synthetic model metadata only')
        self.settings = {'help':HELP}
        self.write_settings()

    def write_settings(self):
        (self.root / 'settings.json').write_text(json.dumps(self.settings))

    def adapter(self, cls=LlamaCppAdapter, **kwargs):
        client = cls(self.binary, self.model, probe_timeout=0.8, ready_timeout=kwargs.pop('ready_timeout',0.15), **kwargs)
        self.addCleanup(client.close)
        return client

    def require_loopback(self):
        try:
            with socket.socket() as listener:
                listener.bind(('127.0.0.1',0))
        except PermissionError:
            self.skipTest('loopback sockets prohibited; executable probe and subprocess lifecycle tests still run')

    def assert_reaped(self, process):
        self.assertIsNotNone(process.poll())
        self.assertIsNotNone(process.returncode)

    def test_hash_version_and_argument_arrays(self):
        options = ServerSettings(context_size=12345, n_gpu_layers=-1, tensor_split=(3,1), expert_offload='2-4',
                                 key_cache_type='q8_0', value_cache_type='q4_0', flash_attention='on', speculative_tokens=7)
        client = self.adapter(settings=options)
        self.assertEqual(client.binary_sha256, hashlib.sha256(self.binary.read_bytes()).hexdigest())
        self.assertEqual(client.version,'1234')
        self.assertEqual(client.revision,'abcdef12')
        args = client.build_arguments(23456, mtp_enabled=True)
        self.assertEqual(args[0],str(self.binary))
        self.assertIn(str(self.model),args)
        self.assertEqual(args[args.index('--ctx-size')+1],'12345')
        self.assertEqual(args[args.index('--host')+1],'127.0.0.1')
        self.assertEqual(args[args.index('--n-gpu-layers')+1],'-1')
        self.assertEqual(args[args.index('--tensor-split')+1],'3,1')
        self.assertEqual(args[args.index('--cache-type-k')+1],'q8_0')
        self.assertEqual(args[args.index('--cache-type-v')+1],'q4_0')
        self.assertEqual(args[args.index('--flash-attn')+1],'on')
        self.assertEqual(args[args.index('--spec-type')+1],'mtp')
        self.assertEqual(args[args.index('--spec-draft-n-max')+1],'7')
        self.assertEqual(args[args.index('--override-tensor')+1],r'^blk\.(2|3|4)\.ffn_(gate|up|down)_exps\..*=CPU')
        self.assertFalse((self.root/'argv.json').exists())
        public = json.dumps(client.provenance())
        self.assertNotIn(str(self.binary),public)
        self.assertNotIn(str(self.model),public)
        self.assertNotIn('127.0.0.1',public)

    def test_cpu_moe_and_override_fallback_are_help_gated(self):
        client = self.adapter(settings=ServerSettings(expert_offload='all'))
        self.assertIn('--cpu-moe',client.build_arguments(1))
        self.settings['help'] = HELP.replace('--cpu-moe  expert weights on CPU\n','')
        self.write_settings()
        client = self.adapter(settings=ServerSettings(expert_offload='all'))
        self.assertIn('--override-tensor',client.build_arguments(1))
        self.settings['help'] = self.settings['help'].replace('--override-tensor PATTERN=TYPE  tensor placement\n','')
        self.write_settings()
        with self.assertRaises(ServerError) as caught: self.adapter(settings=ServerSettings(expert_offload='all'))
        self.assertEqual(caught.exception.code,LaunchCode.UNSUPPORTED_OPTION)

    def test_ik_dialect_is_separate_and_never_uses_upstream_mode_syntax(self):
        self.settings['help'] = IK_HELP
        self.write_settings()
        options = ServerSettings(flash_attention='on', key_cache_type='f16', value_cache_type='q8_0', expert_offload='all')
        client = self.adapter(IkLlamaCppAdapter,settings=options)
        args = client.build_arguments(1,mtp_enabled=True)
        self.assertIn('-fa',args)
        self.assertNotIn('on',args)
        self.assertIn('-ctk',args)
        self.assertIn('-ctv',args)
        self.assertIn('-ot',args)
        self.assertIn('--draft-max',args)
        self.assertNotIn('--spec-draft-n-max',args)
        self.assertEqual(client.provenance()['family'],'ik_llama.cpp')
        with self.assertRaises(ServerError): self.adapter(IkLlamaCppAdapter,settings=replace(options,flash_attention='auto'))
        self.settings['help'] = HELP
        self.write_settings()
        with self.assertRaises(ServerError): self.adapter(IkLlamaCppAdapter,settings=options)

    def test_missing_options_and_unknown_mtp_are_declared_unsupported(self):
        self.settings['help'] = '\n'.join(line for line in HELP.splitlines() if not line.startswith(('--spec','--cache','--jinja')))
        self.write_settings()
        client = self.adapter()
        self.assertEqual(client.capabilities.mtp_control,Support.UNSUPPORTED)
        self.assertEqual(client.capabilities.cache_type_control,Support.UNSUPPORTED)
        self.assertEqual(client.capabilities.tool_calls,Support.UNSUPPORTED)
        request = GenerationRequest(client.model_id,(Message('user','synthetic'),),mtp_enabled=True)
        self.assertEqual(client.preflight(request).error,ErrorCode.UNSUPPORTED_FEATURE)
        self.assertEqual(client.generate(request).error,ErrorCode.UNSUPPORTED_FEATURE)
        self.assertIsNone(client._process)
        with self.assertRaises(ServerError): self.adapter(settings=ServerSettings(key_cache_type='q8_0'))

    def test_unknown_version_is_not_persisted_as_raw_text(self):
        self.settings['version'] = 'synthetic-private-canary http://example.com'
        self.write_settings()
        client = self.adapter()
        self.assertIsNone(client.version)
        self.assertNotIn('synthetic-private-canary',json.dumps(client.provenance()))

    def test_probe_nonzero_timeout_and_output_limit(self):
        for setting,code in (('probe_exit',LaunchCode.PROBE_FAILED),('version_timeout',LaunchCode.PROBE_TIMEOUT),
                             ('huge',LaunchCode.PROBE_TOO_LARGE)):
            self.settings = {'help':HELP,setting:True}
            self.write_settings()
            with self.subTest(setting=setting), self.assertRaises(ServerError) as caught:
                self.adapter()
            self.assertEqual(caught.exception.code,code)

    def test_changed_binary_is_rejected_before_launch(self):
        client = self.adapter()
        self.binary.write_text(self.binary.read_text()+'\n# synthetic change\n')
        with self.assertRaises(ServerError) as caught: client.start()
        self.assertEqual(caught.exception.code,LaunchCode.BINARY_CHANGED)

    def test_timeout_nonzero_and_cancellation_reap_real_processes_without_sockets(self):
        for mode,code in (('hang',LaunchCode.READY_TIMEOUT),('exit',LaunchCode.SERVER_EXITED)):
            self.settings = {'help':HELP,mode:True}
            self.write_settings()
            client = self.adapter()
            processes = []
            real = subprocess.Popen
            def spawn(*args,**kwargs):
                process = real(*args,**kwargs)
                processes.append(process)
                return process
            with patch.object(client,'_free_port',return_value=23456), patch.object(client,'_health',return_value=False), patch('modellab.engines.llama_cpp.subprocess.Popen',side_effect=spawn):
                with self.assertRaises(ServerError) as caught: client.start()
            self.assertEqual(caught.exception.code,code)
            self.assert_reaped(processes[0])
            self.assertIsNone(client._process)
        self.settings = {'help':HELP,'hang':True}
        self.write_settings()
        client = self.adapter()
        processes = []
        with patch.object(client,'_free_port',return_value=23456), patch.object(client,'_health',side_effect=KeyboardInterrupt), patch('modellab.engines.llama_cpp.subprocess.Popen',side_effect=spawn):
            with self.assertRaises(KeyboardInterrupt): client.start()
        self.assert_reaped(processes[0])

    def test_close_reaps_process_and_restores_signal_handler(self):
        self.settings['hang'] = True
        self.write_settings()
        client = self.adapter()
        previous = signal.getsignal(signal.SIGTERM)
        with client:
            with patch.object(client,'_free_port',return_value=23456), patch.object(client,'_health',return_value=True):
                client.start()
            process = client._process
            self.assertIsNone(process.poll())
        self.assert_reaped(process)
        self.assertEqual(signal.getsignal(signal.SIGTERM),previous)
        client.close()
        self.assertEqual(client.generate(GenerationRequest(client.model_id,(Message('user','synthetic'),))).error,ErrorCode.CLOSED)

    def test_preflight_launch_failure_is_a_sanitized_error(self):
        client = self.adapter()
        with patch.object(client,'start',side_effect=ServerError(LaunchCode.READY_TIMEOUT)):
            result = client.preflight(GenerationRequest(client.model_id,(Message('user','synthetic-private-canary'),)))
        self.assertEqual(result.error,ErrorCode.TIMEOUT)
        self.assertNotIn('synthetic-private-canary',repr(result))
        self.assertEqual(client.provenance()['last_error'],LaunchCode.READY_TIMEOUT)

    def test_health_status_and_absolute_deadline_with_trickling_bytes(self):
        client = self.adapter()

        class Connection:
            def __init__(inner, chunks): inner.chunks = iter(chunks)
            def __enter__(inner): return inner
            def __exit__(inner,*args): pass
            def settimeout(inner,value): self.assertGreater(value,0)
            def sendall(inner,value): self.assertIn(b'GET /health',value)
            def recv(inner,size): return next(inner.chunks,b'')

        for line,ready in ((b'HTTP/1.1 200 OK\r\n',True),(b'HTTP/1.0 503 Loading\r\n',False),
                           (b'HTTP/1.1 302 Found\r\n',False),(b'x'*1024,False)):
            with patch('modellab.engines.llama_cpp.socket.create_connection',return_value=Connection([line])):
                self.assertEqual(client._health(23456,1),ready)
        with patch('modellab.engines.llama_cpp.socket.create_connection',return_value=Connection([b'H',b'T'])), patch('modellab.engines.llama_cpp.monotonic',side_effect=[0,0.01,0.02,0.11]):
            self.assertFalse(client._health(23456,0.1))

    def test_http_ready_generate_restart_and_cleanup(self):
        self.require_loopback()
        client = self.adapter(request_timeout=1,ready_timeout=2)
        request = GenerationRequest(client.model_id,(Message('user','synthetic prompt'),),max_tokens=4,mtp_enabled=False)
        with client:
            self.assertTrue(client.preflight(request).ok)
            first = client._process
            self.assertTrue(client.generate(request).ok)
            self.assertTrue(client.preflight(replace(request,mtp_enabled=True)).ok)
            self.assert_reaped(first)
            second = client._process
            self.assertTrue(client.generate(replace(request,mtp_enabled=True)).ok)
            self.assertEqual(json.loads((self.root/'request.json').read_text())['cache_prompt'],False)
            self.assertEqual(client.tokenize('synthetic prompt').count,3)
        self.assert_reaped(second)

    def test_http_health_loading_reaches_readiness_timeout(self):
        self.require_loopback()
        self.settings['unready'] = True
        self.write_settings()
        client = self.adapter(ready_timeout=0.4)
        with self.assertRaises(ServerError) as caught: client.start()
        self.assertEqual(caught.exception.code,LaunchCode.READY_TIMEOUT)
        self.assertIsNone(client._process)

    def test_sigterm_cancellation_and_kill_escalation(self):
        self.settings.update(hang=True,ignore_term=True)
        self.write_settings()
        client = self.adapter(ready_timeout=2)
        previous = signal.getsignal(signal.SIGTERM)
        with self.assertRaises(KeyboardInterrupt):
            with client:
                with patch.object(client,'_free_port',return_value=23456), patch.object(client,'_health',side_effect=lambda *args: (self.root/'ready.json').exists()):
                    client.start()
                process = client._process
                signal.getsignal(signal.SIGTERM)(signal.SIGTERM,None)
        self.assert_reaped(process)
        self.assertEqual(signal.getsignal(signal.SIGTERM),previous)

    def test_cli_speed_manifest_records_binary_identity(self):
        self.require_loopback()
        output = StringIO()
        with redirect_stdout(output):
            code = main(['run','speed','--engine','llamacpp','--binary',str(self.binary),'--model',str(self.model),
                         '--contexts','8','--output-tokens','4','--model-context-limit','12','--warmups','0','--repeats','1',
                         '--non-streaming','--runs-dir',str(self.root/'runs'),'--ready-timeout','2'])
        self.assertEqual(code,0)
        directory = next((self.root/'runs').iterdir())
        manifest = json.loads((directory/'manifest.json').read_text())
        self.assertEqual(manifest['engine']['binary_sha256'],hashlib.sha256(self.binary.read_bytes()).hexdigest())
        self.assertEqual(manifest['engine']['version'],'1234')
        self.assertEqual(manifest['engine']['mtp_modes_started'],['off','on'])
        self.assertNotIn(str(self.binary),json.dumps(manifest))
        self.assertNotIn(str(self.model),json.dumps(manifest))
        self.assertNotIn(str(self.model),output.getvalue())

    def test_cli_reasoning_and_tools_managed_paths(self):
        self.require_loopback()
        self.settings['help'] = IK_HELP
        self.write_settings()
        for suite in ('reasoning','tools'):
            with redirect_stdout(StringIO()):
                code = main(['run',suite,'--engine','ik_llamacpp','--binary',str(self.binary),'--model',str(self.model),
                             '--runs-dir',str(self.root/suite),'--ready-timeout','2'])
            self.assertEqual(code,0)  # Wrong answers are completed evaluations.
            manifest = json.loads((next((self.root/suite).iterdir())/'manifest.json').read_text())
            self.assertEqual(manifest['engine']['family'],'ik_llama.cpp')

    def test_invalid_cli_and_settings(self):
        for settings in ({'context_size':0},{'tensor_split':(0,0)},{'tensor_split':(float('nan'),)},
                         {'expert_offload':'4-2'},{'key_cache_type':'unknown'},{'speculative_tokens':0}):
            with self.assertRaises(ServerError): ServerSettings(**settings)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as caught:
            main(['run','tools','--engine','llamacpp','--model',str(self.model)])
        self.assertEqual(caught.exception.code,2)

    def test_cli_manifest_and_process_cleanup_with_memory_transport(self):
        self.settings['hang'] = True
        self.write_settings()
        requests, processes = [], []
        real = subprocess.Popen

        def spawn(*args,**kwargs):
            self.assertIs(kwargs['shell'],False)
            self.assertIsInstance(args[0],list)
            process = real(*args,**kwargs)
            processes.append(process)
            return process

        class Transport:
            def open(inner, request, timeout):
                if request.data is None:
                    value = {'data':[{'id':'modellab-local'}]}
                else:
                    body = json.loads(request.data)
                    if request.full_url.endswith('/apply-template'):
                        value = {'prompt':body['messages'][0]['content'] + ' template'}
                    elif request.full_url.endswith('/tokenize'):
                        value = {'tokens':[0] * len(body['content'].split())}
                    else:
                        requests.append(body)
                        size = len(body['messages'][0]['content'].split()) + 1
                        value = {'choices':[{'message':{'content':'12'},'finish_reason':'length'}],
                                 'usage':{'prompt_tokens':size,'completion_tokens':4,'total_tokens':size+4}}
                return MemoryResponse(json.dumps(value).encode(),200,'application/json')

        with patch('modellab.engines.openai.build_opener',return_value=Transport()), patch.object(LlamaCppAdapter,'_free_port',return_value=23456), patch.object(LlamaCppAdapter,'_health',return_value=True), patch('modellab.engines.llama_cpp.subprocess.Popen',side_effect=spawn), redirect_stdout(StringIO()):
            code = main(['run','speed','--engine','llamacpp','--binary',str(self.binary),'--model',str(self.model),
                         '--contexts','8','--output-tokens','4','--model-context-limit','12','--warmups','0','--repeats','1',
                         '--non-streaming','--runs-dir',str(self.root/'runs')])
        self.assertEqual(code,0)
        self.assertEqual(len(requests),2)
        self.assertTrue(all(request['cache_prompt'] is False for request in requests))
        self.assertTrue(all(process.poll() is not None for process in processes))
        manifest = json.loads((next((self.root/'runs').iterdir())/'manifest.json').read_text())
        self.assertEqual(manifest['engine']['binary_sha256'],hashlib.sha256(self.binary.read_bytes()).hexdigest())
        self.assertEqual(manifest['engine']['mtp_modes_started'],['off','on'])
        self.assertEqual(manifest['engine']['launch_count'],2)
        self.assertNotIn(str(self.model),json.dumps(manifest))


if __name__ == '__main__': unittest.main()
