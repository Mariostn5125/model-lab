"""Synthetic unknown-build and GPU executables; no real GPU/service is queried."""

from contextlib import redirect_stdout, redirect_stderr
from dataclasses import replace
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from modellab.cli import main
from modellab.config import load_profile
from modellab.engines import GenerationRequest, Message, Support, ErrorCode, ServerSettings
from modellab.engines.gpu_probe import Verification, probe_gpus, check_v100
from modellab.engines.strata import StrataAdapter, ForkConfig, load_fork_config
from modellab.engines.vllm import OneCatVLLMAdapter, VLLMSettings
from modellab.engines.llama_cpp import LlamaCppAdapter, ServerError, LaunchCode
from tests.test_engines import MemoryResponse
from tests.test_managed_engines import HELP

ROOT = Path(__file__).resolve().parents[1]
PIN = 'synthetic-fork@abcdef12'
VERSION = 'version: 1234 (abcdef12)\nfork_id: '+PIN+'\nbuild_architectures: sm_70\nbuild_cuda_target: 12.9'
SERVE_HELP = '''usage: synthetic serve [options] model_tag
positional arguments:
  model_tag  Local model directory
options:
--host ADDR  loopback binding
--port N  listening port
--served-model-name NAME  model alias
--max-model-len N  context allocation
--gpu-memory-utilization FRACTION  device memory fraction
--tensor-parallel-size N  number of devices
--kv-cache-dtype TYPE  auto fp8 fp8_e4m3 fp8_e5m2
--speculative-config JSON  method mtp num_speculative_tokens; null disables speculation
--enable-auto-tool-choice  tools enabled
--tool-call-parser NAME  hermes
'''
BINARY = r'''
import json, os, sys, time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
root=Path(__file__).parent
settings=json.loads((root/'build.json').read_text())
if '--version' in sys.argv:
    print(settings['version']); sys.exit(0)
if '--help' in sys.argv:
    print(settings['serve_help'] if 'serve' in sys.argv else settings['help']); sys.exit(0)
(root/'argv.json').write_text(json.dumps(sys.argv[1:]))
if settings.get('exit'): sys.exit(17)
if settings.get('hang'):
    while True: time.sleep(1)
args=sys.argv[1:]
def get(flag): return args[args.index(flag)+1]
alias=get('--served-model-name' if 'serve' in args else '--alias')
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def reply(self,value,status=200):
        data=json.dumps(value).encode()
        try:
            self.send_response(status)
            self.send_header('Content-Type','application/json')
            self.send_header('Content-Length',str(len(data)))
            self.end_headers(); self.wfile.write(data)
        except (BrokenPipeError,ConnectionResetError): pass
    def do_GET(self):
        if self.path=='/health': self.reply({'status':'ok'})
        elif self.path=='/v1/models': self.reply({'data':[{'id':alias}]})
        else: self.reply({},404)
    def do_POST(self):
        body=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        (root/'request.json').write_text(json.dumps(body))
        self.reply({'choices':[{'message':{'content':'12'},'finish_reason':'length'}],
                    'usage':{'prompt_tokens':8,'completion_tokens':4,'total_tokens':12}})
HTTPServer((get('--host'),int(get('--port'))),Handler).serve_forever()
'''
SMI = r'''
import json,sys,time
from pathlib import Path
root=Path(__file__).parent
settings=json.loads((root/'gpu.json').read_text())
(root/'smi_argv.json').write_text(json.dumps(sys.argv[1:]))
if settings.get('hang'): time.sleep(10)
if settings.get('exit'): sys.exit(2)
if sys.argv[1:] == ['--version']:
    print(settings['version'])
elif sys.argv[1:] == ['--query-gpu=index,name,compute_cap,memory.total,driver_version','--format=csv,noheader,nounits']:
    print(settings['csv'])
else: sys.exit(3)
'''


class ForkTests(unittest.TestCase):
    def setUp(self):
        self.folder=tempfile.TemporaryDirectory(dir=ROOT/'tests')
        self.addCleanup(self.folder.cleanup)
        self.root=Path(self.folder.name)
        self.binary=self.root/'synthetic launcher'
        self.binary.write_text('#!'+sys.executable+'\n'+BINARY)
        self.binary.chmod(0o700)
        self.smi=self.root/'fake-nvidia-smi'
        self.smi.write_text('#!'+sys.executable+'\n'+SMI)
        self.smi.chmod(0o700)
        self.model=self.root/'synthetic model'
        self.model.write_text('synthetic model only')
        self.build={'version':VERSION,'help':HELP,'serve_help':SERVE_HELP}
        self.gpu={'csv':'0, Tesla V100 synthetic, 7.0, 32768, 575.00','version':'CUDA Version : 12.9'}
        self.save()
        environment=patch.dict(os.environ,{},clear=True)
        environment.start()
        self.addCleanup(environment.stop)

    def save(self):
        (self.root/'build.json').write_text(json.dumps(self.build))
        (self.root/'gpu.json').write_text(json.dumps(self.gpu))

    def adapter(self, cls=StrataAdapter, **kwargs):
        if cls is OneCatVLLMAdapter:
            self.build['help']='usage: synthetic [command]\n  serve  Start a local server'
            self.save()
        client=cls(self.binary,self.model,fork_config=kwargs.pop('fork_config',ForkConfig(PIN)),
                   nvidia_smi=kwargs.pop('nvidia_smi',self.smi),probe_timeout=kwargs.pop('probe_timeout',1),
                   ready_timeout=kwargs.pop('ready_timeout',0.15),**kwargs)
        self.addCleanup(client.close)
        return client

    def request(self,client):
        return GenerationRequest(client.model_id,(Message('user','synthetic prompt'),),max_tokens=4)

    def test_gpu_probe_exact_bytes_and_driver_cuda(self):
        inventory=probe_gpus(self.smi)
        self.assertEqual(inventory.status,Verification.VERIFIED)
        self.assertEqual(inventory.devices[0].architecture,'sm_70')
        self.assertEqual(inventory.devices[0].memory_total_bytes,34359738368)
        self.assertEqual(inventory.devices[0].driver_version,'575.00')
        self.assertEqual(inventory.driver_cuda_ceiling,'12.9')
        self.assertEqual(json.loads((self.root/'smi_argv.json').read_text()),['--version'])
        self.assertTrue(check_v100(inventory,build_architectures=('sm_70',),build_cuda_target='12.9').ok)

    def test_missing_smi_is_unverified_and_never_launches(self):
        for cls in (StrataAdapter,OneCatVLLMAdapter):
            client=self.adapter(cls,nvidia_smi=self.root/'missing')
            result=client.preflight(self.request(client))
            self.assertFalse(result.ok)
            self.assertEqual(result.verification,Verification.UNVERIFIED)
            self.assertIn('nvidia_smi_missing',result.reason_codes)
            self.assertEqual(client.generate(self.request(client)).error,ErrorCode.MISSING_METRICS)
            with self.assertRaises(ServerError): client.start()
            self.assertIsNone(client._process)

    def test_sm70_absent_and_old_driver_rejected(self):
        for csv,version,reason in (('0, synthetic GPU, 8.9, 16384, 575.00','12.9','device_sm70_absent'),
                                   ('0, synthetic V100, 7.0, 32768, 570.00','12.8','driver_cuda_too_old')):
            self.gpu.update(csv=csv,version='CUDA Version : '+version)
            self.save()
            client=self.adapter()
            result=client.preflight(self.request(client))
            self.assertEqual(result.verification,Verification.REJECTED)
            self.assertIn(reason,result.reason_codes)
            self.assertFalse(result.ok)
            self.assertIsNone(client._process)

    def test_pinned_id_digest_and_build_constraints_mismatch(self):
        for version,config,reason in (
                (VERSION.replace(PIN,'different-fork@abcdef12'),ForkConfig(PIN),'pinned_fork_id_mismatch'),
                (VERSION,ForkConfig(PIN,expected_binary_sha256='0'*64),'pinned_binary_digest_mismatch'),
                (VERSION.replace('sm_70','sm_80'),ForkConfig(PIN),'build_missing_sm70'),
                (VERSION.replace('12.9','12.8'),ForkConfig(PIN),'build_cuda_target_mismatch')):
            self.build['version']=version; self.save()
            for cls in (StrataAdapter,OneCatVLLMAdapter):
                # Restore Strata root help after exercising the serve launcher.
                self.build['help']=HELP; self.save()
                client=self.adapter(cls,fork_config=config)
                result=client.preflight(self.request(client))
                self.assertEqual(result.verification,Verification.REJECTED)
                self.assertIn(reason,result.reason_codes)
                self.assertIsNone(client._process)

    def test_missing_build_evidence_is_unverified_and_digest_pin_can_supply_it(self):
        self.build['version']='version: 1234 (abcdef12)'; self.save()
        client=self.adapter()
        check=client.verify_v100()
        self.assertEqual(check.status,Verification.UNVERIFIED)
        self.assertIn('fork_identity_unverified',check.reasons)
        self.assertIn('build_architectures_unknown',check.reasons)
        pinned=ForkConfig(PIN,hashlib.sha256(self.binary.read_bytes()).hexdigest(),('sm_70',),'12.9')
        client=self.adapter(fork_config=pinned)
        self.assertTrue(client.verify_v100().ok)
        self.assertEqual(client.provenance()['fork_build']['build_evidence'],'digest_pinned_configuration')

    def test_gpu_query_failure_malformed_data_and_missing_cuda_stay_unverified(self):
        for change in ({'exit':True},{'csv':'malformed'},{'csv':'0, synthetic, 7.0, N/A, 575.00'},
                       {'version':'CUDA version unknown'}, {'csv':'0, synthetic, 7.0, 32768, invalid'}):
            original=dict(self.gpu); self.gpu.update(change); self.save()
            self.assertEqual(probe_gpus(self.smi).status,Verification.UNVERIFIED)
            self.gpu=original
        self.gpu['hang']=True; self.save()
        self.assertEqual(probe_gpus(self.smi,timeout=0.05).status,Verification.UNVERIFIED)

    def test_visible_devices_and_profile_requirements(self):
        self.gpu['csv']='0, synthetic RTX, 8.9, 16384, 575.00\n1, synthetic V100, 7.0, 32768, 575.00'
        self.gpu['version']='CUDA Version : 13.0'; self.save()
        with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'0'}):
            self.assertIn('device_sm70_absent',self.adapter().verify_v100().reasons)
        with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'1'}):
            client=self.adapter(profile=load_profile(ROOT/'profiles/v100-32g-pcie.toml'))
            self.assertTrue(client.verify_v100().ok)
            self.assertEqual(client.verify_v100().inventory.devices[0].index,1)
        with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'synthetic-uuid'}):
            self.assertIn('gpu_visibility_unresolved',self.adapter().verify_v100().reasons)
        client=self.adapter(profile=load_profile(ROOT/'profiles/rtx4080super-16g.toml'))
        self.assertIn('profile_missing_sm70',client.verify_v100().reasons)

    def test_strata_own_flag_map_and_unsupported_option(self):
        client=self.adapter(settings=ServerSettings(context_size=8192,key_cache_type='q8_0',flash_attention='on'))
        args=client.build_arguments(12345)
        self.assertEqual(client.family,'strata')
        self.assertEqual(args[args.index('--cache-type-k')+1],'q8_0')
        self.build['help']=HELP.replace('--cache-type-k TYPE  f16 q8_0 q4_0\n',''); self.save()
        with self.assertRaises(ServerError) as caught: self.adapter(settings=ServerSettings(key_cache_type='q8_0'))
        self.assertEqual(caught.exception.code,LaunchCode.UNSUPPORTED_OPTION)

    def test_vllm_serve_arrays_and_speculative_json(self):
        options=VLLMSettings(0.8,1,'fp8','hermes')
        client=self.adapter(OneCatVLLMAdapter,serve_settings=options,settings=ServerSettings(context_size=8192,speculative_tokens=5))
        args=client.build_arguments(12345,mtp_enabled=True)
        self.assertEqual(args[:3],[str(self.binary),'serve',str(self.model)])
        for flag,value in (('--max-model-len','8192'),('--gpu-memory-utilization','0.8'),('--tensor-parallel-size','1'),
                           ('--kv-cache-dtype','fp8'),('--host','127.0.0.1'),('--tool-call-parser','hermes')):
            self.assertEqual(args[args.index(flag)+1],value)
        self.assertEqual(json.loads(args[args.index('--speculative-config')+1]),{'method':'mtp','num_speculative_tokens':5})
        off=client.build_arguments(12345,mtp_enabled=False)
        self.assertEqual(off[off.index('--speculative-config')+1],'null')
        self.assertEqual(client.capabilities.disable_prompt_cache,Support.UNSUPPORTED)
        self.assertNotIn('--ctx-size',args)
        self.assertIsNone(client.tokenize('synthetic'))

    def test_vllm_does_not_invent_missing_flags_or_speculation_schema(self):
        self.build['serve_help']=SERVE_HELP.replace('--gpu-memory-utilization FRACTION  device memory fraction\n','')
        with self.assertRaises(ServerError): self.adapter(OneCatVLLMAdapter,serve_settings=VLLMSettings(gpu_memory_utilization=0.9))
        self.build['serve_help']=SERVE_HELP.replace('method mtp num_speculative_tokens; null disables speculation','arbitrary JSON')
        client=self.adapter(OneCatVLLMAdapter)
        self.assertEqual(client.capabilities.mtp_control,Support.UNSUPPORTED)
        result=client.preflight(replace(self.request(client),mtp_enabled=True))
        self.assertEqual(result.error,ErrorCode.UNSUPPORTED_FEATURE)
        self.assertIsNone(client._process)
        with self.assertRaises(ServerError): self.adapter(OneCatVLLMAdapter,settings=ServerSettings(n_gpu_layers=5))
        with self.assertRaises(ServerError): self.adapter(OneCatVLLMAdapter,serve_settings=VLLMSettings(kv_cache_dtype='q8_0'))

    def test_readiness_timeout_and_cancellation_reap_both_forks(self):
        self.build['hang']=True; self.save()
        for cls in (StrataAdapter,OneCatVLLMAdapter):
            self.build['help']=HELP; self.save()
            client=self.adapter(cls)
            client.verify_v100()
            processes=[]; real=subprocess.Popen
            def spawn(*args,**kwargs):
                process=real(*args,**kwargs); processes.append(process); return process
            with patch.object(client,'_free_port',return_value=23456), patch.object(client,'_health',return_value=False), patch('subprocess.Popen',side_effect=spawn):
                with self.assertRaises(ServerError) as caught: client.start()
            self.assertEqual(caught.exception.code,LaunchCode.READY_TIMEOUT)
            self.assertTrue(all(process.poll() is not None for process in processes))
            processes.clear()
            with patch.object(client,'_free_port',return_value=23456), patch.object(client,'_health',side_effect=KeyboardInterrupt), patch('subprocess.Popen',side_effect=spawn):
                with self.assertRaises(KeyboardInterrupt): client.start()
            self.assertTrue(all(process.poll() is not None for process in processes))

    def test_nonzero_server_exit_and_binary_change(self):
        self.build['exit']=True; self.save()
        for cls in (StrataAdapter,OneCatVLLMAdapter):
            self.build['help']=HELP; self.save()
            client=self.adapter(cls,ready_timeout=2)
            with patch.object(client,'_free_port',return_value=23456), patch.object(client,'_health',return_value=False):
                result=client.preflight(self.request(client))
            self.assertEqual(result.error,ErrorCode.SERVER_ERROR)
            self.assertEqual(client.last_error,LaunchCode.SERVER_EXITED)
            self.assertIsNone(client._process)
            original=self.binary.read_bytes()
            self.binary.write_bytes(original+b'\n# synthetic change\n')
            try:
                with self.assertRaises(ServerError) as caught: client.start()
                self.assertEqual(caught.exception.code,LaunchCode.BINARY_CHANGED)
            finally:
                self.binary.write_bytes(original)

    def test_cli_forks_all_suites_with_memory_transport_and_real_children(self):
        self.build['hang']=True; self.save()
        config=self.root/'fork.toml'; config.write_text('schema_version = 1\nfork_id = "'+PIN+'"\n')
        requests, processes, launches = [], [], []
        real=subprocess.Popen

        def spawn(*args,**kwargs):
            self.assertIs(kwargs['shell'],False)
            self.assertIsInstance(args[0],list)
            process=real(*args,**kwargs); processes.append(process)
            if '--port' in args[0]: launches.append((args[0],kwargs['env']))
            return process

        class Transport:
            def open(inner,request,timeout):
                if request.data is None:
                    value={'data':[{'id':'modellab-local'}]}
                else:
                    body=json.loads(request.data)
                    if request.full_url.endswith('/apply-template'):
                        value={'prompt':body['messages'][0]['content']+' template'}
                    elif request.full_url.endswith('/tokenize'):
                        value={'tokens':[0]*len(body['content'].split())}
                    else:
                        requests.append(body)
                        size=8
                        value={'choices':[{'message':{'content':'12'},'finish_reason':'length'}],
                               'usage':{'prompt_tokens':size,'completion_tokens':4,'total_tokens':size+4}}
                return MemoryResponse(json.dumps(value).encode(),200,'application/json')

        for engine in ('strata','onecat_vllm'):
            self.build['help']=HELP if engine=='strata' else 'usage: synthetic serve'; self.save()
            for suite in ('speed','tools','reasoning'):
                with self.subTest(engine=engine,suite=suite):
                    requests.clear(); processes.clear(); launches.clear()
                    destination=self.root/(engine+'-'+suite)
                    args=['run',suite,'--engine',engine,'--binary',str(self.binary),'--model',str(self.model),
                          '--fork-config',str(config),'--nvidia-smi',str(self.smi),'--runs-dir',str(destination)]
                    if engine=='onecat_vllm': args+=['--tool-call-parser','hermes']
                    if suite=='speed':
                        args+=['--contexts','8','--output-tokens','4','--model-context-limit','12',
                               '--warmups','0','--repeats','1','--non-streaming']
                    with patch('modellab.engines.openai.build_opener',return_value=Transport()), patch.object(LlamaCppAdapter,'_free_port',return_value=23456), patch.object(LlamaCppAdapter,'_health',return_value=True), patch('subprocess.Popen',side_effect=spawn), redirect_stdout(StringIO()):
                        code=main(args)
                    self.assertEqual(code,0)
                    speed_requests = 4 if engine == 'onecat_vllm' else 2
                    self.assertEqual(len(requests), {'speed': speed_requests, 'tools': 60, 'reasoning': 12}[suite])
                    self.assertTrue(all(process.poll() is not None for process in processes))
                    manifest=json.loads((next(destination.iterdir())/'manifest.json').read_text())
                    self.assertEqual(manifest['engine']['family'],engine)
                    self.assertEqual(manifest['engine']['v100_preflight']['status'],'verified')
                    self.assertEqual(manifest['engine']['fork_build']['fork_id'],PIN)
                    self.assertNotIn(str(self.root),json.dumps(manifest))
                    if suite=='speed':
                        self.assertEqual(manifest['engine']['mtp_modes_started'],['off','on'])
                        self.assertEqual(manifest['engine']['launch_count'],2)
                    for body in requests:
                        self.assertEqual('cache_prompt' in body,engine=='strata')
                    for argv,environment in launches:
                        if engine=='onecat_vllm':
                            self.assertEqual(argv[1],'serve')
                            self.assertEqual(environment['HF_HUB_OFFLINE'],'1')
                            self.assertEqual(environment['TRANSFORMERS_OFFLINE'],'1')

    def test_configuration_and_provenance_no_raw_output_or_paths(self):
        self.build['version']=VERSION+'\nsynthetic-private-canary http://example.com'
        self.gpu['csv']='0, synthetic-private-canary, 7.0, 32768, 575.00'; self.save()
        client=self.adapter()
        public=json.dumps(client.provenance())
        self.assertIn(PIN,public)
        self.assertIn(hashlib.sha256(self.binary.read_bytes()).hexdigest(),public)
        self.assertNotIn('synthetic-private-canary',public)
        self.assertNotIn('http://example.com',public)
        self.assertNotIn(str(self.root),public)
        path=self.root/'fork.toml'
        path.write_text('schema_version = 1\nfork_id = "'+PIN+'"\n')
        self.assertEqual(load_fork_config(path),ForkConfig(PIN))
        path.write_text('schema_version = 2\nfork_id = "'+PIN+'"\n')
        with self.assertRaises(ValueError): load_fork_config(path)

    def test_cli_unverified_preserves_reason_in_manifest_without_launch(self):
        config=self.root/'fork.toml'; config.write_text('schema_version = 1\nfork_id = "'+PIN+'"\n')
        for engine in ('strata','onecat_vllm'):
            self.build['help']=HELP if engine=='strata' else 'usage: synthetic serve'; self.save()
            with redirect_stdout(StringIO()) as output:
                code=main(['run','speed','--engine',engine,'--binary',str(self.binary),'--model',str(self.model),
                           '--fork-config',str(config),'--nvidia-smi',str(self.root/'missing'),
                           '--contexts','8','--model-context-limit','12','--output-tokens','4',
                           '--repeats','1','--warmups','0','--mtp','uncontrolled','--runs-dir',str(self.root/engine)])
            self.assertEqual(code,3)
            self.assertIn('unverified',output.getvalue())
            manifest=json.loads((next((self.root/engine).iterdir())/'manifest.json').read_text())
            self.assertEqual(manifest['engine']['v100_preflight']['status'],'unverified')
            self.assertEqual(manifest['engine']['fork_build']['fork_id'],PIN)
            self.assertFalse((self.root/'argv.json').exists())

    def test_http_forks_preflight_generation_and_cleanup(self):
        try:
            with socket.socket() as listener: listener.bind(('127.0.0.1',0))
        except PermissionError:
            self.skipTest('loopback sockets prohibited; fork probes and lifecycle tests still run')
        for cls in (StrataAdapter,OneCatVLLMAdapter):
            self.build['help']=HELP; self.save()
            client=self.adapter(cls,ready_timeout=2)
            with client:
                result=client.preflight(self.request(client))
                self.assertTrue(result.ok)
                self.assertEqual(result.verification,Verification.VERIFIED)
                process=client._process
                self.assertTrue(client.generate(self.request(client)).ok)
                body=json.loads((self.root/'request.json').read_text())
                self.assertEqual('cache_prompt' in body,cls is StrataAdapter)
            self.assertIsNotNone(process.poll())


if __name__=='__main__': unittest.main()
