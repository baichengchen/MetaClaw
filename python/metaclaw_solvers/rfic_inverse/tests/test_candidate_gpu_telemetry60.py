"""Controlled telemetry/exit races; no GPU or process launch."""
from pathlib import Path
from unittest import TestCase,main,mock
import json,tempfile
from metaclaw_solvers.rfic_inverse.candidate_gpu_telemetry60 import inspect_sample

class Controls(TestCase):
 def run_sample(self,polls,apps,*,members=None,probe_error=None,baseline=None):
  directory=tempfile.TemporaryDirectory(dir=Path('tmp'));self.addCleanup(directory.cleanup);root=Path(directory.name)
  child=mock.Mock();child.poll.side_effect=polls
  probe=mock.Mock(return_value=dict(applications=apps));probe.side_effect=probe_error
  call=lambda:inspect_sample(root,child,dict(pid=10),baseline or {},[dict(pid=10)],1e30,sample_gpu=probe,
   owned_members=lambda who:members if members is not None else [dict(pid=10)],same_identity=lambda a,b:a==b,device_bytes=100)
  return call,root,child
 def test_stale_own_gpu_after_successful_exit_is_recorded(self):
  call,root,child=self.run_sample([0],[dict(pid=10,bytes=90,identity=None)])
  self.assertEqual(call()['native_exit_code'],0);event=json.loads((root/'gpu-watchdog-observations.jsonl').read_text())
  self.assertEqual(event['sampled']['applications'][0]['pid'],10);self.assertEqual(event['policy'],'post_exit_observation')
 def test_foreign_gpu_while_alive_is_retained_and_refused(self):
  call,root,child=self.run_sample([None,None],[dict(pid=11,bytes=10,identity={})])
  with self.assertRaisesRegex(RuntimeError,'foreign'):call()
  event=json.loads((root/'gpu-watchdog-observations.jsonl').read_text());self.assertEqual(event['sampled']['applications'][0]['pid'],11);self.assertEqual(event['policy'],'enforce_while_native_alive')
 def test_exit_during_classification_keeps_observation_without_refusal(self):
  call,root,child=self.run_sample([None,0],[dict(pid=10,bytes=90,identity=None)],members=[])
  self.assertEqual(call()['native_exit_code'],0);event=json.loads((root/'gpu-watchdog-observations.jsonl').read_text());self.assertEqual(event['policy'],'post_exit_observation')
 def test_nonzero_exit_is_not_reclassified_as_success(self):
  call,root,child=self.run_sample([3],[dict(pid=11,bytes=10,identity={})]);self.assertEqual(call()['native_exit_code'],3)
 def test_preserved_workload_growth_still_refused_while_alive(self):
  identity=dict(pid=5);baseline={5:dict(bytes=10,identity=identity)}
  call,root,child=self.run_sample([None,None],[dict(pid=5,bytes=2**30+11,identity=identity)],baseline=baseline)
  with self.assertRaisesRegex(RuntimeError,'videoGen'):call()
 def test_owned_memory_cap_retained(self):
  call,root,child=self.run_sample([None,None],[dict(pid=10,bytes=101,identity={})])
  with self.assertRaises(MemoryError):call()
  self.assertTrue((root/'gpu-watchdog-observations.jsonl').is_file())
 def test_probe_failure_live_refused_postexit_recorded(self):
  for code in (None,0):
   call,root,child=self.run_sample([code],[],probe_error=TimeoutError('bounded probe'))
   if code is None:
    with self.assertRaises(TimeoutError):call()
   else:self.assertEqual(call()['native_exit_code'],0)
   self.assertTrue((root/'gpu-watchdog-observations.jsonl').is_file())
 def test_normal_live_usage_is_unchanged(self):
  call,root,child=self.run_sample([None,None],[dict(pid=10,bytes=90,identity={})]);self.assertEqual(call(),dict(native_exit_code=None,owned_bytes=90));self.assertFalse((root/'gpu-watchdog-observations.jsonl').exists())
 def test_owned_roster_error_retains_sample_and_exit_status(self):
  for final in (None,0):
   with tempfile.TemporaryDirectory(dir=Path('tmp')) as d:
    root=Path(d);child=mock.Mock();child.poll.side_effect=[None,final]
    call=lambda:inspect_sample(root,child,dict(pid=10),{},[dict(pid=10)],1e30,
      sample_gpu=lambda deadline:dict(applications=[]),owned_members=mock.Mock(side_effect=RuntimeError('identity changed')),
      same_identity=lambda a,b:a==b,device_bytes=100)
    if final is None:
     with self.assertRaises(RuntimeError):call()
    else:self.assertEqual(call()['native_exit_code'],0)
    event=json.loads((root/'gpu-watchdog-observations.jsonl').read_text());self.assertEqual(event['event'],'owned_roster_exception_after_gpu_sample');self.assertEqual(event['native_exit_code'],final)
if __name__=='__main__':main()
