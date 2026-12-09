"""Prepare explicit inert ngspice fixtures for real Rust HTTP/service tests.

No native process starts. Do not use this configuration for scientific results.
The external fixture only replays retained baseline raw bytes.
"""
from pathlib import Path
import sys, json, shutil
out, worker, fixture, retained = map(Path, sys.argv[1:])
out.mkdir(parents=False, exist_ok=False)
out = out.resolve()
for p in ('model/ngspice', 'model/academy', 'model/fixture-raw', 'qualification/circuit', 'ledger'):
    (out / p).mkdir(parents=True, exist_ok=True)
for p in ('ngspice/cornerHBT.lib', 'ngspice/sg13g2_hbt_mod.lib',
          'ngspice/sg13g2_hbt_mod_mismatch.lib', 'ngspice/sg13g2_hbt_stat.lib',
          'LICENSE', 'academy/input_matching.sch', 'academy/LICENSE'):
    (out / 'model' / p).write_text('.subckt npn13G2 c b e bn\nlevel = 9\n', encoding='ascii')
for name in ('op.raw', 'ac1.raw', 'ac2.raw'):
    shutil.copyfile(retained / name, out / 'model/fixture-raw' / name)
def write(name, value):
    (out / name).write_text(json.dumps(value, indent=2), encoding='utf-8')
revision = 'ihp-vbic-academy-part2-20260921-v1'
version = 'ngspice-fixture : inert software only'
write('qualification/circuit/model-admission.yaml', dict(native_model_load_passed=True, model_revision=revision, solver_version=version))
write('qualification/circuit/numerical-qualification.yaml', dict(model_revision=revision, solver=dict(engine='ngspice', version=version), dc_ac_passed=True, nonlinear_passed=True))
limits = dict(maximum_runs=8, timeout_seconds=5, memory_bytes=4294967296, artifact_bytes=16777216, threads=2)
write('plan.yaml', dict(schema='metahz.rfic-amplifier-run-plan/v1', project_id='ihp_sg13g2_50ghz_mpa_reference', ownership='Inert software fixture; no native circuit calculations', recorded_at='2026-10-13T00:00:00.000Z', limits=dict(aggregate_native_runs=8, aggregate_native_seconds=40, circuit=limits, nonlinear=limits, em=limits)))
config=dict(root=str(out/'root'), worker_executable=str(worker.resolve()), ngspice_executable=str(fixture.resolve()), model_root=str(out/'model'), qualification_root=str(out/'qualification'), allocation_plan=str(out/'plan.yaml'), allocation_ledger=str(out/'ledger'))
write('CONFIG.json', config)
write('FIXTURE.json', dict(software_fixture=True,new_native_calculations=0, baseline_raw=str(retained.resolve()), notes=['The exact original project is used.', 'Bias 1.05 waits for cancellation.', 'Bias 1.06 leaves a test child for owned Job cleanup.', 'Other baseline inputs replay raw bytes; they do not calculate a new circuit.']))
print(out/'CONFIG.json')
