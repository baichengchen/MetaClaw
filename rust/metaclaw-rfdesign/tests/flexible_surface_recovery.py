"""Recover one genuine retained coarse operator; never reassemble its rows.

Uses the historical recovery gate and complete saved dense/reference outputs.
This is a reconstruction/ownership check, not a production qualification run.
"""
import argparse
import json
import os
import subprocess
from pathlib import Path
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '2'
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--driver', required=True)
    p.add_argument('--fixture', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    output, fixture = Path(a.output), Path(a.fixture).resolve()
    output.mkdir(parents=True, exist_ok=False)
    def save(name, value):
        (output/name).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    artifact = json.loads((fixture/'artifact/artifact.json').read_text())
    reference = json.loads((fixture/'dense-q+40.json').read_text())
    historical = json.loads((fixture/'comparison.json').read_text())['comparison']
    arrays = dict(np.load(fixture/'dense-q+40.npz', allow_pickle=False))
    config = artifact['recipe']['numerical_kwargs'].copy()
    config['geometry'] = dict(curvature_m_inv=artifact['recipe']['curvature_m_inv'],
                              **{k:config.pop(k) for k in ('max_step_m','mesh_policy','local_refinement')})
    root = output/'spool'
    root.mkdir()
    request = dict(config=config, points=arrays['points_m'].tolist(),
                   recovered_artifact=str(fixture/'artifact'), spool_root=str(root.resolve()))
    save('REQUEST.json', request)
    save('PLAN.json', dict(fixture=str(fixture), new_operator_assemblies=0,
                          gate=historical, fields='six original probes plus512direction far field',
                          production_mesh=False, scientifically_qualified=False))
    result = subprocess.run([a.driver],input=json.dumps(request)+'\n',text=True,
                            capture_output=True,timeout=180,check=True)
    (output/'stderr.log').write_text(result.stderr)
    reply = json.loads(result.stdout)
    save('REPLY.json',reply)
    assert reply['ok'],reply
    assert not list(root.iterdir()),'Owned residual spool remains'
    root.rmdir()
    def complex_values(v):
        v=np.asarray(v);return v[...,0]+1j*v[...,1]
    checks=[]
    def compare(name,actual,expected,absolute=False):
        actual,expected=np.asarray(actual),np.asarray(expected)
        assert actual.shape==expected.shape,(name,actual.shape,expected.shape)
        assert np.isfinite(actual).all(),name
        error=float(np.linalg.norm(actual-expected))
        metric=error if absolute else error/max(float(np.linalg.norm(expected)),1e-30)
        limit=historical['s_absolute_gate'] if absolute else historical['relative_gate']
        checks.append(dict(name=name,error=metric,limit=limit));assert metric<=limit,checks[-1]
    solution,post,diag=reply['solution'],reply['postprocessing'],reply['diagnostics']
    for key in ('coefficients_c_a','coefficients_d_a','coefficients_m_v'):
        compare(key,complex_values(solution[key]),arrays[key])
    for key in ('port_voltage_v','port_current_a','s11'):
        compare(key,complex_values(solution['port'][key]),complex_values(reference[key]),key=='s11')
    compare('input_impedance_ohm',complex_values(solution['input_impedance_ohm']),complex_values(reference['input_impedance_ohm']))
    compare('accepted_power_w',solution['port']['accepted_power_w'],reference['accepted_power_w'])
    compare('E',complex_values(post['fields']['electric_v_m']),arrays['E_v_per_m'])
    compare('H',complex_values(post['fields']['magnetic_a_m']),arrays['H_a_per_m'])
    compare('far_electric',complex_values(post['pattern']['electric_far_v']),arrays['far_electric_v'])
    compare('radiated_power_w',post['pattern']['radiated_power_w'],reference['radiation_power_w'])
    assert np.array_equal(post['classification']['valid'],arrays['valid_mask'])
    assert np.array_equal(post['points_m'],arrays['points_m'])
    assert solution['true_scaled_relative_residual']<=1e-6
    assert diag['gmres_exit_code']==0 and diag['scientifically_qualified'] is False
    assert diag['preconditioner_cleanup']['closed'] and diag['operator_spool']['closed']
    recovery=diag['operator_recovery']
    assert recovery['fresh_operator_assembly'] is False and recovery['physical_binding_passed']
    assert recovery['row_bytes_read']==artifact['bytes_copied']
    assert diag['operator_recovery_cleanup']['closed']
    total=sum(recovery[k] for k in ('producer_elapsed_to_complete_rows_s','capture_copy_s','validation_s','recovery_execution_s'))
    assert abs(diag['total_s']-total)<=1e-12*max(1.,total)
    assert recovery['producer_failure']==artifact['original_assembly_evidence']['producer_failure']
    save('ERRORS.json',checks)
    save('RESULT.json',dict(status='passed',comparisons=len(checks),new_operator_assemblies=0,
                           recovered_operator=str(fixture/'artifact'),owned_spool_closed=True,
                           native_factor_closed=True,immutable_reader_closed=True,
                           original_failure_preserved=True,cumulative_timing_preserved=True,
                           production_mesh=False,scientifically_qualified=False))
    print(f'retained physical recovery passed{len(checks)} comparisons; zero row assembly')


if __name__=='__main__':
    main()
