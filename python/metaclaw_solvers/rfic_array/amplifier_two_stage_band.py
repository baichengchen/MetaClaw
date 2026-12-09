"""Five frozen frequency samples of the v2 two-CE graph; no native dispatch.

The historical single-frequency request/deck remains unchanged. This additive
request captures ten independent single-point AC plots and one shared bias OP.
"""
from copy import deepcopy
from pathlib import Path

from metaclaw_core import yaml_io
from metaclaw_core.rfdesign.records import same
from . import amplifier_two_stage as single
from . import channel_circuit as cc

SCHEMA='metahz.rfic-two-ce-band-diagnostic/1'
VERSION='source-derived-two-ce-five-samples-20261004-v1'
CASES=single.CASES
FREQUENCIES=(59e9,59.5e9,60e9,60.5e9,61e9)


def ac_names(index):
    return tuple(f'ac_f{index}_{source}.raw' for source in range(2))


def deck(graph):
    text=single.deck(graph)
    for source in range(2):
        original=f'ac lin 1 60000000000 60000000000\nwrite ac_{source}.raw all'
        if text.count(original)!=1:raise ValueError('Historical v2 AC source pattern changed')
        replacement='\n'.join(f'ac lin 1 {frequency:.0f} {frequency:.0f}\nwrite {ac_names(i)[source]} all'
                              for i,frequency in enumerate(FREQUENCIES))
        text=text.replace(original,replacement)
    return text


def _expected(root,source,case):
    request=single._expected(root,source,case)
    del request['frequency_hz']
    request.update(schema=SCHEMA,version=VERSION,frequencies_hz=list(FREQUENCIES),
        outputs=['op.raw',*[name for i in range(5) for name in ac_names(i)],'native.log'],
        operating_point_scope='one_shared_frozen_DC_bias_for_all_AC_samples',
        coverage='five_discrete_samples_not_continuous_band',continuous_band_verified=False)
    return request


def prepare(capsule_root,destination,*,case,model_root=cc.MODEL_ROOT,executable=None):
    if case not in CASES:raise ValueError('Unknown frozen two-CE comparison')
    root=Path(destination).resolve()
    root.mkdir(parents=True,exist_ok=False)
    source=cc.prepare(capsule_root,root/'source_diagnostic',model_root=model_root,executable=executable)
    request=_expected(root,source,case)
    (root/'circuit.cir').write_text(deck(request['topology']),encoding='utf-8',newline='\n')
    yaml_io.write_yaml(root/'request.yaml',request)
    return validate_prepared(root)


def validate_prepared(run_dir):
    root=Path(run_dir).resolve(strict=True)
    source=cc.validate_prepared(root/'source_diagnostic')
    request=yaml_io.read_yaml(root/'request.yaml')
    expected=_expected(root,source,request.get('case'))
    if not same(request,expected) or (root/'circuit.cir').read_text(encoding='utf-8')!=deck(expected['topology']):
        raise ValueError('Five-sample source/deck/request identity changed')
    return request


def parse(run_dir):
    root=Path(run_dir).resolve(strict=True)
    request=validate_prepared(root);receipt=single._receipt(root,request)
    wanted={name for name in request['outputs'] if name.endswith('.raw')}
    if {p.name for p in root.glob('*.raw')}-wanted:
        raise ValueError('Unexpected raw plot outside frozen five-sample request')
    samples=[];first=None
    for index,frequency in enumerate(FREQUENCIES):
        result=single._parse_outputs(root,request,receipt,frequency_hz=frequency,ac_outputs=ac_names(index))
        if first is None:first=result
        elif not same(result['stage_dc'],first['stage_dc']) or not same(result['boundary_dc_V'],first['boundary_dc_V']):
            raise ValueError('Shared operating point changed while reading samples')
        stability=result['frequency_local_linear_stability']
        samples.append({'frequency_hz':frequency,
            'S_ri':result['S_ri'][0], 'voltage_ri':result['voltage_ri'][0],
            'current_into_dut_ri':result['current_into_dut_ri'][0],
            'incident_condition':result['incident_condition'][0],
            'power_identity_absolute_error_W':result['power_identity_absolute_error_W'],
            'matched_transducer_gain_db':result['matched_transducer_gain_db'],
            'frequency_local_linear_stability':{
                'k_factor':stability['k_factor'][0],'delta_magnitude':stability['delta_magnitude'][0],
                'unconditionally_stable':stability['unconditionally_stable'][0],
                'mu':stability['mu'],'mu_prime':stability['mu_prime'],
                'stability_scope':stability['stability_scope']}})
    gains=[row['matched_transducer_gain_db'] for row in samples]
    return {**deepcopy(request),'execution_receipt':receipt,
        'stage_dc':first['stage_dc'],'boundary_dc_V':first['boundary_dc_V'],
        'numerical_completion':'finite_shared_op_and_ten_independent_single_frequency_ac_plots',
        'native_numerical_diagnostics':first['native_numerical_diagnostics'],
        'samples':samples,'sampled_minimum_matched_transducer_gain_db':min(gains) if all(g is not None for g in gains) else None,
        'model_validity':first['model_validity'],
        'limitations':[value for value in first['limitations'] if not value.startswith('60GHz only;')]+[
            'Exactly five discrete frequencies; no continuous-band coverage or interpolation certificate',
            'DC is one shared fixed-bias operating point, not five distinct native DC analyses']}
