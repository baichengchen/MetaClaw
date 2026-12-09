from copy import deepcopy
import pytest
from metaclaw_core import rfdesign
from metaclaw_core.rfdesign.diagnostics import SCHEMA


def diagnostic(project):
    return {'schema':SCHEMA,'id':'diagnostic_fixture','source_project':deepcopy(project),
            'port_ids':[f'port_ant_ch_{i:02d}' for i in range(16)],'frequencies_hz':[60e9],
            's_ri':[[[{'re':out/100+inc/1000,'im':-inc/200} for inc in range(16)] for out in range(16)]],
            'reference_impedance_ohm':[50.0]*16,
            'convergence':{'accepted':False,'final_delta_s':.03,'criterion':.01,'passes':16},
            'scope':'educational_passive_aperture_only','physical_rf_evidence':False,
            'scientific_qualified':False,'source_refs':['synthetic asymmetric software fixture'],
            'limitations':['Synthetic test only; no native solver.'],
            'wave_definition':'rms_real_reference_power','phasor':'exp_positive_jwt',
            'matrix_axes':['frequency','outgoing_port','incident_port']}


def test_separate_diagnostic_roundtrip_preserves_asymmetric_matrix():
    project=rfdesign.create_project(); record=diagnostic(project)
    bundle=rfdesign.export_bundle(project,native_diagnostics=[record])
    reopened=rfdesign.reopen_bundle(bundle)
    assert not reopened['issues'] and reopened['evaluations']==[]
    value=reopened['native_diagnostics'][0]
    assert value['s_ri'][0][2][3] != value['s_ri'][0][3][2]
    assert value['s_ri']==record['s_ri']
    assert reopened['verification']['physical_qualification']=='not_evaluated'


@pytest.mark.parametrize('field,value',[
    ('scientific_qualified',True),('physical_rf_evidence',True),
    ('matrix_axes',['frequency','incident_port','outgoing_port']),
    ('wave_definition','voltage'),('phasor','exp_negative_jwt'),
    ('frequencies_hz',[60e9,59e9]),('reference_impedance_ohm',[50]*15),
    ('reference_impedance_ohm',[75]*16),
    ('source_refs',[]),('s_ri',[]),
])
def test_rejects_promoted_or_malformed_diagnostics(field,value):
    project=rfdesign.create_project(); record=diagnostic(project); record[field]=value
    with pytest.raises(rfdesign.RfDesignError): rfdesign.export_bundle(project,native_diagnostics=[record])


def test_same_revision_id_does_not_override_source_binding():
    project=rfdesign.create_project(); record=diagnostic(project)
    record['source_project']['system_spec']['frequency']['centre_hz']=59e9
    with pytest.raises(rfdesign.RfDesignError,match='exact original'):
        rfdesign.export_bundle(project,native_diagnostics=[record])


def test_converged_data_needs_separate_qualified_adapter():
    project=rfdesign.create_project(); record=diagnostic(project)
    record['convergence']['accepted']=True
    with pytest.raises(rfdesign.RfDesignError,match='qualified adapter'):
        rfdesign.export_bundle(project,native_diagnostics=[record])


def test_nonfinite_values_and_reordered_ports_rejected():
    project=rfdesign.create_project(); record=diagnostic(project)
    record['s_ri'][0][1][2]['re']=float('nan')
    with pytest.raises(rfdesign.RfDesignError): rfdesign.export_bundle(project,native_diagnostics=[record])
    record=diagnostic(project); record['port_ids'].reverse()
    with pytest.raises(rfdesign.RfDesignError): rfdesign.export_bundle(project,native_diagnostics=[record])


def test_malformed_optional_field_not_silently_dropped():
    with pytest.raises(rfdesign.RfDesignError):
        rfdesign.export_bundle(rfdesign.create_project(),native_diagnostics=False)


def test_reopen_never_exposes_rejected_diagnostic_as_admitted():
    project=rfdesign.create_project()
    bundle=rfdesign.export_bundle(project,native_diagnostics=[diagnostic(project)])
    bundle['native_diagnostics'][0]['scientific_qualified']=True
    reopened=rfdesign.reopen_bundle(bundle)
    assert reopened['issues'][0]['code']=='UNSUPPORTED_EVIDENCE'
    assert reopened['native_diagnostics']==[]
