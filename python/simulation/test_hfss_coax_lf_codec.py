"""Portable native source golden and source-only LF codec/refusal checks."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import math
import tempfile
import pytest
from metaclaw_core.aedt_edit.document import AedtDocument
from simulation.adapters.hfss_construction import coax_lf_codec as codec,coax_lf_expression as lf,quantities as q
from simulation.test_hfss_coax_lf_expression import native,source,source_constructor,source_identity,definition
from simulation.test_hfss_coax_lf_pipeline import saved_text

ROOT=('AnsoftProject','HFSSModel','AnalysisSetup','SolveSetups','coax_full_network')
FIXTURE=json.loads((Path(__file__).parent/'tests/fixtures/coax-lf-v242-native-source.json').read_text())


@pytest.fixture
def scratch():
    root=Path(__file__).parents[2]/'tmp';root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='coax-lf-codec-',dir=root)as directory:yield Path(directory)


def test_captured_native_both_adapt_points_PP_context_numeric_stack_keep_unqualified_meaning():
    doc=AedtDocument(saved_text().encode())
    assert codec.adaptive_entries(doc,ROOT,quantities=q)==[
        dict(Frequency='100MHz',Delta='1e-05'),dict(Frequency='14.01GHz',Delta='1e-05')]
    assert codec.pp_defaults(doc,quantities=q)['records']['postCoaxP2']['value']=='0W'
    result=codec.numeric_named_definition(codec.owned_named_definition(doc),native_ids=FIXTURE['native_body_ids'])
    assert result['postsolve_functional_consistency_required']
    assert not result['universal_quantity_4_meaning_asserted']and not result['native_functional_accuracy_qualified']
    assert FIXTURE['provenance']['source_fence_derived_Analyze_count']==0


@pytest.mark.parametrize('before,after',[
    ("Frequency='100MHz'","Frequency='100000001Hz'"),('Delta=1e-05','Delta=0.000010001'),
    ("Frequency='100MHz'","Frequency='nanHz'"),("Frequency='100MHz'","Frequency='1e-999Hz'"),
    ('Delta=1e-05','Delta=nan'),('Delta=1e-05','Delta=1e-999'),
    ("Frequency='100MHz'","Frequency='100MHz'\nFrequency='100MHz'"),
    ('Delta=1e-05','Delta=1e-05\nOther=1'),
    ("Frequency='14.01GHz'","Frequency='100MHz'"),
    ("$end 'AdaptAt'","$begin 'Unknown'\n$end 'Unknown'\n$end 'AdaptAt'"),
])
def test_captured_adaptive_missing_duplicate_changed_nonfinite_underflow_unknown_refuse(before,after):
    text=saved_text();assert before in text
    with pytest.raises(ValueError):codec.adaptive_entries(AedtDocument(text.replace(before,after,1).encode()),ROOT,quantities=q)


def test_adaptive_equivalent_units_and_both_missing_extra_points_refuse():
    text=saved_text().replace("Frequency='100MHz'","Frequency='0.1GHz'").replace('Delta=1e-05','Delta=0.00001')
    assert codec.adaptive_entries(AedtDocument(text.encode()),ROOT,quantities=q)[0]['Frequency']=='0.1GHz'
    row="\t\t\t\t\t\t$begin 'AdaptAt'\n\t\t\t\t\t\t\tFrequency='100MHz'\n\t\t\t\t\t\t\tDelta=1e-05\n\t\t\t\t\t\t$end 'AdaptAt'\n"
    original=saved_text();assert row in original
    for changed in [original.replace(row,'',1),original.replace(row,row+row,1)]:
        with pytest.raises(ValueError):codec.adaptive_entries(AedtDocument(changed.encode()),ROOT,quantities=q)


def test_single_escape_exact_common_RF_values_and_opaque_full_context():
    raw="Freq=\\'100MHz\\' Phase=\\'0deg\\' postCoaxP1=\\'500mW\\' postCoaxP2=\\'0.5W\\'"
    assert lf.check_intrinsics(raw)['postCoaxP1']=='500mW'
    assert q.quantities_equal(.5,math.nextafter(.5,math.inf),dimension='dimensionless') # configuration serialization policy remains.
    with pytest.raises(ValueError):lf.check_intrinsics(raw.replace('500mW',str(math.nextafter(.5,math.inf))+'W'))
    for changed in [raw.replace("\\'","\\\\'",1),raw+'\\',raw.replace('100MHz','1e-999Hz'),
        raw+" Other=\\'1\\'",raw.replace('postCoaxP2','postCoaxP1'),raw.replace('0deg','1e-999deg')]:
        with pytest.raises(ValueError):lf.check_intrinsics(changed)
    line='SimValueContext('+', '.join(codec.CONTEXT)+')'
    assert not codec.context_fingerprint([line],[])['slot_semantics_decoded']
    for changed in [line.replace('0, 0, 2','1, 0, 2'),line[:-1]+', 0)',line.replace("''","'foreign'"),line.replace('false','true',1)]:
        with pytest.raises(ValueError):codec.context_fingerprint([changed],[])
    with pytest.raises(ValueError):codec.context_fingerprint([line],['ExpressionContext'])


def test_RF_source_getters_use_zero_tolerance_after_explicit_unit_conversion():
    app,values,_=native();values.update(postCoaxP1='500mW',postCoaxP2='0.5W')
    assert lf.observe_sources(app,common=True)['verified']
    values['postCoaxP1']=str(math.nextafter(.5,math.inf))+'W'
    with pytest.raises(ValueError):lf.observe_sources(app,common=True)
    values['postCoaxP1']='.5W';app.osolution.GetAllSourcePhases=lambda:[str(math.nextafter(0.,math.inf))+'deg','0deg']
    with pytest.raises(ValueError):lf.observe_sources(app,common=True)


def test_native_numeric_definition_keeps_surface_value_order_body_ids_and_all_operators():
    text=FIXTURE['sections']['named'];ids=FIXTURE['native_body_ids']
    for before,after in [('Fundamental_Quantity(4)','Fundamental_Quantity(5)'),
        ("Operation('SurfaceValue')",''),("Operation('Integrate')","Operation('Mag')"),
        ("EnterSurface('inner_conductor', 46)","EnterSurface('inner_conductor', 6)"),
        ("EnterSurface('outer_conductor', 6)","EnterSurface('foreign', 6)"),
        ("Operation('+')","Operation('*')"),('ExpressionID(10000)','ExpressionID(-1)')]:
        with pytest.raises(ValueError):codec.numeric_named_definition(text.replace(before,after,1),native_ids=ids)
    with pytest.raises(ValueError):codec.numeric_named_definition(text,native_ids={'inner_conductor':47,'outer_conductor':6})


def test_full_native_golden_requires_complete_constructor_and_live_ID_scope(scratch):
    app,_,_=native();path=scratch/'CanonicalDesign.aedt';path.write_text(saved_text())
    app.odesign.GetModule=lambda module:SimpleNamespace(DoesNamedExpressionExists=lambda name:True,
        SaveNamedExpressions=lambda output,names,overwrite:Path(output).write_text(definition()))
    ctor=source_constructor(path);identity=source_identity(path)
    result=lf.verify_saved(source(),path,app,phase='saved_before_reopen',evidence_dir=scratch,
        constructor=ctor,expected_identity=identity)
    assert result['verified']and result['native_codec']==codec.SCHEMA
    assert not result['native_functional_accuracy_qualified']
    for mutate in [lambda v:v.update(complete=False),lambda v:v['identity'].update(run_id='foreign'),
        lambda v:v['fresh_blank'].update(object_names=['imported']),
        lambda v:v['calculator_calls'].pop(),lambda v:v['calculator_calls'][1].update(arguments=['OhmicLoss']),
        lambda v:v['native_body_ids'].update(inner_conductor=47),
        lambda v:v['raw_native_body_id_getters']['inner_conductor'].update(native_representation='47'),
        lambda v:v['fresh_blank'].update(source_owned_expression_presence={lf.EXPRESSION:True})]:
        changed=deepcopy(ctor);mutate(changed)
        with pytest.raises(ValueError):lf.verify_constructor(app,changed,identity,path)
    with pytest.raises(ValueError):lf.verify_constructor(app,None,identity,path)
    app.modeler.oeditor.GetObjectIDByName=lambda name:99
    with pytest.raises(ValueError):lf.verify_constructor(app,ctor,identity,path)


def test_fresh_blank_observes_only_source_owned_expression_and_refuses_foreign_state(scratch):
    app,_,_=native();path=scratch/'CanonicalDesign.aedt';identity=source_identity(path)
    app.modeler.object_names=[]
    modules=dict(AnalysisSetup=SimpleNamespace(GetSetups=lambda:[]),BoundarySetup=SimpleNamespace(GetExcitations=lambda:[]),
        FieldsReporter=SimpleNamespace(DoesNamedExpressionExists=lambda name:False))
    app.odesign.GetModule=lambda name:modules[name]
    result=lf.observe_blank(app,source(),path,identity)
    assert result['verified']and 'Finite source-owned'in result['expression_scope']
    for change in [dict(owned_pid=100),dict(desktop_initial_project_names=['foreign']),dict(lineage='retained')]:
        with pytest.raises(ValueError):lf.observe_blank(app,source(),path,dict(identity,**change))
    modules['FieldsReporter'].DoesNamedExpressionExists=lambda name:True
    with pytest.raises(ValueError):lf.observe_blank(app,source(),path,identity)
    modules['FieldsReporter'].DoesNamedExpressionExists=lambda name:False
    app.modeler.object_names=[]
    app.modeler.oeditor.GetMatchedObjectName=lambda pattern:['foreign_point']
    with pytest.raises(ValueError):lf.observe_blank(app,source(),path,identity)
    app.modeler.oeditor.GetMatchedObjectName=lambda pattern:[]
    app.modeler.oeditor.GetObjectsInGroup=lambda group:['foreign']if group=='Unclassified'else[]
    with pytest.raises(ValueError):lf.observe_blank(app,source(),path,identity)
    app.modeler.oeditor.GetObjectsInGroup=lambda group:[];path.write_text('existing')
    with pytest.raises(ValueError):lf.observe_blank(app,source(),path,identity)


@pytest.mark.parametrize('raw',[None,True,False,'',{},['duplicate','duplicate']])
def test_blank_refuses_native_unknown_roster_even_when_cached_modeler_is_empty(scratch,raw):
    app,_,_=native();app.modeler.object_names=[]
    app.modeler.oeditor.GetMatchedObjectName=lambda pattern:raw
    with pytest.raises(ValueError)as error:lf.observe_blank(app,source(),scratch/'CanonicalDesign.aedt',source_identity(scratch/'CanonicalDesign.aedt'))
    diagnostic=error.value.native_source_diagnostic
    assert diagnostic['raw_getters'][0]['raw_return_representation']==repr(raw)


def test_blank_native_query_exception_is_preserved_with_actual_method_args(scratch):
    app,_,_=native();app.modeler.object_names=[]
    def failed(pattern):raise TypeError('native object query failed')
    app.modeler.oeditor.GetMatchedObjectName=failed
    with pytest.raises(TypeError,match='native object query failed')as error:
        lf.observe_blank(app,source(),scratch/'CanonicalDesign.aedt',source_identity(scratch/'CanonicalDesign.aedt'))
    row=error.value.native_source_diagnostic['raw_getters'][0]
    assert row['method']=='GetMatchedObjectName'and row['arguments']==['*']and row['raised_type']=='TypeError'


def scalar_records():
    context=dict(Freq='0.1GHz',Phase='0rad',postCoaxP1='500mW',postCoaxP2='0.5W',IncludePortPostProcessing=True)
    return [dict(name=name,value='2mW',context=deepcopy(context),actual_source_and_unit_evidence=dict(boundary_only=True))
        for name in ['cached_final','resident_pre_save','fresh_reopen','direct_common_100MHz']]


def test_four_way_scalar_gate_retains_all_six_pairs_and_one_inconsistent_pair():
    good=codec.scalar_consistency(scalar_records(),quantities=q)
    assert good['accepted']and len(good['pairs'])==6 and not good['invented_floor']
    records=scalar_records()
    for row,value in zip(records,[1.,1.005,1.005,1.012]):row['value']=str(value)+'W'
    result=codec.scalar_consistency(records,quantities=q)
    assert not result['accepted']and sum(not v['accepted']for v in result['pairs'])==1
    assert result['records']==records and not result['selected_value']


@pytest.mark.parametrize('value',['0W','nanW','infW','1e-999W'])
def test_scalar_zero_nonfinite_and_underflow_are_failures_without_floor(value):
    rows=scalar_records();rows[0]['value']=value;result=codec.scalar_consistency(rows,quantities=q)
    assert not result['accepted']and result['errors']and result['records']==rows


def test_scalar_source_context_drift_and_missing_evidence_refuse():
    for change in [dict(postCoaxP1=str(math.nextafter(.5,math.inf))+'W'),dict(Phase='1deg'),
        dict(Freq='100000001Hz'),dict(IncludePortPostProcessing=False)]:
        rows=scalar_records();rows[2]['context'].update(change)
        assert not codec.scalar_consistency(rows,quantities=q)['accepted']
    rows=scalar_records();rows[2]['actual_source_and_unit_evidence']=None
    assert not codec.scalar_consistency(rows,quantities=q)['accepted']


LF02=json.loads((Path(__file__).parent/'tests/fixtures/coax-lf-v242-native-export-and-setup.json').read_text())


def test_actual_LF02_symbolic_export_is_distinct_from_stored_numeric_definition():
    result=codec.symbolic_export_definition(LF02['exported_symbolic_clc'])
    assert result['verified']and len(result['actual_commands'])==11
    assert not result['stored_numeric_definition_substituted']and not result['native_functional_accuracy_qualified']
    stored=codec.numeric_named_definition(LF02['sections']['named'],native_ids=LF02['native_body_ids'])
    assert not stored['universal_quantity_4_meaning_asserted']
    with pytest.raises(ValueError):codec.symbolic_export_definition(LF02['sections']['named'])
    with pytest.raises(ValueError):codec.numeric_named_definition(LF02['exported_symbolic_clc'],native_ids=LF02['native_body_ids'])


@pytest.mark.parametrize('before,after',[
    ("Name('CoaxCommonCopperLoss')","Name('foreign')"),
    ('+(Integrate(Surface(inner_conductor)', '-(Integrate(Surface(inner_conductor)'),
    ("Fundamental_Quantity('SurfaceLossDensity')","Fundamental_Quantity('OhmicLoss')"),
    ("EnterSurface('inner_conductor')","EnterSurface('inner_conductor',46)"),
    ("Operation('SurfaceValue')",''),("Operation('Integrate')","Operation('Mag')"),
    ("Operation('+')","Operation('*')"),("Operation('+')","Operation('+')\nOperation('Mag')"),
    ('CoaxCommonCopperLoss',r'\x43oaxCommonCopperLoss'),
])
def test_symbolic_native_export_all_metadata_quantity_surface_operator_escape_changes_refuse(before,after):
    raw=LF02['exported_symbolic_clc'];assert before in raw
    with pytest.raises((ValueError,SyntaxError)):codec.symbolic_export_definition(raw.replace(before,after,1))


def test_actual_LF02_complete_setup_passes_without_fake_direct_fields_and_generic_reader_stays_strict(scratch):
    from simulation.adapters.hfss_construction import setups,coax_coupling
    path=scratch/'CanonicalDesign.aedt';path.write_text(saved_text())
    records=deepcopy(LF02['setup_records'])
    with pytest.raises(RuntimeError,match='Frequency'):setups.verify_saved_setups(path,records)
    checked=lf.verify_saved_setup_records(source(),path,records)
    assert checked['verified']and len(checked['setups'][0]['frequency_sweeps'])==2
    assert not checked['setups'][0]['direct_Frequency_MaxDeltaS_properties_fabricated']
    assert [r['Frequency']for r in checked['setups'][0]['saved_adaptive_entries']]==['100MHz','14.01GHz']
    analysis=SimpleNamespace(GetSetups=lambda:['coax_full_network'],
        GetSweeps=lambda name:['ObservationFields','AllHarmonics'])
    app=SimpleNamespace(odesign=SimpleNamespace(GetModule=lambda name:analysis))
    assert coax_coupling.verify_reopened_sweeps(app,source(),path,records)['native_reopen_verified']
    path.write_text(saved_text().replace("Frequency='100MHz'","Frequency='0.1GHz'").replace('Delta=1e-05','Delta=0.00001'))
    assert lf.verify_saved_setup_records(source(),path,records)['verified']


@pytest.mark.parametrize('before,after',[
    ('BasisOrder=2','BasisOrder=1'),('MaximumPasses=12','MaximumPasses=13'),
    ('MinimumPasses=2','MinimumPasses=1'),('MinimumConvergedPasses=2','MinimumConvergedPasses=1'),
    ('PercentRefinement=20','PercentRefinement=21'),('PortAccuracy=0.25','PortAccuracy=0.5'),
    ("Frequency='100MHz'","Frequency='100000001Hz'"),('Delta=1e-05','Delta=1e-4'),
    ("Frequency='100MHz'","Frequency='1e-999Hz'"),('Delta=1e-05','Delta=nan'),
])
def test_LF_setup_all_other_props_and_both_adaptive_gates_refuse_changes(scratch,before,after):
    text=saved_text();assert before in text
    path=scratch/'CanonicalDesign.aedt';path.write_text(text.replace(before,after,1))
    with pytest.raises((ValueError,RuntimeError)):lf.verify_saved_setup_records(source(),path,deepcopy(LF02['setup_records']))


@pytest.mark.parametrize('property_text',["Frequency='14.01GHz'",'MaxDeltaS=1e-05','MaxDeltaE=1e-05'])
def test_LF_setup_contradictory_or_even_matching_direct_metric_is_not_silently_discarded(scratch,property_text):
    text=saved_text().replace("$begin 'coax_full_network'","$begin 'coax_full_network'\n"+property_text,1)
    path=scratch/'CanonicalDesign.aedt';path.write_text(text)
    with pytest.raises(ValueError):lf.verify_saved_setup_records(source(),path,deepcopy(LF02['setup_records']))


def test_LF_setup_source_record_missing_policy_or_sweep_cannot_reduce_checks(scratch):
    path=scratch/'CanonicalDesign.aedt';path.write_text(saved_text())
    for mutation in [lambda r:r[0]['setup_policy']['expected_props'].pop('BasisOrder'),
        lambda r:r[0]['frequency_sweeps'].pop(),lambda r:r[0].update(frequency_expression='14GHz')]:
        records=deepcopy(LF02['setup_records']);mutation(records)
        with pytest.raises((ValueError,RuntimeError)):lf.verify_saved_setup_records(source(),path,records)


def test_LF_record_and_saved_sweep_cannot_drift_together_away_from_admitted_source(scratch):
    from simulation.adapters.hfss_construction import setups
    records=deepcopy(LF02['setup_records']);records[0]['frequency_sweeps'][1]['frequencies_hz'][1]+=1
    text=saved_text().replace("'1993000000Hz'","'1993000001Hz'").replace("'1893000000Hz'","'1893000001Hz'")
    text=text.replace("RangeStep='4000000Hz'","RangeStep='3999999Hz'",1)
    path=scratch/'CanonicalDesign.aedt';path.write_text(text)
    node=setups._saved_setup_tree(path.read_bytes())['coax_full_network']
    assert len(setups._verify_saved_sweeps(records[0],node))==2 # matched record/native alone cannot bind originalsource.
    with pytest.raises(ValueError,match='sweep source record differs'):
        lf.verify_saved_setup_records(source(),path,records)


@pytest.mark.parametrize('field,value',[('save_fields',1),('save_rad_fields',True),('points',50),
    ('interpolation_tolerance_percent',.2),('maximum_basis_solutions',17),('native_range_encoding','other')])
def test_all_LF_interpolation_record_flags_counts_controls_are_source_bound(scratch,field,value):
    records=deepcopy(LF02['setup_records']);records[0]['frequency_sweeps'][1][field]=value
    path=scratch/'CanonicalDesign.aedt';path.write_text(saved_text())
    with pytest.raises(ValueError):lf.verify_saved_setup_records(source(),path,records)
