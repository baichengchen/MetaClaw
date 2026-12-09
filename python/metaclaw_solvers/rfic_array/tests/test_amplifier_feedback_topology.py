"""Source-bound PA development recipe tests; no native circuit dispatch."""
from copy import deepcopy
from pathlib import Path

import pytest

from metaclaw_core import rfdesign
from metaclaw_solvers.rfic_array import amplifier_feedback_topology as fb
from metaclaw_solvers.rfic_array import whitebox_sources as ws

ROOT=Path(__file__).resolve().parents[4]
PDK=ROOT/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'


@pytest.fixture
def project():
    p=rfdesign.create_project()
    return rfdesign.apply_transaction(p,{'expected_revision_id':p['revision']['design_revision_id'],
        'idempotency_key':'feedback_source_only', 'operations':[
            {'op':'bind_component_model','entity_id':m,'model_variant':'ihp_sg13g2_compact_fixture'}
            for m in ('master_amplifier_placeholder','master_phase_cell_placeholder')]})['project']


@pytest.fixture
def local():
    pytest.importorskip('pya');pytest.importorskip('cni.dlo')
    if not PDK.is_dir():pytest.skip('Actual retained IHP source unavailable')
    return PDK


@pytest.mark.parametrize('bad',[False,True,{},'feedback','process_primitives',1])
def test_explicit_opt_in_only(bad):
    with pytest.raises(ValueError):fb.validate_variant(bad)


@pytest.mark.parametrize('variant',fb.VARIANTS)
def test_local_recipe_shared_requested_snapped_models(local,variant):
    from metaclaw_solvers.rfic_array import physical_components as pc
    r=fb.recipe(local,variant);parts={p['id']:p for p in r['parts']}
    assert set(parts)==({'C_FB','R_FB'} if variant in fb.POSITIVE_VARIANTS else {'R_FB'})
    requested=1000. if variant in (fb.FEEDBACK_1K,fb.OPEN_1K) else 5000.
    resistance=pc.resistor_parameters(local,requested)
    assert parts['R_FB']['requested_value']==requested
    assert parts['R_FB']['pcell_parameters']==resistance['parameters']
    assert parts['R_FB']['model_parameters']['l']==float(resistance['parameters']['l'][:-1])*1e-6
    assert parts['R_FB']['connections']=={'1':'FB_MID','2':'BASE','bn':'SUBSTRATE'}
    assert parts['R_FB']['source_estimate']==resistance['estimated_ohm']
    if variant in fb.POSITIVE_VARIANTS:
        cap=pc.capacitor_parameters(local,100e-15)
        assert parts['C_FB']['pcell_parameters']==cap['parameters']
        assert parts['C_FB']['model_parameters']=={'w':cap['width_m'],'l':cap['length_m']}
        assert parts['C_FB']['connections']=={'PLUS':'COLLECTOR','MINUS':'FB_MID'}
    assert r['temperature_c']==25.0
    assert r['physical_interconnect']=='unconnected'
    assert all(r[k] is False for k in ('physical_qualified','body_access_verified','model_domain_qualified','adopted'))


@pytest.mark.parametrize('variant',fb.VARIANTS)
def test_actual_source_compiler_adds_named_leaves_no_ideal_duplicate(project,local,variant):
    sources=ws.build_sources(project,pdk_source=local,component_ids=['pa_ch_00'],recipe_variant=variant)
    assert ws.validate_source_agreement(project,sources,pdk_source=local)['source_agreement']
    cell=sources['cells'][0];parts={d['id']:d for d in cell['devices']}
    assert (parts['R_FB']['parameters']==parts['R1']['parameters'])==(variant in (fb.FEEDBACK,fb.OPEN))
    expected=next(p for p in fb.recipe(local,variant)['parts'] if p['id']=='R_FB')
    assert parts['R_FB']['parameters']==fb.quantities(expected)
    assert parts['R_FB']['layout_ref']['status']=='unresolved'
    assert 'bn' not in parts['R_FB']['layout_ref']['terminal_map']
    assert 'RCQ' not in parts and 'RC_FB' not in parts
    if variant in fb.POSITIVE_VARIANTS:assert parts['C_FB']['parameters']==parts['C13']['parameters']
    compiled=rfdesign.whitebox.compile_whitebox(project,**sources)
    text=compiled['components'][0]['circuit_text']
    assert 'XR_FB FB_MID BASE SUBSTRATE rhigh' in text
    assert ('XC_FB COLLECTOR FB_MID cap_cmim' in text)==(variant in fb.POSITIVE_VARIANTS)
    assert compiled['physical_qualified'] is False
    baseline=ws.build_sources(project,pdk_source=local,component_ids=['pa_ch_00'])
    assert len(baseline['cells'][0]['devices'])==11
    assert all(d['id'] not in ('C_FB','R_FB') for d in baseline['cells'][0]['devices'])


@pytest.mark.parametrize('mutation',['net','model','dimension','body','extra_loss','omit','recipe'])
def test_source_mutations_rejected(project,local,mutation):
    sources=ws.build_sources(project,pdk_source=local,component_ids=['pa_ch_00'],recipe_variant=fb.FEEDBACK)
    cell=sources['cells'][0];parts={d['id']:d for d in cell['devices']}
    if mutation=='net':parts['C_FB']['connections']['PLUS']='BASE'
    elif mutation=='model':parts['R_FB']['primitive_id']='fixture_R'
    elif mutation=='dimension':parts['R_FB']['parameters']['l']['value']*=2
    elif mutation=='body':parts['R_FB']['connections']['bn']='0'
    elif mutation=='extra_loss':cell['devices'].append(deepcopy(parts['R_FB']))
    elif mutation=='omit':cell['devices'].remove(parts['C_FB'])
    else:cell['source']['recipe_version']=ws.VERSION+'.process_primitives'
    with pytest.raises(ValueError):ws.validate_source_agreement(project,sources,pdk_source=local)


def _projection(variant):
    # Synthetic translation-only masks independently specified; not PDK evidence.
    identifiers=['R1','C13','R_FB']+(['C_FB'] if variant==fb.FEEDBACK else [])
    shapes=[];terminals=[]
    for i,ident in enumerate(identifiers):
        x=i*20e-6
        shapes.append({'id':ident,'source_instance_id':'pa_ch_00.'+ident,'layer_id':'test_m1',
            'outer_m':[[x,0.],[x+2e-6,0.],[x+2e-6,3e-6],[x,3e-6]],'holes_m':[]})
        if ident=='C_FB':pairs={'PLUS':('PLUS','COLLECTOR'),'MINUS':('MINUS','FB_MID')}
        elif ident=='R_FB':pairs={'PLUS0':('1','FB_MID'),'MINUS0':('2','BASE')}
        else:pairs={}
        terminals += [{'id':'pa_ch_00.'+ident+'.'+pin,'circuit_binding':{'pin':model,'net':net}}
                      for pin,(model,net) in pairs.items()]
    return {'instances':[{'component_id':'pa_ch_00','master_id':'m','terminals':terminals}],
        'masters':{'m':{'source_component_id':'pa_ch_00','polygons':shapes,'mask_polygons_2d':[],
            'pa_feedback_recipe':{'version':fb.VERSION,'variant':variant,'physical_interconnect':'unconnected',
                'physical_qualified':False,'model_domain_qualified':False,'body_access_verified':False,'adopted':False}}}}


def test_translation_invariant_whole_mask_relation():
    assert fb.validate_projection(_projection(fb.FEEDBACK),'pa_ch_00',fb.FEEDBACK)['physical_connectivity_verified'] is False


def test_unknown_compiled_recipe_does_not_fall_back_to_baseline():
    with pytest.raises(ValueError,match='Unknown compiled'):
        fb.validate_compiled({'source':{'recipe_version':'generator.unknown'}},None)


@pytest.mark.parametrize('mutation',['missing','different_recipe','dimension','hole','layer','terminal','net','body_alias','unknown_recipe','false_promotion','recipe_missing'])
def test_projection_mutations_rejected(mutation):
    p=_projection(fb.FEEDBACK);shapes=p['masters']['m']['polygons'];part=shapes[-1]
    if mutation=='missing':shapes.pop()
    elif mutation=='unknown_recipe':
        with pytest.raises(ValueError,match='Unknown'):fb.validate_projection(p,'pa_ch_00','invented')
        return
    elif mutation=='false_promotion':p['masters']['m']['pa_feedback_recipe']['physical_qualified']=True
    elif mutation=='recipe_missing':del p['masters']['m']['pa_feedback_recipe']
    elif mutation=='different_recipe':
        with pytest.raises(ValueError):fb.validate_projection(p,'pa_ch_00',None)
        return
    elif mutation=='dimension':part['outer_m'][1][0]+=5e-9
    elif mutation=='hole':part['holes_m']=[[[60e-6+5e-9,5e-9],[60e-6+10e-9,5e-9],[60e-6+5e-9,10e-9]]]
    elif mutation=='layer':part['layer_id']='another'
    elif mutation=='terminal':p['instances'][0]['terminals'].pop()
    elif mutation=='net':p['instances'][0]['terminals'][-1]['circuit_binding']['net']='BASE'
    else:p['instances'][0]['terminals'][0]['circuit_binding']['pin']='bn'
    with pytest.raises(ValueError):fb.validate_projection(p,'pa_ch_00',fb.FEEDBACK)


@pytest.mark.parametrize('variant',fb.VARIANTS)
def test_real_generation_capsule_and_25c_preparation(project,local,tmp_path,variant):
    from metaclaw_solvers.rfic_array import physical_design as pd,channel_capsule as capsule,channel_circuit as cc
    candidate=pd.build(project,tmp_path/'geometry',pdk_source=local,
        component_ids=['pa_ch_00','pc_ch_00'],pa_recipe_variant=variant)
    original=deepcopy(candidate)
    projection=pd.geometry_projection(candidate,artifact_id='feedback_source_test',z_translation_m=.00015375)
    assert candidate==original
    assert candidate['pa_recipe_variant']==variant
    master=next(m for m in candidate['masters'].values() if m['kind']=='amplifier')
    recipe=master['manifest']['pa_feedback_recipe']
    assert recipe==fb.recipe(local,variant)
    assert master['manifest']['ports']==[]
    assert any(t['device_id'].endswith('.R_FB') and t['terminal']=='bn'
               for t in master['manifest']['unresolved_terminals'])
    result=capsule.prepare(project,projection,pdk_source=local,recipe_variant=variant)
    capsule.write(result,tmp_path/'capsule')
    cc._capsule(tmp_path/'capsule')
    assert '.temp 25\n' in cc.compile_deck({'VCC':1.4,'VBIAS':1.1})
    with pytest.raises(ValueError,match='recipe|roster'):
        capsule.prepare(project,projection,pdk_source=local,recipe_variant='process_primitives')
    # Mutate both the repeated reference and branch dimensions: equality to
    # each other is insufficient; regeneration from actual PDK must reject it.
    cell=deepcopy(result['whitebox']['components'][0])
    for part in cell['devices']:
        if part['local_id'] in ('R_FB','R1'):part['parameters']['l']['value']*=2
    with pytest.raises(ValueError,match='compact model'):
        fb.validate_compiled(cell,projection)
    if cc.MODEL_ROOT.is_dir():
        from metaclaw_core import yaml_io
        exe=tmp_path/'synthetic_never_executed.exe';exe.write_bytes(b'not executable')
        prepared=cc.prepare(tmp_path/'capsule',tmp_path/'diagnostic',executable=exe)
        assert prepared['development_recipe']['variant']==variant
        assert prepared['temperature_c']==25 and prepared['frozen_requirement']['target']['value']==20
        prepared['development_recipe']['physical_qualified']=True
        yaml_io.write_yaml(tmp_path/'diagnostic/request.yaml',prepared,overwrite=True)
        with pytest.raises(ValueError,match='recipe identity'):
            cc.validate_prepared(tmp_path/'diagnostic')


def test_1k_exact_source_masks_and_finite_pins_cannot_borrow_5k_reference(project,local,tmp_path):
    from metaclaw_solvers.rfic_array import physical_design as pd
    variant=fb.FEEDBACK_1K;expected=fb.recipe(local,variant)
    candidate=pd.build(project,tmp_path/'geometry',pdk_source=local,
        component_ids=['pa_ch_00','pc_ch_00'],pa_recipe_variant=variant)
    projection=pd.geometry_projection(candidate,artifact_id='one_k_actual_masks',z_translation_m=.00015375)
    def validate(value,source=local,recipe=expected):
        return fb.validate_projection(value,'pa_ch_00',variant,expected_recipe=recipe,pdk_source=source)
    assert validate(projection)['source_masks_consistent'] is True
    with pytest.raises(ValueError,match='Fresh source'):validate(projection,source=None)
    instance=next(i for i in projection['instances'] if i['component_id']=='pa_ch_00')
    master=projection['masters'][instance['master_id']]
    rfb=[s for s in master['polygons']+master['mask_polygons_2d'] if s.get('source_instance_id')=='pa_ch_00.R_FB']
    r1=[s for s in master['polygons']+master['mask_polygons_2d'] if s.get('source_instance_id')=='pa_ch_00.R1']
    assert fb._shape_signature(rfb)!=fb._shape_signature(r1)
    for mutation in ('mask','hole','layer','missing_mask','pin','pin_layer','5k_model_recipe','old_variant'):
        changed=deepcopy(projection);inst=next(i for i in changed['instances'] if i['component_id']=='pa_ch_00')
        cm=changed['masters'][inst['master_id']]
        shapes=cm['polygons']+cm['mask_polygons_2d'];s=next(s for s in shapes if s.get('source_instance_id')=='pa_ch_00.R_FB')
        if mutation=='mask':s['outer_m'][1][0]+=5e-9
        elif mutation=='hole':
            xs=[p[0] for p in s['outer_m']];ys=[p[1] for p in s['outer_m']];x=min(xs)+5e-9;y=min(ys)+5e-9
            s['holes_m']=[[[x,y],[x+5e-9,y],[x+5e-9,y+5e-9],[x,y+5e-9]]]
        elif mutation=='layer':s['layer_id']=next(k['id'] for k in changed['source_layers'] if k['id']!=s['layer_id'])
        elif mutation=='missing_mask':
            for field in ('polygons','mask_polygons_2d'):
                cm[field]=[item for item in cm[field] if item.get('source_instance_id')!='pa_ch_00.R_FB']
        elif mutation in ('pin','pin_layer'):
            pin=next(p for p in inst['terminals'] if p['id']=='pa_ch_00.R_FB.MINUS0')
            if mutation=='pin':pin['polygon_um'][0][0]+=.005
            else:pin['physical_layer_id']='process:Metal2'
        elif mutation=='5k_model_recipe':cm['pa_feedback_recipe']=fb.recipe(local,fb.FEEDBACK)
        else:cm['pa_feedback_recipe']['variant']=fb.FEEDBACK
        with pytest.raises(ValueError):validate(changed)


def test_1k_and_5k_recipe_parameters_are_independent_and_old_metadata_retained(local):
    old=fb.recipe(local,fb.FEEDBACK);before=deepcopy(old)
    new=fb.recipe(local,fb.FEEDBACK_1K);omitted=fb.recipe(local,fb.OPEN_1K)
    assert old==before and old['source_recipes']==['C13','R1']
    assert old['requested']['resistance_ohm']==5000.
    assert new['source_recipes']==['C13','phase_gate_rhigh_1000ohm']
    assert new['requested']['resistance_ohm']==1000.
    assert new['parts'][-1]==omitted['parts'][-1] and omitted['omitted_device_ids']==['C_FB']
    assert new['parts'][-1]['model_parameters']!=old['parts'][-1]['model_parameters']
