"""Owned saved-field selector diagnostic; no Analyze or geometry edits."""
import re
from . import quantities
from .finite_dielectric_reference import SOURCE_NAME,export_complex_probes
TYPES=('TotalFields','IncidentFields','ScatteredFields')

def source_state(hfss):
    sol=hfss.osolution
    state={'names':list(sol.GetAllSources()),'magnitudes':list(sol.GetAllSourceMagnitudes()),
           'phases':list(sol.GetAllSourcePhases()),'field_type':str(sol.GetFieldType()),
           'include_port_post_processing':sol.GetIncludePortPostProcessing()}
    if state['names']!=[SOURCE_NAME] or len(state['magnitudes'])!=1 or len(state['phases'])!=1:
        raise RuntimeError('Native single incident-source readback differs')
    if not quantities.quantities_equal('1V/m',str(state['magnitudes'][0]),dimension='electric_field',default_unit='V/m'):
        raise RuntimeError('Native incident-source magnitude changed')
    if not re.fullmatch(r'[+-]?0+(?:\.0*)?(?:deg)?',str(state['phases'][0]).strip()):
        raise RuntimeError('Native incident-source phase changed')
    if state['field_type'] not in TYPES or state['include_port_post_processing'] not in (False,0):
        raise RuntimeError('Unsupported native field selector or port normalization')
    return state

def export_decomposition(hfss,reference,*,root,audit,retain,stage,persist,panels=(16,),scalar_progress=False,q80_only=False):
    if type(q80_only) is not bool or (q80_only and (panels!=(80,) or not scalar_progress or reference['request']['refinement']!='fine_vacuum_intermediate')) or (not q80_only and panels not in ((16,),(32,64))):
        raise ValueError('Only predeclared native decomposition quadrature ladders allowed')
    baseline=source_state(hfss)
    if baseline['field_type']!='TotalFields':raise RuntimeError('Expected original TotalFields source state')
    result={'schema':'metaclaw.hfss.native-field-decomposition/1','panels':list(panels),'original_state':baseline,'fields':{},
            'geometry_modified':False,'analyze_called':False,'source_amplitude_or_phase_modified':False}
    try:
        for q in panels:
            for field_type in TYPES:
                hfss.osolution.EditSources([['FieldType:=',field_type,'IncludePortPostProcessing:=',False],
                    ['Name:=',SOURCE_NAME,'Magnitude:=',baseline['magnitudes'][0],'Phase:=',baseline['phases'][0]]])
                actual=source_state(hfss)
                if actual!={**baseline,'field_type':field_type}:
                    raise RuntimeError('Native selector did not change exactly as requested')
                def selected_audit():
                    saved=audit() # Saved project must remain TotalFields throughout.
                    live=source_state(hfss)
                    if live!={**baseline,'field_type':field_type}:raise RuntimeError('Native field selector drifted during export')
                    return {**saved,'saved_field_type':saved['native_field_type'],'native_field_type':live['field_type'],
                            'live_selector_readback':live,'postprocessing_selector_only':True}
                for name in ('A','B','C'):
                    stage('reference_decomposition_'+field_type+'_'+name+'_q'+str(q))
                    fields=export_complex_probes(reference,hfss.odesign.GetModule('FieldsReporter'),
                        solution='reference_setup : LastAdaptive',destination=root/('decomposition-'+field_type+'-'+name+'-q'+str(q)),
                        read_source=selected_audit,surface_panels=q,surface_name=name,expected_field_type=field_type,
                        scalar_stage=(lambda component:stage('reference_decomposition_'+field_type+'_'+name+'_q'+str(q)+'_'+component)) if scalar_progress else None,q80_only=q80_only)
                    result['fields'][field_type+'_'+name+'_q'+str(q)]=retain(fields,root/('decomposition-'+field_type+'-'+name+'-q'+str(q)+'.json'))
                    del fields
                    persist(result)
    finally:
        hfss.osolution.EditSources([['FieldType:=',baseline['field_type'],'IncludePortPostProcessing:=',False],
            ['Name:=',SOURCE_NAME,'Magnitude:=',baseline['magnitudes'][0],'Phase:=',baseline['phases'][0]]])
        restored=source_state(hfss)
        if restored!=baseline:raise RuntimeError('Original native source state was not exactly restored')
        result['restored_state']=restored;result['restored_exactly']=True;persist(result)
    return result
