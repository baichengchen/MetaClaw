"""Source-bound complete PCB control rosters; all comparison math is Rust.

The callback must be the bound pcb3d-observation operation runner. Results
remain unqualified; these gates do not manufacture a native/source receipt.
"""
from . import pcb_line_v2 as source,pcb_line_canonical as canonical
from .pcb_line_3d_exports import matrix_request,matrix_reference_rows


def _reference(value):
    source.require(type(value)is dict and value.get('schema')=='metaclaw.pcb3d-complete-raw-reference/2'
        and value.get('strict_network_admission',{}).get('production_parser_passed')is True,
        'complete original admitted native PCB3D reference required')
    d=value['source'];expected=source.declaration(d['case'])
    source.require(source.values_equal(d,expected),'exact v2 reference source required')
    source.require(source.values_equal(value.get('canonical_binding'),canonical.bind_v2(d['case'])['metadata']['canonical_design']),
        'reference canonical source binding differs')
    rows=value.get('rows')
    source.require(type(rows)is list and [v.get('frequency_hz')for v in rows]==list(source.DIRECT_HZ),
        'all ten ordered original frequencies required')
    for row in rows:
        refs=row.get('field_loss_references')
        source.require(type(refs)is list and [v.get('count')for v in refs]==[64,128,256,512],
            'all four original quadrature levels required')
        source.require(all(type(v.get('reference'))is dict and v['reference'].get('temperature_k')==300.15
            and v['reference'].get('psd_convention')=='classical-two-sided-per-Hz'for v in refs),
            'exact passive bath convention required')
    return d,rows


def _matrix_rows(rows,invoke):
    """Recompute the gates and operators from raw powers, never saved flags/G."""
    results=[];fresh=[]
    for row in rows:
        source.require(type(row.get('measurements'))is dict,'complete original raw coherent measurements required')
        result=invoke(matrix_request(row,300.15))
        source.require(result.get('schema')=='metaclaw.pcb3d-full-matrix-refinement/2',
            'actual bound full-matrix result required')
        refs=matrix_reference_rows(result,300.15)
        results.append(result);fresh.append(dict(row,field_loss_references=refs))
    source.require(all(v.get('accepted')is True for v in results),
        'both-basis/all-bath final-two matrix gates must be recomputed and pass')
    return fresh


def compare_sensitivity(references,invoke):
    source.require(type(references)is list and len(references)==5,'exact five orthogonal controls required')
    parsed=[_reference(v)for v in references]
    parsed=[(d,_matrix_rows(rows,invoke))for d,rows in parsed]
    levels={d['level']for d,_ in parsed}
    source.require(len(levels)==1,'aperture/exterior comparisons require identical mesh/modal level')
    by_pair={(d['aperture_scale'],d['exterior_scale']):rows for d,rows in parsed}
    source.require(set(by_pair)==set(source.PAIRS),'missing/duplicate/extra physical aperture/exterior case')
    comparisons=[]
    for family,pairs in [('aperture',[(1.,8.),(1.5,8.),(2.,8.)]),('exterior',[(2.,4.),(2.,6.),(2.,8.)])]:
        for left,right in zip(pairs,pairs[1:]):
            for a,b in zip(by_pair[left],by_pair[right]):
                for x,y in zip(a['field_loss_references'],b['field_loss_references']):
                    result=invoke(dict(action='compare_operators',left_s=a['scattering'],right_s=b['scattering'],
                        field_g=x['reference']['total_loss_admittance_s'],model_g=y['reference']['total_loss_admittance_s']))
                    comparisons.append(dict(family=family,left=left,right=right,frequency_hz=a['frequency_hz'],count=x['count'],result=result))
    source.require(len(comparisons)==160,'both adjacent/all10/all4 control comparisons required')
    return dict(schema='metaclaw.pcb3d-control-comparison/2',rows=comparisons,
        accepted=all(v['result'].get('accepted')is True for v in comparisons),physical_qualified=False)


def compare_model(reference,model,invoke,*,validate_model_source):
    """Model source/identity is independently admitted by its producer first."""
    _,rows=_reference(reference)
    source.require(callable(validate_model_source),'actual independent model producer admission required')
    admitted=validate_model_source(model)
    source.require(type(model)is dict and source.values_equal(admitted,model)
        and type(model.get('source_artifact'))is str and bool(model['source_artifact'])
        and model.get('native_reference_fitted')is False,'independent unfitted model source artifact required')
    source.require([v.get('frequency_hz')for v in model.get('rows',[])]==list(source.DIRECT_HZ),
        'complete original model band required')
    rows=_matrix_rows(rows,invoke)
    results=[]
    for row,target in zip(rows,model['rows']):
        for level in row['field_loss_references']:
            result=invoke(dict(action='compare_operators',left_s=row['scattering'],right_s=row['scattering'],
                field_g=level['reference']['total_loss_admittance_s'],model_g=target['hermitian_admittance_s']))
            results.append(dict(frequency_hz=row['frequency_hz'],count=level['count'],result=result))
    return dict(rows=results,accepted=all(v['result'].get('accepted')is True for v in results),
        model_source_artifact=model['source_artifact'],physical_qualified=False,
        remaining=['independent complex line2%','mode/mesh controls','fit/training/holdout gates'])
