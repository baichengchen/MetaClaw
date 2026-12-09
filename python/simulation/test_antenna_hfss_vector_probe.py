"""Closed diagnostic vector probe; synthetic headers never prove native layout."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import antenna_vector_probe as probe
from simulation.adapters.hfss_construction.data_protocol import require_yaml_path,document_bytes


@pytest.mark.parametrize('layout',['interleaved','blocked'])
@pytest.mark.parametrize('defect',['none','source_changed','unknown_header'])
def test_probe_recovers_unique_layout_from_all_scalar_components(tmp_path,monkeypatch,layout,defect):
    points=[[-3.,1.,2.],[3.,2.,1.]]
    class Calc:
        def CalcStack(self,_):self.ops=[]
        def EnterQty(self,q):self.q=q
        def CalcOp(self,op):self.ops.append(op)
        def ExportToFile(self,path,point_path,solution,intrinsics,options):
            assert solution=='study_design : DesignSweep' and intrinsics==probe.INTRINSICS and options==probe.OPTIONS
            actual=[[float(v) for v in line.split()] for line in Path(point_path).read_text().splitlines()[1:]]
            assert actual==points
            vector=not self.ops
            header=('Complex Vector data "<'+','.join(self.q+a for a in 'xyz')+'>"' if vector
                    else 'Scalar data "component"')
            if defect=='unknown_header' and vector:header='Unknown native data header'
            rows=[]
            for j,p in enumerate(points):
                z=[complex((a+1)*p[a]+j+.123,(-1)**a*(a+2)+.456*j) for a in range(3)]
                if self.q=='H':z=[v*(2-3j) for v in z]
                if vector:
                    values=([v for c in z for v in (c.real,c.imag)] if layout=='interleaved'
                        else [v.real for v in z]+[v.imag for v in z])
                else:
                    axis=('ScalarX','ScalarY','ScalarZ').index(self.ops[0])
                    values=[z[axis].real if self.ops[1]=='Real' else z[axis].imag]
                rows.append(' '.join(format(v,'.17g') for v in p+values))
            Path(path).write_text(header+'\n'+'\n'.join(rows)+'\n')
    hfss=SimpleNamespace(odesign=SimpleNamespace(GetModule=lambda _:Calc()),
        modeler=SimpleNamespace(object_names=['Cu','PLA','Region']))
    from simulation.adapters.hfss_construction import antenna_power
    source_reads=[]
    def source(*args):
        source_reads.append(1)
        return {'verified':True,'incident_power_w':2. if defect=='source_changed' and len(source_reads)>1 else 1.}
    monkeypatch.setattr(antenna_power,'source_readback',source)
    monkeypatch.setattr(probe,'physical_and_exterior',lambda *a:([-1.,1.]*3,[-10.,10.]*3))
    backend=SimpleNamespace(write_json_create_once=lambda p,r:require_yaml_path(p).write_bytes(document_bytes(r)))
    doc={'metadata':{'canonical_design':{'request':{'hfss_numerics':{
        'complex_vector_probe':{'points_m':points},'retained_export':{}}}}}}
    def run():return probe.export_from_request(hfss,doc,{},
            {'frequencies_hz':[60e9],'solution':'study_design : DesignSweep'},tmp_path/'out',backend,
            project_path=tmp_path/'owned.aedt')
    if defect=='source_changed':
        with pytest.raises(ValueError,match='source or object roster changed'):run()
        from simulation.adapters.hfss_construction.data_protocol import loads
        result=loads((tmp_path/'out/complex-vector-probe.yaml').read_bytes())
        assert result['status']=='failed' and result['errors'];return
    result=run()
    if defect=='unknown_header':
        assert result['status']=='failed' and result['exact_component_agreement'] is False
        assert set(result['quantities'])=={'E','H'} and len(result['native_files'])==18
        return
    assert result['status']=='completed' and result['exact_component_agreement'] is True
    assert result['native_source_unchanged'] and result['geometry_modified'] is False
    expected='interleaved_real_imag' if layout=='interleaved' else 'real_xyz_then_imag_xyz'
    assert {q['layout_comparison']['uniquely_verified_layout'] for q in result['quantities'].values()}=={expected}
    assert len(result['native_files'])==18 and all(Path(p).is_file() for p in result['native_files'])
    assert result['unit_provenance']['native_unit_getter_used'] is False
    assert result['scientifically_qualified'] is False and result['production_timing_eligible'] is False


@pytest.mark.parametrize('change', ['wrong_header','truncated','nan','point','extra_column'])
def test_vector_parser_rejects_unproven_layouts_and_incomplete_data(tmp_path,change):
    header='Complex Vector data "<Ex,Ey,Ez>"'
    row='0 0 0 1 2 3 4 5 6'
    if change=='wrong_header':header='Vector data "<Ex,Ey,Ez>"'
    if change=='truncated':row=''
    if change=='nan':row='0 0 0 nan 2 3 4 5 6'
    if change=='point':row='1 0 0 1 2 3 4 5 6'
    if change=='extra_column':row+=' 7'
    path=tmp_path/'vector.fld';path.write_text(header+'\n'+row+'\n')
    with pytest.raises(ValueError):probe.parse_vector(path,[[0,0,0]],'E')


def test_no_tolerance_or_best_fit_makes_vector_match():
    parsed={'rows':[[0,0,0,1,2,3,4,5,6]]}
    scalars={0:{'Real':[1.],'Imag':[2.]},1:{'Real':[3.],'Imag':[4.]},2:{'Real':[5.],'Imag':[6.+1e-14]}}
    assert probe.compare_layouts(parsed,scalars)['exact_component_agreement'] is False
    flat={a:{'Real':[0.],'Imag':[0.]} for a in range(3)}
    assert probe.compare_layouts({'rows':[[0.]*9]},flat)['uniquely_verified_layout'] is None


def test_vector_probe_is_closed_and_only_retained_isolated_scope():
    from simulation.simir.antenna_scene import validate_hfss_numerics
    spec={'points_m':[[-3.,0.,0.],[3.,0.,0.]]}
    value={'complex_vector_probe':spec,'execution_policy':'isolated_readonly_dso_v1',
        'retained_export':{'action':'reopen_existing_solution_only','source_run_root':str(Path('tmp/source').resolve())}}
    assert validate_hfss_numerics(value)['complex_vector_probe']==spec
    for changed in ({'points_m':[[1,2,3]]},{'points_m':[[1,2,3],[1,2,3]]},
                    {'points_m':[[1,2,3],[4,5,float('inf')]]},spec|{'tolerance':1e-5}):
        with pytest.raises(ValueError):probe.controls(changed)
    del value['retained_export']
    with pytest.raises(ValueError):validate_hfss_numerics(value)
