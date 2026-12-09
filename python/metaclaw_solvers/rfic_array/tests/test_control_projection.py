"""Display-export boundary with synthetic injected GDS, never native evidence."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from metaclaw_core.rfdesign.tests.test_controller_layout import supplied
from metaclaw_solvers.rfic_array import control_layout as subject


def test_export_uses_verified_source_and_preserves_integer_masks_holes_and_pins(tmp_path,monkeypatch):
    project,expected=supplied();value=expected['masters']['synthetic_buf']
    record=dict(artifact_id=expected['artifact_id'],source_binding=expected['source_binding'],
        source_input=expected['source_input'],site=expected['site'],bounds_um=expected['bounds_um'],
        source_master_views={'synthetic_buf':dict(lef={k:deepcopy(value[k]) for k in ('width_um','height_um','pins')},
            spice_terminal_order=value['spice_terminal_order'],spice_subcircuit=value['spice_subcircuit'])},
        instances=[dict(expected['instances'][0],cell_type='synthetic_buf',
            pins={p:dict(net_id=n) for p,n in expected['instances'][0]['connections'].items()})],
        nets=expected['nets'],ports=expected['ports'],execution_ids=expected['provenance']['execution_ids'],
        limitations=['Synthetic export only'],blockers=['Unplaced and unrouted'])
    (tmp_path/'physical.json').write_bytes(b'SYNTHETIC_RECORD');(tmp_path/'control.gds').write_bytes(b'SYNTHETIC_GDS')
    called=[]
    def verify(root,**kwargs):
        assert root==tmp_path and kwargs['project']==project;called.append(True);return record
    monkeypatch.setattr(subject,'verify',verify)
    def point(x,y):return SimpleNamespace(x=x,y=y)
    class Polygon:
        def each_point_hull(self):return [point(*p) for p in [[0,0],[480,0],[480,3780],[0,3780]]]
        def holes(self):return 1
        def each_point_hole(self,i):assert i==0;return [point(*p) for p in [[10,10],[20,10],[20,20],[10,20]]]
    class Transform:
        def __mul__(self,p):return p
    class Iterator:
        shape_flags=None
        def each(self):
            text=SimpleNamespace(string='A',trans=SimpleNamespace(disp=point(20,100)))
            return [SimpleNamespace(shape=lambda:SimpleNamespace(text=text),trans=lambda:Transform())]
    class Cell:
        def begin_shapes_rec(self,index):return Iterator()
    class Layout:
        dbu=.001
        def read(self,path):assert Path(path).read_bytes()==b'SYNTHETIC_GDS'
        def cell(self,name):assert name=='synthetic_buf';return Cell()
        def layer_indices(self):return [0]
        def get_info(self,index):return SimpleNamespace(layer=8,datatype=0)
    api=SimpleNamespace(Layout=Layout,Shapes=SimpleNamespace(SRegions=1,STexts=2),
        Region=lambda iterator:SimpleNamespace(each=lambda:[Polygon()]),Point=point)
    result=subject.projection(tmp_path,project=project,ledger=None,authority_ref='SYNTHETIC',layout_api=api)
    assert called==[True]
    assert result['masters']['synthetic_buf']['polygons'][0]['holes_dbu']==[[[10,10],[20,10],[20,20],[10,20]]]
    assert result['masters']['synthetic_buf']['texts'][0]['point_dbu']==[20,100]
    assert result['instances']==expected['instances'] and result['nets']==expected['nets']
    assert result['parent_placement'] is None and result['physical_qualified'] is False
    assert result['provenance']['source_gds_bytes']==len(b'SYNTHETIC_GDS')
