"""Actual file/scene binding regression; no GDS evaluation or solver."""
from copy import deepcopy
import pytest
from metaclaw_solvers.rfic_array.physical_design import copy_master


def source(tmp_path):
    root=tmp_path/'source';root.mkdir();file=root/'original.gds'
    file.write_bytes(b'opaque test bytes: geometry is not evaluated by copy_master')
    target=tmp_path/'destination';target.mkdir()
    master={'gds_path':'original.gds','scene':{'source':{'path':str(file),'top_cell':'TOP'},
        'flattened_shapes':[{'id':'retained','ownership':'external_access_partition_pending'}]},
        'manifest':{'eight_gate_routes':'retained'}}
    return root,target,master


def test_copy_binds_scene_to_actual_new_bytes_and_keeps_original(tmp_path):
    root,target,master=source(tmp_path);original=deepcopy(master)
    result=copy_master(master,root,target,relative_output='new/component.gds')
    assert master==original
    assert result['scene']['source']['path']==str(target/'new/component.gds')
    assert (target/'new/component.gds').read_bytes()==(root/'original.gds').read_bytes()
    assert result['scene']['flattened_shapes']==master['scene']['flattened_shapes']
    assert result['manifest']==master['manifest']
    with pytest.raises(FileExistsError):copy_master(master,root,target,relative_output='new/component.gds')


@pytest.mark.parametrize('defect',['stale_scene','escape_source','escape_destination'])
def test_cross_bound_copy_is_rejected_before_writing(tmp_path,defect):
    root,target,master=source(tmp_path)
    elsewhere=tmp_path/'other.gds';elsewhere.write_bytes((root/'original.gds').read_bytes())
    kwargs={}
    if defect=='stale_scene':master['scene']['source']['path']=str(elsewhere)
    elif defect=='escape_source':master['gds_path']='../other.gds';master['scene']['source']['path']=str(elsewhere)
    else:kwargs['relative_output']='../escape.gds'
    with pytest.raises(ValueError):copy_master(master,root,target,**kwargs)
    assert not list(target.rglob('*.gds'))
