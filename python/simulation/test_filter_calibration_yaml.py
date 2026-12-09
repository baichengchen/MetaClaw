"""Serialization checks only; all native calls are replaced by fixtures."""
import json
from pathlib import Path

import numpy as np
import pytest

from metaclaw_core import yaml_io
from filterlib import artifact_io, calibrate_couplings as calibration, export
from filterlib import demo_calibrated_rerun as rerun
from filterlib import demo_planar_pla as planar
from filterlib import demo_true_branched as branched


@pytest.mark.parametrize('writer', [artifact_io.write_artifact, export.write_geometry_yaml, rerun._write_yaml, planar._write_yaml, branched._write_yaml])
def test_owned_artifact_writers_preserve_numpy_data_and_reject_json(writer, tmp_path):
    value = {'shape': np.array([[1., 2.5]]), 'count': np.int64(9007199254740993), 'flags': (True, None), 'text': 'copper: 铜'}
    path=tmp_path/'sample.yaml'
    writer(path, value)
    assert yaml_io.read_yaml(path) == {'shape': [[1.,2.5]], 'count':9007199254740993,'flags':[True,None],'text':'copper: 铜'}
    with pytest.raises(ValueError):writer(tmp_path/'forbidden.json',value)
    with pytest.raises(ValueError):writer(tmp_path/'nonfinite.yaml',{'v':np.float64(float('nan'))})
    assert not (tmp_path/'forbidden.json').exists()


def test_calibration_precedence_keeps_original_and_rejects_bad_current(tmp_path):
    legacy=tmp_path/'calib.json';raw=json.dumps({'fixture':'original'}).encode();legacy.write_bytes(raw)
    assert artifact_io.calibration_path(tmp_path/'calib.yaml') == legacy
    assert artifact_io.read_artifact_bytes(legacy) == ({'fixture':'original'},raw)
    fresh=tmp_path/'calib.yaml';fresh.write_text('duplicate: 1\nduplicate: 2\n')
    assert artifact_io.calibration_path(legacy) == fresh
    with pytest.raises(ValueError,match='[Dd]uplicate'):
        artifact_io.read_artifact_bytes(fresh)
    assert legacy.read_bytes() == raw


def test_probe_passes_yaml_geometry_to_existing_native_boundary(monkeypatch,tmp_path):
    from filterlib import hfss_validate
    captured={}
    def fake_validate(path, **kwargs):
        captured['path']=Path(path);captured['data']=yaml_io.read_yaml(path)
        return {'s2p_path':str(tmp_path/'synthetic.s2p')}
    monkeypatch.setattr(hfss_validate,'validate_geometry',fake_validate)
    monkeypatch.setattr(calibration,'parse_touchstone',lambda path: {'freq_hz':[1.,2.]})
    geometry=calibration.two_resonator_probe(.25,'magnetic')
    result=calibration._run_hfss_probe(geometry,'mock-probe',2.44e9,tmp_path)
    assert captured['path'].suffix=='.yaml' and captured['data']==geometry
    assert result['_geom_path']==str(captured['path'])
    assert not list(tmp_path.rglob('*.json'))
