"""Focused metadata fixtures; no native process or demonstration evaluation."""
import ast
from pathlib import Path
import numpy as np
import pytest
from metaclaw_core import yaml_io
from filterlib import demo_exotic_three_path as hydra
from scripts import verify_observability_native_openems as verifier


def test_hydra_typed_yaml_and_existing_output_rejected_before_synthesis(tmp_path,monkeypatch):
    monkeypatch.setattr(hydra,'synthesize_three_path',lambda *a,**k: pytest.fail('Unexpected synthesis'))
    with pytest.raises(FileExistsError):
        hydra.run_demo(tmp_path)
    target=tmp_path/'typed.yaml'
    hydra._write_json(target,{'matrix':np.array([[1.0,2.0]]),'path':Path('fixture')})
    assert yaml_io.read_yaml(target)=={'matrix':[[1.0,2.0]],'path':'fixture'}
    with pytest.raises(FileExistsError):
        hydra._write_json(target,{'changed':True})


def test_native_metadata_writer_and_reader_generation(tmp_path):
    source=Path(__file__).parents[1]/'run_observability_native_openems.py'
    tree=ast.parse(source.read_text(encoding='utf-8'))
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='_atomic_json')
    namespace={'Path':Path,'yaml_io':yaml_io}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),namespace)
    target=tmp_path/'report.yaml'
    namespace['_atomic_json'](target,{'schema':verifier.SCHEMA})
    assert yaml_io.read_yaml(target)['schema'].endswith('/5.0')
    with pytest.raises(FileExistsError):
        namespace['_atomic_json'](target,{})
    with pytest.raises(ValueError,match='retained original'):
        verifier.verify(tmp_path/'report.json')
    old=tmp_path/'renamed.yaml';yaml_io.write_yaml(old,{'schema':'metaclaw.observability-native-openems-calibration/4.0'})
    with pytest.raises(ValueError,match='schema'):
        verifier.verify(old)
