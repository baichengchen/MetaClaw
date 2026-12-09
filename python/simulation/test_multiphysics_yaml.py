from pathlib import Path
from types import SimpleNamespace
import pytest
from metaclaw_core import yaml_io
import cad_generator
import multiphysics_router as router


def test_multiphysics_generated_yaml_blocks_round_trip_and_reject_ambiguous_data():
    text = router.build_deterministic_multiphysics_response('box at 60 GHz')
    parsed = router.parse_multiphysics_response(text, 'box at 60 GHz')
    assert parsed['cadquery_payload']['shape'] == 'box'
    assert parsed['pyaedt_payload']['simulation']['frequency_ghz'] == 60.0
    assert '```cadquery-yaml\n' in text
    assert not parsed['cadquery_block'].startswith('{')
    for body in ('shape: box\nshape: cylinder', 'Explanation\n{"shape":"box"}', '[box]'):
        with pytest.raises(ValueError):
            router.parse_multiphysics_response('```cadquery-yaml\n' + body + '\n```')
    with pytest.raises(ValueError, match='repeated'):
        router.parse_multiphysics_response(text + '\n```cadquery-yaml\nshape: cylinder\n```')


def test_cad_metadata_yaml_uses_existing_typed_result_without_native_cad(tmp_path, monkeypatch):
    cq = SimpleNamespace(exporters=SimpleNamespace(export=lambda *_args, **_kwargs: None))
    model = SimpleNamespace(val=lambda: SimpleNamespace(Volume=lambda: 2.5))
    # USD BRep is the default kernel where its interpreter is installed (2026-11-12) and
    # would build a real solid; this check owns the CadQuery compatibility route with stubs.
    monkeypatch.setenv(cad_generator.KERNEL_ENV, 'cadquery')
    monkeypatch.setattr(cad_generator, '_load_cadquery', lambda: cq)
    monkeypatch.setattr(cad_generator, '_build_shape', lambda *_args: model)
    result = cad_generator.generate_basic_shape(shape='box', name='fixture', output_root=tmp_path)
    path = Path(result['files']['metadata'])
    assert path.suffix == '.yaml'
    assert yaml_io.read_yaml(path) == result
    assert result['geometry_kernel'] == 'cadquery'
    assert result['volume_mm3'] == 2.5
    assert not path.with_suffix('.json').exists()
