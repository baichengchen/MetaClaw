"""Format boundary only: no synthesis search, HFSS process or native evidence."""
from copy import deepcopy
import pytest
from metaclaw_core.yaml_io import loads, write_yaml
from filterlib.planar_web import DEFAULT_PLA_WEB_SPEC, _geometry, validate_planar_web_spec, export_planar_geometry
from filterlib import hfss_validate


def test_planar_yaml_export_retains_ports_units_and_rejects_inconsistent_copper():
    configuration = validate_planar_web_spec(deepcopy(DEFAULT_PLA_WEB_SPEC))
    geometry = _geometry([{'width_mm': 2.0, 'gap_mm': 2.0, 'length_mm': 15.0}] * 4, configuration)
    result = export_planar_geometry(geometry, 'yaml')
    assert result['filename'] == 'filter_planar_geometry.yaml'
    assert not result['content'].lstrip().startswith('{')
    recovered = loads(result['content'])
    assert recovered == geometry and recovered['ports'] == geometry['ports']
    changed = deepcopy(geometry)
    changed['ports'][0]['x_mm'] += 1
    with pytest.raises(ValueError, match='disagree'):
        export_planar_geometry(changed, 'yaml')


def test_geometry_reader_rejects_duplicate_yaml_before_domain_validation(tmp_path):
    path = tmp_path / 'bad.yaml'
    path.write_text('schema: a\nschema: b\n', encoding='utf-8')
    with pytest.raises(ValueError, match='not valid YAML'):
        hfss_validate.load_geometry(path)
