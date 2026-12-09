"""Synthetic source-to-package boundaries; no solver, slicer or real results."""
import ast
from dataclasses import asdict
from pathlib import Path
import zipfile

import pytest

from simulation.capsule_resonator_hfss import data_protocol as data
from simulation.capsule_resonator_hfss import bambu_protocol as vendor
from simulation.capsule_resonator_hfss import export_helix_fabrication as helix

HERE = Path(helix.__file__).parent


def spec():
    return helix.HelixSpec('synthetic', 0.6, 1.45, 1.0, 0.5, 1.6, 0.45)


def test_actual_experiment_manifest_to_fabrication_reader_and_original_copy(tmp_path):
    source = (HERE/'vertical_open_stub_notch_filter.py').read_text(encoding='utf8')
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == 'write_manifest')
    scope = {'Path': Path, 'StubSpec': helix.HelixSpec, 'asdict': asdict,
             'data_protocol': data, 'EPSR_PLA': 2.57, 'TAND_PLA': 0.015}
    exec(compile(ast.Module(body=[node], type_ignores=[]), 'isolated-manifest-writer', 'exec'), scope)
    project = tmp_path/'synthetic.aedt'
    scope['write_manifest'](project, [spec()])  # Metadata only; never executes a model.
    manifest = tmp_path/'synthetic_manifest.yaml'
    assert helix.load_spec(manifest, 'synthetic') == spec()
    original = tmp_path/'synthetic_manifest.json'
    original.write_bytes(b'[{"name":"original-only"}]')
    assert helix.load_spec(original, 'synthetic') == spec()
    destination = tmp_path/'copy'; destination.mkdir()
    copied = data.copy_record_if_exists(original, destination)
    assert Path(copied).name == manifest.name and Path(copied).read_bytes() == manifest.read_bytes()
    manifest.write_bytes(b'broken: [')
    with pytest.raises(ValueError):
        helix.load_spec(original, 'synthetic')
    assert original.read_bytes() == b'[{"name":"original-only"}]'


def test_actual_package_keeps_vendor_json_and_owned_yaml(tmp_path):
    mesh = helix.Mesh()
    mesh.vertices = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]
    mesh.triangles = [(0, 1, 2)]
    path = tmp_path/'synthetic.3mf'
    helix.write_3mf(path, 'synthetic', {'pla': mesh, 'conductive_pla': mesh}, spec())
    with zipfile.ZipFile(path) as archive:
        assert 'Metadata/metaclaw_materials.json' not in archive.namelist()
        sidecar = data.loads(archive.read('Metadata/metaclaw_materials.yaml'))
        assert sidecar['storage_schema'] == data.SCHEMA
        assert sidecar['payload']['spec'] == asdict(spec())
        assert vendor.loads(archive.read('Metadata/project_settings.config'))['filament_type'] == ['PLA', 'PLA']
        assert vendor.loads(archive.read('Metadata/filament_sequence.json')) == {'plate_1': {'sequence': []}}
        assert b'application/yaml' in archive.read('[Content_Types].xml')
    assert helix.validate_3mf(path)['ok'] is True  # Structure only, not print qualification.
    with pytest.raises(FileExistsError):
        helix.write_3mf(path, 'synthetic', {'pla': mesh, 'conductive_pla': mesh}, spec())


def test_new_archive_and_vendor_profile_preserve_originals(tmp_path):
    source = tmp_path/'original.3mf'
    with zipfile.ZipFile(source, 'x') as archive:
        archive.writestr('[Content_Types].xml', '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"/>')
        archive.writestr('Metadata/metaclaw_materials.json', '{"historical":true}')
        archive.writestr('Metadata/project_settings.config', '{"vendor":true}')
    original_bytes = source.read_bytes()
    target = helix.add_or_replace_zip_entry(source, 'Metadata/metaclaw_materials.yaml', helix.material_sidecar('synthetic', spec()))
    assert source.read_bytes() == original_bytes
    with zipfile.ZipFile(target) as archive:
        assert archive.read('Metadata/project_settings.config') == b'{"vendor":true}'
        assert 'Metadata/metaclaw_materials.json' not in archive.namelist()
        assert b'application/yaml' in archive.read('[Content_Types].xml')
    with pytest.raises(FileExistsError):
        helix.add_or_replace_zip_entry(source, 'Metadata/metaclaw_materials.yaml', 'unused')
    profile = tmp_path/'synthetic-vendor-profile.json'
    vendor.write_profile(profile, {'name': 'synthetic', 'nozzle_diameter': ['0.4']})
    assert vendor.loads(profile.read_bytes())['name'] == 'synthetic'
    with pytest.raises(FileExistsError):
        vendor.write_profile(profile, {})
    with pytest.raises(ValueError):
        vendor.loads('{"name":"one","name":"two"}')
