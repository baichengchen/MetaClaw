"""Owned source-format pairing; no solver, service listener or RF generation."""
from pathlib import Path
import shutil
import subprocess

import pytest

from metaclaw_core.yaml_io import read_yaml
from metaclaw_solvers.sionna_ris import house_scene, city_scene

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("preset", ["house_reference", "city_reference"])
def test_current_and_retained_sources_are_semantically_equal_and_separately_named(preset):
    current = house_scene.source_path(preset)
    retained = house_scene.source_path(preset, source_format=house_scene.LEGACY_SOURCE_FORMAT)
    assert current.suffix == ".yaml" and retained.parent.name == "retained-v1"
    assert house_scene.load_source(preset) == house_scene.load_source(preset, source_format=house_scene.LEGACY_SOURCE_FORMAT)
    with pytest.raises(ValueError, match="format"):
        house_scene.source_path(preset, source_format="future/99")
    module = city_scene if preset == "city_reference" else house_scene
    assert module.description({"scenePreset": preset, "gridStepM": 20 if preset == "city_reference" else 1})["source_format"] == house_scene.SOURCE_FORMAT


@pytest.mark.parametrize("solver", ["sionna", "witwin"])
@pytest.mark.parametrize("preset", ["house_reference", "city_reference"])
def test_actual_producer_preparation_stops_before_native_identity(tmp_path, monkeypatch, solver, preset):
    """Execute only existing source/input preparation, then explicitly abort."""
    class NativeNotAuthorized(Exception):
        pass
    def stop():
        raise NativeNotAuthorized("fixture: native work is forbidden")
    if solver == "sionna":
        from metaclaw_solvers.sionna_ris import house_worker as worker
        from metaclaw_solvers.sionna_ris.records import read as read_record
        monkeypatch.setattr(worker, "native_identity", stop)
    else:
        from metaclaw_solvers.witwin_ris import worker
        from metaclaw_solvers.witwin_ris.records import read as read_record
        monkeypatch.setattr(worker.native, "identity", stop)
    request = {"scenePreset": preset, "gridStepM": 20 if preset == "city_reference" else 1, "maxCandidates": 1,
               "frequencyHz": 900e6 if preset == "city_reference" else 60e9, "phaseDesign": "closed_form_focus_v1", "angleLimitDeg": 60}
    with pytest.raises(NativeNotAuthorized):
        worker.run(tmp_path, request)
    input_record = read_record(tmp_path / "input.yaml")
    assert input_record["scene"]["source_format"] == house_scene.SOURCE_FORMAT
    current = house_scene.source_path(preset)
    assert (tmp_path / current.name).read_bytes() == current.read_bytes()
    assert current.name in input_record["sourceSha256"]
    assert {"records.py", "yaml_io.py"} <= set(input_record["sourceSha256"])
    assert current.with_suffix(".json").name not in input_record["sourceSha256"]
    assert read_yaml(tmp_path / "effective-house.yaml") == input_record["scene"]["houseDefinition"]
    assert not (tmp_path / "effective-house.json").exists()
    assert not (tmp_path / "result.json").exists()
    assert not (tmp_path / "result.yaml").exists()


def test_browser_admits_retained_results_and_versioned_software_bindings_without_native(tmp_path):
    completed = subprocess.run([shutil.which("node"), "-e", r'''
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const root=process.argv[1],ctx={window:{},structuredClone,TextEncoder,TextDecoder,Uint8Array};
for(const file of ['yaml-data.js','scene-coverage-source.js','scene-house-configuration.js','scene-house-phase.js','scene-house-contract.js','scene-witwin-contract.js'])vm.runInNewContext(fs.readFileSync(root+'/python/simulation/static/'+file,'utf8'),ctx);
const codec=ctx.MetaClawYaml,source=ctx.window.MetaClawCoverageSource;
assert.throws(()=>source.file('house_reference','unknown'));
const cases=[
 ['sionna','house','python/metaclaw_solvers/sionna_ris/tests/fixtures/native-house-closed-form-60ghz.json'],
 ['sionna','city','python/metaclaw_solvers/sionna_ris/tests/fixtures/native-city-closed-form-900mhz.json'],
 ['witwin','house','research/artifacts/witwin-coverage-20260909/house/b43d8eb4b6eb40bfb6097f8bfe19efd5/result.json'],
 ['witwin','city','research/artifacts/witwin-coverage-20260909/city/f55dd13063d64320bfc8ee51890d6b99/result.json'],
];
for(const [solver,preset,fixture]of cases){
 const r=codec.parse(fs.readFileSync(root+'/'+fixture,'utf8'));
 const old=codec.parse(fs.readFileSync(root+'/python/simulation/static/scenes/'+source.file(preset+'_reference',source.LEGACY),'utf8'));
 const current=codec.parse(fs.readFileSync(root+'/python/simulation/static/scenes/'+source.file(preset+'_reference',source.YAML),'utf8'));
 assert.equal(codec.equal(old,current),true);
 const validate=(solver==='sionna'?ctx.window.MetaClawHouseContract:ctx.window.MetaClawWiTwinContract).validateResult;
 const originalText=fs.readFileSync(root+'/'+fixture,'utf8');
 const admitted=validate(r,r.request,old,r.binding.geometrySourceSha256,source.LEGACY);
 assert.equal(admitted.best.id,r.best.id);
 // A format-only SOFTWARE fixture; no claim of a new native result.
 const candidate=structuredClone(r),syntheticIdentity='2'.repeat(64);
 candidate.scene.source_format=candidate.binding.source_format=source.YAML;
 for(const key of ['sourceSha256','geometrySha256','baseGeometrySha256'])candidate.scene[key]=syntheticIdentity;
 for(const key of ['geometrySourceSha256','baseGeometrySha256'])candidate.binding[key]=syntheticIdentity;
 delete candidate.binding.sourceSha256[preset+'-reference.json'];
 candidate.binding.sourceSha256[preset+'-reference.yaml']=syntheticIdentity;
 assert.equal(validate(candidate,candidate.request,current,syntheticIdentity,source.YAML).best.id,r.best.id);
 const reject=change=>{const bad=structuredClone(candidate);change(bad);assert.throws(()=>validate(bad,bad.request,current,syntheticIdentity,source.YAML));};
 reject(v=>delete v.binding.source_format);
 reject(v=>v.scene.source_format='unknown');
 reject(v=>v.binding.source_format=source.LEGACY);
 reject(v=>delete v.binding.sourceSha256[preset+'-reference.yaml']);
 reject(v=>v.scene.houseDefinition.ris.positionM[0]+=.01);
 assert.throws(()=>validate(r,r.request,current,r.binding.geometrySourceSha256,source.YAML));
 assert.equal(fs.readFileSync(root+'/'+fixture,'utf8'),originalText);
}
process.stdout.write('4 retained admissions, 4 format-only software fixtures, 24 format/scope/geometry rejections; no native work\n');
''', str(ROOT)], capture_output=True, text=True, timeout=60)
    assert completed.returncode == 0, completed.stdout + completed.stderr
