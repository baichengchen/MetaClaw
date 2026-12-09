"""Primary owned-data seams; no app startup, native execution or live state."""
from html import unescape
import re
import pytest

from metaclaw_core import yaml_io
from simulation import design_iteration_loop as loop
from simulation import export_configurator as export


def test_exported_catalog_yaml_is_inert_and_reads_actual_template(monkeypatch):
    rows = [{'key': 'fixture', 'label': '</pre><script>alert(1)</script>', 'description': '& < > Ω'}]
    monkeypatch.setattr(export, 'public_skill_catalog', lambda: rows)
    page = export.render_static_page(export.TEMPLATE.read_text(encoding='utf-8'))
    encoded = re.search(r'<pre id="simulation-skill-catalog" hidden>(.*?)</pre>', page, re.S).group(1)
    assert '<script>' not in encoded and '&lt;' in encoded
    assert yaml_io.loads(unescape(encoded)) == rows
    assert 'globalThis.MetaClawYaml.parse($("#simulation-skill-catalog").textContent)' in page
    with pytest.raises(export.ExportError, match='exactly one'):
        export.render_static_page(export.TEMPLATE.read_text(encoding='utf-8').replace('id="simulation-skill-catalog"', 'id="changed"'))


def test_state_current_pair_keeps_original_and_refuses_current_corruption(tmp_path, monkeypatch):
    runtime = tmp_path/'.metaclaw/runtime'; runtime.mkdir(parents=True)
    original = runtime/'design_iteration_state.json'
    original.write_text('{"status":"original","iteration_count":8}', encoding='utf-8')
    before = original.read_bytes()
    assert loop.load_latest_design_iteration_state(tmp_path)['status'] == 'original'
    result = {'status':'ready', 'iterations':[], 'assessment': {'phases': [], 'next_actions': []}}
    loop._write_artifacts(result, output_root=tmp_path)
    current = loop.load_latest_design_iteration_state(tmp_path)
    assert current['schema'] == 'metaclaw.design-iteration-state/2'
    assert current['status'] == 'ready'
    assert original.read_bytes() == before
    (runtime/'design_iteration_state.yaml').write_text('status: corrupt\n', encoding='utf-8')
    assert loop.load_latest_design_iteration_state(tmp_path)['status'] == 'error'
    assert yaml_io.read_yaml(result['result_file'])['schema'] == 'metaclaw.design-iteration-result/2'


def test_native_sweep_reader_accepts_exact_yaml_and_original_input(tmp_path):
    from simulation.test_design_workflows import retained_result
    from simulation.design_workflows import native_s11_evidence
    import hashlib
    from pathlib import Path
    result = retained_result(tmp_path, points=9)
    original_result = native_s11_evidence(result)
    original = Path(result['paths']['simir_input']); before = original.read_bytes()
    current = original.with_suffix('.yaml')
    yaml_io.write_yaml(current, yaml_io.loads(before))
    raw = current.read_bytes()
    result['paths']['simir_input'] = str(current)
    result['hashes']['simir_input'] = {'sha256': hashlib.sha256(raw).hexdigest(), 'size_bytes': len(raw)}
    evidence = native_s11_evidence(result)
    assert evidence['samples'] == original_result['samples']
    assert evidence['scientificSpecificationValidated'] is False
    assert original.read_bytes() == before
