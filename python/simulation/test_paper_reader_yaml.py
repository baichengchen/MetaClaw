import pytest
from metaclaw_core.yaml_io import read_yaml
from simulation import paper_reader as reader


def test_paper_reader_accepts_whole_yaml_and_rejects_ambiguous_embedded_data():
    value = reader._extract_yaml_from_response('title: μ cell\nfrequency_ghz: 77.0\nunit_cell_mm: [1.2, 1.2]\n')
    assert value['frequency_ghz'] == 77.0
    assert type(value['frequency_ghz']) is float
    for raw in ('title: first\ntitle: second', 'Here is a result\n{"title":"hidden action"}', '```yaml\ntitle: one\n```\nextra', '[]'):
        with pytest.raises(ValueError):
            reader._extract_yaml_from_response(raw)


def test_saved_legacy_paper_cache_is_imported_without_model_or_pdf_read(tmp_path, monkeypatch):
    papers = tmp_path/'papers';papers.mkdir();(papers/'sample.pdf').write_bytes(b'fixture marker only')
    cache = tmp_path/'cache';cache.mkdir()
    monkeypatch.setattr(reader, 'PAPERS_DIR', papers)
    monkeypatch.setattr(reader, 'CACHE_DIR', cache)
    monkeypatch.setattr(reader, 'READER_MODEL', 'test:1b')
    monkeypatch.setattr(reader, 'extract_design_from_pdf', lambda *_: pytest.fail('No model or extraction is allowed'))
    original = b'{"title":"legacy","frequency_ghz":77.0}'
    legacy = cache/'sample_test-1b.json';legacy.write_bytes(original)
    result = reader.extract_all_papers()
    canonical = legacy.with_suffix('.yaml')
    assert read_yaml(canonical) == result['sample']
    assert legacy.read_bytes() == original
    canonical.write_text('title: one\ntitle: two\n', encoding='utf-8')
    with pytest.raises(ValueError):
        reader.extract_all_papers()
    assert legacy.read_bytes() == original
