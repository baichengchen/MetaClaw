from metaclaw_core.yaml_io import loads
from utils import parse_pdf


def test_pdf_cli_emits_single_yaml_success_or_error_without_extraction(monkeypatch, capsys):
    payload = {'filePath': 'fixture.pdf', 'title': 'λ', 'rawText': 'one\ntwo', 'sections': [], 'tables': [], 'figures': [], 'references': [], 'abstract': ''}
    monkeypatch.setattr(parse_pdf, 'parse_pdf', lambda *_args, **_kwargs: payload)
    assert parse_pdf.main(['fixture.pdf']) == 0
    out = capsys.readouterr()
    assert out.err == ''
    assert loads(out.out) == payload
    assert out.out.startswith('abstract:')
    assert parse_pdf.main([]) == 2
    out = capsys.readouterr()
    assert out.out == ''
    assert loads(out.err)['code'] == 'invalid_arguments'
