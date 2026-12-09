"""Export the actual saved-model browser adapter; no runtime/model requests."""
from pathlib import Path
from tempfile import TemporaryDirectory

from simulation import export_configurator


def test_saved_model_adapter_is_in_the_normal_static_export(tmp_path, monkeypatch):
    monkeypatch.setattr(export_configurator, 'public_skill_catalog', lambda: [])
    with TemporaryDirectory(prefix='suite-models-', dir=tmp_path) as owned:
        output = Path(owned)
        assert output.resolve().is_relative_to(tmp_path.resolve())
        written = export_configurator.export(output)
        asset = Path('runtime-suite-models.js')
        assert asset in export_configurator.STATIC_ASSETS
        assert (output / 'static' / asset).read_bytes() == (export_configurator.STATIC / asset).read_bytes()
        assert output / 'static' / asset in written
        page = (output / 'index.html').read_text(encoding='utf-8')
        assert page.index('./static/runtime-suite-models.js') < page.index('./static/runtime-setup.js')
        assert 'epoch: S.connectionEpoch, suite: suiteRuntime(S.hello)' in page
        assert '{{ csp_nonce }}' not in page


def test_installed_handoff_and_original_defaults_route_are_preserved():
    source = (export_configurator.HERE / 'templates' / 'configurator.html').read_text(encoding='utf-8')
    owner = (export_configurator.STATIC / 'runtime-setup.js').read_text(encoding='utf-8')
    adapter = (export_configurator.STATIC / 'runtime-suite-models.js').read_text(encoding='utf-8')
    assert 'function installedPageAuth()' in source
    assert 'if (installed) await installed.ready(controller.signal)' in source
    assert "options.request('/api/runtime/setup'" in owner
    assert "'/api/runtime/setup'" not in adapter
    assert "'/api/runtime/providers'" not in adapter
    assert "'/api/suite/models/select'" in adapter
