"""Installed-only static serving and bounded package-path regressions."""
import json
from pathlib import Path

from flask import Flask
import pytest

from simulation import private_workbench as target
from simulation.web_security import install_local_web_security


def test_exact_private_routes_have_contract_and_explicit_owners():
    from simulation.route_catalog import load_route_contract
    from metaclaw_core.yaml_io import loads
    root=Path(__file__).parents[1]
    expected={'/antenna','/antenna/','/antenna.txt','/_next/<path:asset>',
              '/dashboard/static/<path:asset>','/models/<path:asset>',
              '/frontend-release.yaml','/favicon.svg'}
    contract=load_route_contract(root/'route_contract.yaml')['routes']
    ownership=loads((root/'route_ownership.yaml').read_text(encoding='utf-8'))['routes']
    selected=[row for row in contract if row['rule'] in expected]
    assert {row['rule'] for row in selected}==expected
    for row in selected:
        assert row['method']=='GET' and row['module']=='app'
        owners=[owner for owner in ownership if owner['rule']==row['rule'] and owner['method']=='GET']
        assert len(owners)==1 and owners[0]['handler']==row['handler']
        assert owners[0]['owner']=='runtime_composition'


@pytest.fixture
def installed(tmp_path, monkeypatch):
    install=tmp_path/'installed'
    module=install/'python/simulation/private_workbench.py'
    module.parent.mkdir(parents=True)
    module.write_text('# fixture\n',encoding='utf-8')
    for name in ('metaclaw.exe','version.yaml'):
        (install/name).write_text('fixture',encoding='utf-8')
    root=install/'application/private-workbench'
    root.mkdir(parents=True)
    (root/'antenna.html').write_bytes(b'<html><head></head><body>existing workbench</body></html>')
    manifest={'schema':target.SCHEMA,'package_id':'private-test-01',
              'files':[{'path':'antenna.html','bytes':(root/'antenna.html').stat().st_size}]}
    (root/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
    monkeypatch.setattr(target,'__file__',str(module))
    monkeypatch.setenv('METACLAW_INSTALL_DIR',str(install))
    monkeypatch.setenv('METACLAW_PRIVATE_WORKBENCH','1')
    return root,manifest


def test_disabled_is_404_and_enabled_serves_exact_install(installed,monkeypatch):
    root,_=installed
    app=Flask(__name__)
    install_local_web_security(app)
    app.add_url_rule('/antenna','antenna',lambda:target.serve_private_asset('antenna.html'))
    client=app.test_client()
    response=client.get('/antenna')
    assert response.status_code==200 and b'existing workbench' in response.data
    assert b'metaclaw.configurator.active-base' in response.data
    monkeypatch.delenv('METACLAW_PRIVATE_WORKBENCH')
    assert client.get('/antenna').status_code==404


def test_static_html_uses_fresh_existing_csp_nonce_without_rewriting_asset(installed):
    import re
    root,manifest=installed
    source='<html><head><link rel="stylesheet" href="/_next/a.css"><script>const text="<script hidden>";</script><style>p{color:red}</style></head></html>'
    (root/'antenna.html').write_text(source,encoding='utf-8')
    manifest['files'][0]['bytes']=len(source.encode('utf-8'))
    (root/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
    app=Flask(__name__);install_local_web_security(app)
    app.add_url_rule('/antenna','antenna',lambda:target.serve_private_asset('antenna.html'))
    client=app.test_client();first=client.get('/antenna');second=client.get('/antenna')
    assert first.status_code==200
    nonce=re.search(r"'nonce-([^']+)'",first.headers['Content-Security-Policy']).group(1)
    html=first.data.decode('utf-8')
    assert html.count('nonce="'+nonce+'"')==6
    assert 'const text="<script hidden>";' in html
    assert first.data!=second.data
    assert (root/'antenna.html').read_text(encoding='utf-8')==source
    assert 'strict-dynamic' in first.headers['Content-Security-Policy']
    assert first.headers['Cache-Control']=='no-store'
    assert '/static/private-workbench.js' in html
    assert '/static/control-auth.js' not in html


def test_checkout_cannot_impersonate_installed_module(installed,monkeypatch,tmp_path):
    other=tmp_path/'source.py';other.write_text('# source',encoding='utf-8')
    monkeypatch.setattr(target,'__file__',str(other))
    assert target.resolve_asset('antenna.html') is None


def test_installed_dashboard_links_use_only_validated_private_bundle(installed,monkeypatch):
    html=(Path(__file__).parents[1]/'templates/configurator.html').read_text(encoding='utf-8')
    assert html.count('"https://metahz.ai/em"')==2
    local=target.configurator_links(html)
    assert '"https://metahz.ai/em"' not in local
    assert local.count('"/antenna"')==html.count('"/antenna"')+2
    monkeypatch.delenv('METACLAW_PRIVATE_WORKBENCH')
    assert target.configurator_links(html)==html
    monkeypatch.setenv('METACLAW_PRIVATE_WORKBENCH','1')
    (installed[0]/'antenna.html').write_bytes(b'incomplete')
    assert target.configurator_links(html)==html


@pytest.mark.parametrize('name',['../version.yaml','_next/../../version.yaml','_next/.env','_next/a:stream.js',
                                '_next/a\\b.js','/antenna.html','models/other.glb','manifest.json'])
def test_refuses_unowned_paths(installed,name):
    assert target.resolve_asset(name) is None


def test_incomplete_member_refused(installed):
    root,_=installed
    (root/'antenna.html').write_bytes(b'partial')
    with pytest.raises(ValueError,match='incomplete'):target.resolve_asset('antenna.html')


def test_duplicate_manifest_refused(installed):
    root,manifest=installed
    manifest['files'].append(dict(manifest['files'][0]))
    (root/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
    with pytest.raises(ValueError,match='member'):target.resolve_asset('antenna.html')


def test_manifest_cannot_expand_roster_to_configuration(installed):
    root,manifest=installed
    manifest['files'].append({'path':'../../.env','bytes':1})
    (root/'manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
    with pytest.raises(ValueError,match='member'):target.resolve_asset('antenna.html')
