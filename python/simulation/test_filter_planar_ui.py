"""Execute the actual filter page controller with controlled HTTP transport.

The positive response is produced by the real dimensional backend. DOM checks
cover browser-facing parameter/export semantics, not browser layout or EM.
"""
from __future__ import annotations

from html.parser import HTMLParser
import json
from pathlib import Path
import re
import shutil
import subprocess

import pytest

from filterlib.planar_web import DEFAULT_PLA_WEB_SPEC, design_planar_web


HERE = Path(__file__).resolve().parent


class TemplateTree(HTMLParser):
    VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}

    def __init__(self, html):
        super().__init__(convert_charrefs=True)
        self.root = {"tag": "document", "attrs": {}, "children": []}
        self.stack = [self.root]
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        node = {"tag": tag, "attrs": {key: value or "" for key, value in attrs}, "children": []}
        self.stack[-1]["children"].append(node)
        if tag not in self.VOID:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag not in self.VOID:
            self.handle_endtag(tag)

    def handle_endtag(self, tag):
        for index in range(len(self.stack) - 1, 0, -1):
            if self.stack[index]["tag"] == tag:
                del self.stack[index:]
                break

    def handle_data(self, data):
        self.stack[-1]["children"].append(data)


@pytest.fixture(scope="module")
def planar_payload():
    return design_planar_web(DEFAULT_PLA_WEB_SPEC)


def run_ui(tmp_path, payload, body, *, query="", auth_ready=True):
    source = (HERE / "templates/filter.html").read_text(encoding="utf-8")
    scripts = re.findall(r"<script\b[^>]*>([\s\S]*?)</script>", source)
    controller = next(script for script in scripts if "const PLANAR_TOPOLOGY" in script)
    controller = controller.replace("{{ 'true' if filter_compatibility_hfss_enabled else 'false' }}", "false")
    assert "{{" not in controller, "The controller fixture must bind every template input explicitly"
    # Reuse the existing DOM/event fixture, extending only standard primitives
    # needed by the actual SVG/download controller. No controller is replaced.
    bootstrap = r"""
document.createElementNS = (_, tag) => document.createElement(tag);
document.createTextNode = text => {const n=document.createElement('text-node');n.textContent=text;return n;};
document.body = document.querySelector('body');
const originalCreate = document.createElement;
document.createElement = tag => {const n=originalCreate(tag);n.remove=()=>n.parentElement?.removeChild(n);return n;};
document.readyState = 'loading';
""" + "window.location={search:" + json.dumps(query) + "};\n" + \
        "window.MetaClawControlAuth={ready:" + json.dumps(auth_ready) + "};\n"
    script_path = tmp_path / "actual-filter-controller.js"
    script_path.write_text(bootstrap + controller, encoding="utf-8")
    driver = r"""
const assert=require('node:assert/strict'),fs=require('node:fs');
const {boot,settle,response,deferred}=require(process.argv[1]+'/tests/fixtures/terminology-dom.cjs');
const Yaml=globalThis.MetaClawYaml;
const {tree,payload}=JSON.parse(fs.readFileSync(0,'utf8'));
const create=transport=>boot(tree,process.argv[2],transport||((request)=>Promise.resolve(response(
 request.url==='/api/filter/design'?payload:{success:true,filename:'filter.s2p',content:'# Hz S RI R 50\n'}))));
const errors=[];process.on('unhandledRejection',error=>errors.push(String(error)));
const action=(ui,name)=>ui.document.querySelector('[data-ui-action="'+name+'"]').click();
(async()=>{
""" + body + r"""
await settle();assert.deepEqual(errors,[]);
})().catch(error=>{console.error(error);process.exitCode=1;});
"""
    result = subprocess.run([shutil.which("node"), "-e", driver, str(HERE), str(script_path)],
        input=json.dumps({"tree": TemplateTree(source).root, "payload": payload}),
        capture_output=True, text=True, encoding="utf-8", timeout=20)
    assert result.returncode == 0, result.stdout + result.stderr


def test_named_pla_example_posts_exact_materials_and_renders_actual_dimensions(tmp_path, planar_payload):
    run_ui(tmp_path, planar_payload, r"""
const ui=create();assert.equal(ui.requests.length,0);
action(ui,'pla-preset');await settle();
assert.equal(ui.requests.length,1);
assert.equal(ui.requests[0].url,'/api/filter/design');
assert.deepEqual(ui.requests[0].body,{spec:{topology:'parallel_coupled',technology:'microstrip_parallel_coupled',
 f1_hz:2.4e9,f2_hz:2.5e9,order:3,ripple_db:.1,z0:50,
 substrate:{name:'PLA (nominal)',er:2.7,h_mm:1,tand:.009,metal_thickness_um:60}}});
assert.equal(ui.field('f1Field').hidden,false);assert.equal(ui.field('f0Field').hidden,true);
assert.equal(ui.field('orderN').value,'3');assert.equal(ui.field('orderN').disabled,true);
assert.equal(ui.field('technologySel').value,'microstrip_parallel_coupled');
assert.equal(ui.field('planarResults').hidden,false);
const rows=ui.field('planarResults').querySelectorAll('tbody tr');assert.equal(rows.length,4);
rows.forEach((row,i)=>assert.deepEqual(row.children.map(n=>n.textContent),[String(i+1),
 payload.planar.sections[i].width_mm.toFixed(4),payload.planar.sections[i].gap_mm.toFixed(4),
 payload.planar.sections[i].length_mm.toFixed(4)]));
assert.equal(ui.field('layoutHost').querySelectorAll('polygon').length,8);
assert.match(ui.field('planarResults').textContent,/Nominal component-model prediction/);
assert.match(ui.field('planarResults').textContent,/demonstration criteria/);
assert.match(ui.field('chartLegend').textContent,/same layout, losses disabled/);
assert.match(ui.field('chartLegend').textContent,/from dimensions \+ losses/);
assert.doesNotMatch(ui.field('chartLegend').textContent,/Qu~|S21 ideal/);
assert.match(ui.field('chartHost').textContent,/-10 dB example check/);
assert.equal(ui.field('matrixCard').hidden,true);assert.equal(ui.field('nativeHfssControls').hidden,true);
assert.equal(ui.field('validateBtn').disabled,true);
action(ui,'validate-hfss');assert.equal(ui.requests.length,1);
action(ui,'export-s2p');await settle();
assert.equal(ui.requests[1].url,'/api/filter/export');
assert.deepEqual(ui.requests[1].body.response,payload.response);
assert.equal(ui.requests[1].body.response.z0_ohm,50);
""")


def test_material_and_band_edits_clear_stale_exports_and_send_changed_fields(tmp_path, planar_payload):
    run_ui(tmp_path, planar_payload, r"""
const ui=create();action(ui,'pla-preset');await settle();
ui.input('f1Ghz','2.52');ui.input('f2Ghz','2.625');
ui.input('substrateEr','2.8');ui.input('substrateHeight','1.1');
ui.input('copperThickness','50');ui.input('substrateTand','0.008');ui.input('portZ0','75');
assert.equal(ui.field('exportDxfBtn').disabled,true);assert.equal(ui.field('exportS2pBtn').disabled,true);
assert.equal(ui.field('chartHost').children.length,0);assert.equal(ui.field('planarResults').hidden,true);
action(ui,'design');const spec=ui.requests[1].body.spec;
assert.equal(spec.f1_hz,2.52e9);assert.equal(spec.f2_hz,2.625e9);
assert.deepEqual(spec.substrate,{name:'PLA (nominal)',er:2.8,h_mm:1.1,tand:.008,metal_thickness_um:50});
assert.equal(spec.z0,75);assert.equal('return_loss_db' in spec,false);assert.equal('tx_zeros' in spec,false);
""")


def test_blank_material_value_is_not_silently_zero_and_late_response_is_discarded(tmp_path, planar_payload):
    run_ui(tmp_path, planar_payload, r"""
const pending=deferred();const ui=create(()=>pending.promise);
action(ui,'pla-preset');assert.equal(ui.requests.length,1);
ui.input('substrateTand','');action(ui,'design');await settle();
assert.equal(ui.requests.length,1);assert.match(ui.field('designStatus').textContent,/Loss tangent/);
pending.resolve(response(payload));await settle();
assert.equal(ui.field('exportS2pBtn').disabled,true);assert.equal(ui.field('planarResults').hidden,true);
assert.equal(ui.field('chartHost').children.length,0);assert.equal(ui.field('substrateTand').value,'');
assert.equal(ui.field('designBtn').disabled,false);
""")


def test_switching_to_legacy_restores_existing_controls_and_request(tmp_path, planar_payload):
    run_ui(tmp_path, planar_payload, r"""
const ui=create();action(ui,'pla-preset');await settle();
ui.input('topologySel','folded','change');
assert.equal(ui.field('f1Field').hidden,true);assert.equal(ui.field('f0Field').hidden,false);
assert.equal(ui.field('orderN').disabled,false);assert.equal(ui.field('orderN').value,'4');
assert.equal(ui.field('technologySel').disabled,false);assert.equal(ui.field('technologySel').value,'microstrip_open_loop');
assert.equal(ui.field('specText').disabled,false);action(ui,'design');
const spec=ui.requests[1].body.spec;
assert.equal(spec.topology,'folded');assert.equal(spec.technology,'microstrip_open_loop');
assert.equal(spec.order,4);assert.equal(spec.f0_hz,2.44e9);assert.equal('substrate' in spec,false);
""")


def test_unauthenticated_runtime_uses_existing_connection_flow_without_stale_output(tmp_path, planar_payload):
    run_ui(tmp_path, planar_payload, r"""
const ui=create(()=>Promise.resolve(response({success:false,error:'Authentication is required'},401)));
action(ui,'pla-preset');await settle();
assert.match(ui.field('designStatus').textContent,/Connect this runtime from Dashboard/);
assert.equal(ui.requests.length,1);assert.equal(ui.field('designBtn').disabled,false);
assert.equal(ui.field('exportS2pBtn').disabled,true);assert.equal(ui.field('matrixCard').hidden,true);
assert.equal(ui.field('nativeHfssControls').hidden,true);
""")


@pytest.mark.parametrize("auth_ready", [True, False])
def test_deep_link_waits_for_dom_and_existing_auth_setup(tmp_path, planar_payload, auth_ready):
    run_ui(tmp_path, planar_payload, r"""
const ui=create();assert.equal(ui.requests.length,0);
ui.document.dispatchEvent({type:'DOMContentLoaded'});await settle();
assert.equal(ui.requests.length,""" + ("1" if auth_ready else "0") + r""");
assert.equal(ui.field('topologySel').value,'parallel_coupled');
""", query="?example=pla24", auth_ready=auth_ready)
