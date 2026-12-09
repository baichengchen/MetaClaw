"""Render test for the /3d "Unit-cell campaign" panel: executes the shipped JavaScript without a browser.

The controller runs inside node against the actual template tree (the same
fake-DOM fixture the filter UI test uses) with a fake transport that returns a
YAML view. Native styling must appear only on native series; estimate series
must be dashed grey; identities must never be rendered.
"""
from __future__ import annotations

from html.parser import HTMLParser
import json
from pathlib import Path
import shutil
import subprocess

import pytest

from metaclaw_core import yaml_io

HERE = Path(__file__).resolve().parent
TEMPLATE = HERE / "templates" / "3d.html"
SCRIPT = HERE / "static" / "unit-cell-campaign.js"
YAML_CODEC = HERE / "static" / "yaml-data.js"

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is required to execute the shipped controller")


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


def sample_view(*, tier="native_not_admitted", native=True, style="native"):
    frequencies = [69.3, 77.0, 84.7]
    def series(mode, phases):
        return {"name": f"{mode} reflection", "mode": mode, "tier": tier, "native": native, "style": style,
                "points": [{"frequency_ghz": f, "magnitude": 0.96, "db": -0.35, "phase_deg": p, "re": 0.1, "im": 0.9}
                           for f, p in zip(frequencies, phases)]}
    return {
        "schema": "metamaxwell.unit-cell-retained-run-view/1", "run_id": "design-test", "kind": "hollow_cube_unit_cell", "kind_version": 1,
        "display_tier": tier, "convergence_scope": "77 GHz only",
        "chips": [{"letter": l, "rung": r, "established": e, "variant": "touchstone_only" if l == "a" else None, "basis": "test"}
                  for l, r, e in (("a", "native_observed", True), ("b", "convergence_verified", True),
                                  ("c", "floquet_interpretation_verified", False), ("d", "solver_self_consistency", True),
                                  ("e", "physics_plausibility", True), ("f", "mesh_sensitivity", False), ("g", "admitted", False))],
        "reference_plane": {"port_offset_mm": 0.9734, "deembed_mm": 0.9734, "reference": "scatterer_top"},
        "reference_impedance_ohm": 376.617421, "port_names": ["P1:1", "P1:2"], "mode_order": ["TE", "TM"], "mode_to_axis_map": None,
        "frequencies_ghz": frequencies, "row_tags": ["mesh_from_adapt_frequency", "at_adapt_frequency", "mesh_from_adapt_frequency"],
        "series": [series("TE", [127.9, 74.8, 2.7]), series("TM", [127.9, 74.8, 2.7]),
                   {"name": "cross-polarization", "mode": "cross", "tier": tier, "native": native, "style": style,
                    "points": [{"frequency_ghz": f, "magnitude": 1e-5, "db": -100, "phase_deg": 0, "re": 0, "im": 0} for f in frequencies]}],
        "diagnosis": {"admissible": False, "summary": "not admissible", "reasons": ["rung (c) not established"]},
        "verdicts": {"R2": {"verdict": "not_evaluable", "explanation": "no floor"}},
        "scientific_validation": "not established",
        "statuses": {"uc_002_plan_approval": "not recorded", "m2_interpretation_proof": "blocked (native)"},
        "r2_floor_status": "no floor declared; R2 reported as not_evaluable",
    }


def run_panel(tmp_path, view, body, *, listing=None, listing_failure=None):
    source = TEMPLATE.read_text(encoding="utf-8")
    # The vm context has no WHATWG encoding classes; the shipped codec only needs UTF-8 byte counts and a decoder.
    bootstrap = (
        "document.createElementNS = (_, tag) => document.createElement(tag);\n"
        "document.body = document.querySelector('body');\n"
        "if (typeof TextEncoder === 'undefined') {\n"
        "  globalThis.TextEncoder = class { encode(text) { const bytes = []; for (const ch of String(text)) { const cp = ch.codePointAt(0);\n"
        "    if (cp < 0x80) bytes.push(cp); else if (cp < 0x800) bytes.push(0xc0 | cp >> 6, 0x80 | cp & 63);\n"
        "    else if (cp < 0x10000) bytes.push(0xe0 | cp >> 12, 0x80 | cp >> 6 & 63, 0x80 | cp & 63);\n"
        "    else bytes.push(0xf0 | cp >> 18, 0x80 | cp >> 12 & 63, 0x80 | cp >> 6 & 63, 0x80 | cp & 63); }\n"
        "    return Uint8Array.from(bytes); } };\n"
        "  globalThis.TextDecoder = class { decode(input) { return typeof input === 'string' ? input : String.fromCodePoint(...input); } };\n"
        "}\n"
    )
    script_path = tmp_path / "unit-cell-campaign-under-test.js"
    # The driver body runs outside the vm context, so the exported helper is mirrored onto the shared document object.
    epilogue = "\ndocument.MetaClawUnitCellCampaign = window.MetaClawUnitCellCampaign;\n"
    script_path.write_text(bootstrap + YAML_CODEC.read_text(encoding="utf-8") + "\n" + SCRIPT.read_text(encoding="utf-8") + epilogue,
                           encoding="utf-8")
    listing = listing or {"schema": "metaclaw.unit-cell-retained-runs/1", "read_only": True, "solver_launched": False,
                          "runs": [{"directory": "x", "readable": True, "run_id": view["run_id"], "kind": view["kind"], "frequency_points": 3,
                                    "band_ghz": [69.3, 84.7]}]}
    driver = r"""
const assert=require('node:assert/strict'),fs=require('node:fs');
const {boot,settle}=require(process.argv[1]+'/tests/fixtures/terminology-dom.cjs');
const {tree,view,listing,listingYaml,viewYaml,listingFailure}=JSON.parse(fs.readFileSync(0,'utf8'));
const errors=[];process.on('unhandledRejection',error=>errors.push(String(error)));
const textResponse=(text,status=200)=>({ok:status>=200&&status<300,status,text:async()=>text});
const failure=()=>Promise.reject(Object.assign(new Error('listing probe failed in test'),listingFailure==='unpaired'?{code:'runtime_unpaired'}:{}));
const ui=boot(tree,process.argv[2],request=>request.url.startsWith('/api/unit-cell/retained-runs/')?Promise.resolve(textResponse(viewYaml)):listingFailure?failure():Promise.resolve(textResponse(listingYaml)));
(async()=>{
await settle();
""" + body + r"""
await settle();assert.deepEqual(errors,[]);
})().catch(error=>{console.error(error);process.exitCode=1;});
"""
    payload = {"tree": TemplateTree(source).root, "view": view, "listing": listing, "listingFailure": listing_failure,
               "listingYaml": yaml_io.dumps(listing), "viewYaml": yaml_io.dumps(view)}
    result = subprocess.run([shutil.which("node"), "-e", driver, str(HERE), str(script_path)], input=json.dumps(payload),
                            capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_template_carries_the_panel_and_script_tag():
    source = TEMPLATE.read_text(encoding="utf-8")
    assert 'id="unitCellCampaignPanel"' in source and '/static/unit-cell-campaign.js' in source
    assert source.index('id="unitCellPanel"') < source.index('id="unitCellCampaignPanel"')
    # The standing roadmap caveat is gone; validation now sits in the loaded run's "About this run" disclosure.
    assert "Scientific validation: not established" not in source and "UC-002" not in source
    assert "ws-caveat" not in source.split("</style>")[1]


def test_native_series_render_with_native_styling_and_chips(tmp_path):
    run_panel(tmp_path, sample_view(), r"""
assert.equal(ui.requests[0].url,'/api/unit-cell/retained-runs');
assert.equal(ui.field('ucCampaignRun').querySelectorAll('option').length,1);
assert.equal(ui.field('ucCampaignLoad').disabled,false);
assert.equal(ui.field('ucCampaignStatus').textContent,'','A loaded run list needs no status');
ui.field('ucCampaignLoad').click();await settle();
assert.equal(ui.requests[1].url,'/api/unit-cell/retained-runs/design-test');
const host=ui.field('ucCampaignResult');
assert.equal(host.querySelector('.uc-chips').getAttribute('data-role'),'ladder');
const chips=host.querySelectorAll('.uc-chips .uc-chip');
assert.equal(chips.length,7);
assert.deepEqual(chips.map(c=>c.getAttribute('data-established')),['true','true','false','true','true','false','false']);
assert.match(chips[0].textContent,/\(a\) native_observed \[touchstone_only\]: yes/);
const lines=host.querySelectorAll('polyline');
assert.equal(lines.length,2);
for(const line of lines){assert.equal(line.getAttribute('data-native'),'true');assert.equal(line.getAttribute('data-tier'),'native_not_admitted');assert.equal(line.getAttribute('stroke'),'#3a86ff');assert.equal(line.getAttribute('stroke-dasharray'),null);}
assert.equal(host.querySelectorAll('circle').length,6);
const rows=host.querySelectorAll('table tr');
assert.equal(rows.length,4);
assert.equal(rows[2].children[0].textContent,'77.000');assert.equal(rows[2].children[1].textContent,'at_adapt_frequency');
assert.equal(rows[2].children[4].textContent,'74.800');
assert.equal(host.querySelector('.uc-summary').textContent,'Run design-test · tier native_not_admitted');
const about=host.querySelector('details.uc-about');
assert.equal(about.querySelector('summary').textContent,'About this run');
assert.equal(about.getAttribute('open'),null,'Run details start closed');
assert.match(about.querySelector('.uc-run-facts').textContent,/display tier native_not_admitted/);
assert.match(about.querySelector('.uc-run-facts').textContent,/376\.617421/);
assert.match(about.querySelector('.uc-run-facts').textContent,/mode-to-axis map not established/);
assert.match(host.querySelector('.uc-diagnosis').textContent,/not admissible/);
assert.equal(host.querySelector('.uc-diagnosis').getAttribute('data-role'),'diagnosis');
assert.equal(about.querySelector('.uc-statuses').getAttribute('data-role'),'statuses');
assert.match(about.querySelector('.uc-footer').textContent,/Scientific validation: not established/);
assert.doesNotMatch(about.querySelector('.uc-footer').textContent,/interpolated/);
assert.doesNotMatch(host.textContent,/sha256/);
assert.equal(ui.field('ucCampaignStatus').textContent,'3 frequencies · 3 series');
assert.doesNotMatch(ui.field('ucCampaignStatus').textContent,/No solver was launched/);
""")


def test_non_native_series_never_get_native_styling(tmp_path):
    run_panel(tmp_path, sample_view(tier="advisory_interpolation", native=False, style="estimate"), r"""
ui.field('ucCampaignLoad').click();await settle();
const host=ui.field('ucCampaignResult');
for(const line of host.querySelectorAll('polyline')){assert.equal(line.getAttribute('data-native'),'false');assert.equal(line.getAttribute('stroke'),'#888');assert.equal(line.getAttribute('stroke-dasharray'),'4 4');}
for(const dot of host.querySelectorAll('circle')){assert.equal(dot.getAttribute('fill'),'none');}
assert.match(host.textContent,/advisory interpolation/);
""")
    # A series that claims a native tier without the native flag is still demoted.
    run_panel(tmp_path, sample_view(tier="native_admitted_label", native=False, style="native"), r"""
ui.field('ucCampaignLoad').click();await settle();
for(const line of ui.field('ucCampaignResult').querySelectorAll('polyline')){assert.equal(line.getAttribute('data-native'),'false');assert.equal(line.getAttribute('stroke'),'#888');}
""")


def test_styling_helper_is_exported_and_conservative(tmp_path):
    run_panel(tmp_path, sample_view(), r"""
const s=ui.document.MetaClawUnitCellCampaign.styleFor;
assert.equal(s({tier:'native_not_admitted',native:true,style:'native'}).native,true);
assert.equal(s({tier:'native_not_admitted',native:true,style:'estimate'}).native,false);
assert.equal(s({tier:'hfss_screen',native:true,style:'native'}).dash,'6 3');
assert.equal(s({tier:'surrogate_prediction',native:false,style:'estimate'}).native,false);
assert.equal(s(undefined).tier,'estimate');
""")


def test_empty_listing_disables_the_button(tmp_path):
    run_panel(tmp_path, sample_view(), r"""
assert.equal(ui.field('ucCampaignLoad').disabled,true);
assert.equal(ui.field('ucCampaignStatus').textContent,'No retained runs');
""", listing={"schema": "metaclaw.unit-cell-retained-runs/1", "read_only": True, "solver_launched": False, "runs": []})


@pytest.mark.parametrize("failure,expected", [("unpaired", "No retained runs · needs runtime"), ("other", "Retained runs unavailable")])
def test_failed_listing_probe_on_load_is_a_silent_empty_state(tmp_path, failure, expected):
    run_panel(tmp_path, sample_view(), f"""
assert.equal(ui.field('ucCampaignLoad').disabled,true);
assert.equal(ui.field('ucCampaignStatus').textContent,'{expected}');
assert.doesNotMatch(ui.field('ucCampaignStatus').textContent,/probe failed/);
""", listing_failure=failure)


NATIVE_RESULT_DRIVER = r"""
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const root=process.argv[1];
class Node {
 constructor(tag=''){this.tagName=tag;this.children=[];this.parentNode=null;this.ownText='';this.events={};this.style={};this.attributes={};this.value='';this.disabled=false;}
 get textContent(){return this.ownText+this.children.map(child=>child.textContent).join('');}
 set textContent(value){this.ownText=String(value);this.children=[];}
 append(...nodes){for(const node of nodes){node.parentNode=this;this.children.push(node);}}
 replaceChildren(...nodes){this.children=[];this.ownText='';this.append(...nodes);}
 addEventListener(name,fn){this.events[name]=fn;} setAttribute(name,value){this.attributes[name]=String(value);} removeAttribute(name){delete this.attributes[name];}
 all(tag){return this.children.flatMap(child=>[...(child.tagName===tag?[child]:[]),...child.all(tag)]);}
}
async function scenario({compatible=true,reason='',converged=true}={}){
 const fields={};
 for(const [id,value] of Object.entries({ucFrequency:'77',ucEdge:'.5',ucVoid:'.25',ucPitch:'.6',ucMaterial:'PLA',ucEr:'2.55',ucLoss:'.01',ucSweepPoints:'3'})){fields[id]=new Node('input');fields[id].value=value;}
 for(const id of ['unitCellPanel','unitCellStatus','runUnitCell','buildUnitCell','unitCellResult','runUnitCellReason'])fields[id]=new Node('div');
 fields.unitCellPanel.querySelectorAll=()=>Object.keys(fields).filter(x=>x.startsWith('uc')).map(x=>fields[x]);
 const evidence={success:true,convergenceVerified:converged,samples:[{frequencyHz:7.6e10,s11Db:-3},{frequencyHz:7.7e10,s11Db:-9},{frequencyHz:7.8e10,s11Db:-4}],provenance:{artifact:{sha256:'0'.repeat(64)}}};
 const context={document:{getElementById:id=>fields[id],createElement:tag=>new Node(tag),createElementNS:(_ns,tag)=>new Node(tag)},window:{addEventListener(){},renderGeometryIR(){}},console,TextEncoder,TextDecoder,
  setTimeout:handler=>{handler();return 0;},
  fetch:async(url,options)=>{
   let data;
   if(url==='/api/designs/unit-cell')data={success:true,request:{sweep_points:3},geometry_ir:[],dimensions:{edge_mm:1,void_mm:.5,wall_mm:.25,pitch_mm:1.2},compatibility:{compatible,reason},assumptions:[],native_request:{test_request:true}};
   else if(url==='/api/simulations/run')data={success:true,job_id:'job1'};
   else if(url==='/api/job/job1')data={success:true,status:'completed',result:{message:'done'}};
   else if(url==='/api/designs/native-s11/job1')data=evidence;
   else throw Error('Unexpected request '+url);
   return {ok:true,text:async()=>wire(data)};
  }};
 vm.runInNewContext(fs.readFileSync(root+'/static/yaml-data.js','utf8'),context);
 const wire=value=>context.MetaClawYaml.serialize(context.MetaClawYaml.parse(JSON.stringify(value)));
 vm.runInNewContext(fs.readFileSync(root+'/static/native-design-workflow.js','utf8'),context);
 await fields.buildUnitCell.events.click();
 return fields;
}
(async()=>{
 // A compatible build without the public transport: Run is enabled and the status tags the geometry as HFSS-compatible.
 let fields=await scenario();
 assert.equal(fields.unitCellStatus.textContent,'Outer 1.000 · void 0.500 · wall 0.250 · period 1.200 mm · 3 frequencies · HFSS-compatible');
 assert.equal(fields.runUnitCell.disabled,false);assert.equal(fields.runUnitCellReason.textContent,'');
 await fields.runUnitCell.events.click();
 assert.equal(fields.unitCellStatus.textContent,'Native HFSS S11 · converged: yes');
 const host=fields.unitCellResult,boxes=host.all('details');
 assert.equal(boxes.length,1,'One closed evidence disclosure per result');
 const box=boxes[0];assert.notEqual(box.open,true);
 assert.equal(box.children[0].tagName,'summary');assert.equal(box.children[0].textContent,'Native job evidence');
 assert.match(box.textContent,/Adaptive convergence verified: true/);assert.match(box.textContent,/Scientific specification validation: false/);
 const captions=host.children.filter(child=>child.tagName==='p');
 assert.deepEqual(captions.map(child=>child.textContent),['3 HFSS samples'],'The caption under the plot is the sample count only');
 assert.equal(host.all('svg').length,1);
 // A non-converged sweep says so in the status line.
 fields=await scenario({converged:false});await fields.runUnitCell.events.click();
 assert.equal(fields.unitCellStatus.textContent,'Native HFSS S11 · converged: no');
 assert.match(fields.unitCellResult.all('details')[0].textContent,/Adaptive convergence verified: false/);
 // An incompatible build carries its reason once, beside the disabled Run.
 fields=await scenario({compatible:false});
 assert.equal(fields.unitCellStatus.textContent,'Outer 1.000 · void 0.500 · wall 0.250 · period 1.200 mm · 3 frequencies');
 assert.equal(fields.runUnitCell.disabled,true);assert.equal(fields.runUnitCellReason.textContent,'Not HFSS-compatible');
})().catch(error=>{console.error(error);process.exitCode=1;});
"""


def test_native_result_status_caption_and_evidence_disclosure(tmp_path):
    result = subprocess.run([shutil.which("node"), "-e", NATIVE_RESULT_DRIVER, str(HERE)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
