"""Run the shipped Filter Designer controller against controlled native responses.

These are UI/transport tests; fixtures do not establish native solver execution.
"""
from __future__ import annotations

import pytest

from simulation.test_filter_planar_ui import run_ui


NATIVE_RESULT = {
    "success": True,
    "engine": "nuhertz_filtersolutions",
    "spec": {
        "design_kind": "distributed", "filter_class": "band_pass",
        "filter_type": "chebyshev_i", "order": 5, "f0_hz": 2.44e9,
        "bw_hz": 200e6, "ripple_db": 0.1, "z0": 50,
        "topology": "parallel_coupled",
        "substrate": {"name": "User-defined substrate", "er": 3.48,
                      "h_mm": 0.508, "tand": 0.0037, "metal_thickness_um": 35},
    },
    "native": {"aedt_version": "2025.2", "design_kind": "distributed",
               "netlist": "* controlled test fixture\nR1 1 0 50\n",
               "response_source": "nuhertz_lumped_ideal_prototype",
               "response_design_kind": "lumped", "response_aedt_version": "2025.2",
               "response_spec": {"design_kind": "lumped", "filter_class": "band_pass",
                                 "filter_type": "chebyshev_i", "order": 5,
                                 "f0_hz": 2.44e9, "bw_hz": 200e6, "ripple_db": 0.1,
                                 "z0": 50, "topology": "ladder"}},
    "response_ideal": {"f_hz": [2.2e9, 2.44e9, 2.7e9],
                       "s11_db": [-1, -20, -1], "s21_db": [-15, -0.1, -15]},
    "geometry": None,
    "solver_execution_verified": True,
    "result_semantics_verified": False,
    "warnings": ["Ideal response only; physical performance remains unverified."],
}

NATIVE_BOOT = r"""
const available={engine:'nuhertz_filtersolutions',available:true,aedt_version:'2025.2',
 license_checked:false,solver_execution_verified:false};
const native=(ui)=>ui.input('filterEngine','nuhertz_filtersolutions','change');
const transport=(request)=>Promise.resolve(response(request.url.startsWith('/api/filter/nuhertz/status')?available:payload));
const legacyExports=['exportDxfBtn','exportJsonBtn','exportS2pBtn','validateBtn'];
const savedSettings=solver=>({success:true,schema:'metaclaw.runtime-setup/1',tools:[{id:'filter',solver}]});
"""


@pytest.mark.parametrize("installed", [True, False])
def test_saved_nuhertz_solver_initializes_page_and_keeps_native_preflight_gate(tmp_path, installed):
    run_ui(tmp_path, NATIVE_RESULT, NATIVE_BOOT + "const installed=" + str(installed).lower() + r""";
const ui=create(request=>Promise.resolve(response(request.url==='/api/runtime/setup'
 ?savedSettings('nuhertz_filtersolutions'):request.url.startsWith('/api/filter/nuhertz/status')
 ?{...available,available:installed,reason:'Install the Nuhertz component.'}:payload)));
assert.equal(ui.requests.length,0);ui.document.dispatchEvent({type:'DOMContentLoaded'});await settle();
assert.equal(ui.requests[0].url,'/api/runtime/setup');assert.equal(ui.requests[0].body,null);
assert.equal(ui.requests[1].url,'/api/filter/nuhertz/status?design_kind=distributed');
assert.equal(ui.field('filterEngine').value,'nuhertz_filtersolutions');
assert.match(ui.field('filterEngine').textContent,/PyAEDT · Ansys Nuhertz FilterSolutions/);
assert.equal(ui.field('nuhertzSpec').hidden,false);assert.equal(ui.field('analyticalSpec').hidden,true);
assert.equal(ui.field('designBtn').disabled,!installed);
assert.match(ui.field('filterDefaultsStatus').textContent,/Saved solver: PyAEDT/);
assert.equal(ui.requests.length,2);action(ui,'design');await settle();
assert.equal(ui.requests.length,installed?3:2);
if(installed)assert.deepEqual(ui.requests[2].body,{engine:'nuhertz_filtersolutions',spec:payload.spec});
""")


def test_saved_filterlib_selection_does_not_probe_or_run_native_solver(tmp_path):
    run_ui(tmp_path, NATIVE_RESULT, NATIVE_BOOT + r"""
const ui=create(()=>Promise.resolve(response(savedSettings('filterlib'))));
ui.document.dispatchEvent({type:'DOMContentLoaded'});await settle();
assert.equal(ui.field('filterEngine').value,'filterlib');assert.equal(ui.field('designBtn').disabled,false);
assert.equal(ui.field('analyticalSpec').hidden,false);assert.equal(ui.field('nuhertzSpec').hidden,true);
assert.equal(ui.requests.length,1);assert.equal(ui.requests[0].url,'/api/runtime/setup');
assert.match(ui.field('filterDefaultsStatus').textContent,/Saved solver: MetaClaw filterlib/);
""")


@pytest.mark.parametrize("manual", ["filterlib", "nuhertz_filtersolutions"])
def test_late_saved_solver_never_overwrites_manual_selection(tmp_path, manual):
    run_ui(tmp_path, NATIVE_RESULT, NATIVE_BOOT + "const manual=" + repr(manual) + r""";
const settings=deferred();
const ui=create(request=>request.url==='/api/runtime/setup'?settings.promise:Promise.resolve(response(available)));
ui.document.dispatchEvent({type:'DOMContentLoaded'});
assert.equal(ui.field('designBtn').disabled,true);
ui.input('filterEngine',manual,'change');await settle();
settings.resolve(response(savedSettings(manual==='filterlib'?'nuhertz_filtersolutions':'filterlib')));await settle();
assert.equal(ui.field('filterEngine').value,manual);
assert.equal(ui.field('designBtn').disabled,false);assert.equal(ui.field('filterDefaultsStatus').textContent,'');
assert.equal(ui.field('nuhertzSpec').hidden,manual==='filterlib');
assert.equal(ui.requests.length,manual==='filterlib'?1:2);
""")


def test_input_edit_during_default_loading_keeps_current_spec_and_engine(tmp_path):
    run_ui(tmp_path, NATIVE_RESULT, NATIVE_BOOT + r"""
const settings=deferred();const ui=create(()=>settings.promise);
ui.document.dispatchEvent({type:'DOMContentLoaded'});ui.input('f0Ghz','3.5');
assert.equal(ui.field('designBtn').disabled,false);
settings.resolve(response(savedSettings('nuhertz_filtersolutions')));await settle();
assert.equal(ui.field('filterEngine').value,'filterlib');assert.equal(ui.field('f0Ghz').value,'3.5');
assert.equal(ui.requests.length,1);assert.equal(ui.field('filterDefaultsStatus').textContent,'');
""")


def test_enter_design_during_default_loading_keeps_request_and_clears_loading_message(tmp_path):
    run_ui(tmp_path, NATIVE_RESULT, NATIVE_BOOT + r"""
const settings=deferred(),design=deferred();
const ui=create(request=>request.url==='/api/runtime/setup'?settings.promise:design.promise);
ui.document.dispatchEvent({type:'DOMContentLoaded'});
ui.emit(ui.field('specText'),'keydown',{key:'Enter',shiftKey:false});
assert.equal(ui.requests.length,2);assert.deepEqual(ui.requests[1].body,{text:ui.field('specText').value});
settings.resolve(response(savedSettings('nuhertz_filtersolutions')));await settle();
assert.equal(ui.field('filterEngine').value,'filterlib');assert.equal(ui.field('filterDefaultsStatus').textContent,'');
assert.equal(ui.field('designBtn').disabled,true);
design.resolve(response({success:false,error:'end at analytical request'}));await settle();
assert.equal(ui.field('designBtn').disabled,false);assert.equal(ui.requests.length,2);
""")


def test_edit_after_enter_keeps_pending_analytical_design_disabled_until_completion(tmp_path):
    run_ui(tmp_path, NATIVE_RESULT, NATIVE_BOOT + r"""
const settings=deferred(),design=deferred();
const ui=create(request=>request.url==='/api/runtime/setup'?settings.promise:design.promise);
ui.document.dispatchEvent({type:'DOMContentLoaded'});
ui.emit(ui.field('specText'),'keydown',{key:'Enter',shiftKey:false});
assert.equal(ui.field('designBtn').disabled,true);
ui.input('f0Ghz','3.5');ui.input('bwMhz','300');
assert.equal(ui.field('designBtn').disabled,true);
action(ui,'design');assert.equal(ui.requests.length,2);
settings.resolve(response(savedSettings('nuhertz_filtersolutions')));await settle();
assert.equal(ui.field('filterEngine').value,'filterlib');
assert.equal(ui.field('filterDefaultsStatus').textContent,'');
assert.equal(ui.field('designBtn').disabled,true);
ui.input('rlDb','25');assert.equal(ui.field('designBtn').disabled,true);
design.resolve(response({success:false,error:'end at analytical request'}));await settle();
assert.equal(ui.field('designBtn').disabled,false);assert.equal(ui.requests.length,2);
assert.equal(ui.field('f0Ghz').value,'3.5');assert.equal(ui.field('bwMhz').value,'300');
""")


@pytest.mark.parametrize("problem", ["old_runtime", "unknown_solver", "network", "timeout", "malformed"])
def test_saved_solver_failures_leave_explicit_engine_selection_available(tmp_path, problem):
    run_ui(tmp_path, NATIVE_RESULT, NATIVE_BOOT + "const problem=" + repr(problem) + r""";
const ui=create(request=>{
 if(problem==='network')return Promise.reject(new Error('offline'));
 if(problem==='timeout')return new Promise((_,reject)=>request.options.signal.addEventListener('abort',()=>reject(new Error('aborted'))));
 if(problem==='old_runtime')return Promise.resolve(response({error:'missing route'},404));
 if(problem==='unknown_solver')return Promise.resolve(response(savedSettings('unknown')));
 return Promise.resolve({ok:true,text:async()=>'{invalid YAML'});
});
ui.document.dispatchEvent({type:'DOMContentLoaded'});if(problem==='timeout')ui.tick(5000);await settle();
assert.equal(ui.field('filterEngine').value,'filterlib');assert.equal(ui.field('designBtn').disabled,false);
assert.equal(ui.field('filterEngine').disabled,false);assert.equal(ui.requests.length,1);
assert.match(ui.field('filterDefaultsStatus').textContent,/Saved solver settings are unavailable/);
assert.equal(ui.field('nuhertzResults').hidden,true);
""")


def test_saved_solver_waits_for_existing_auth_setup(tmp_path):
    run_ui(tmp_path, NATIVE_RESULT, NATIVE_BOOT + r"""
const ui=create(()=>{throw new Error('No request before auth setup');});
ui.document.dispatchEvent({type:'DOMContentLoaded'});await settle();
assert.equal(ui.requests.length,0);assert.equal(ui.field('designBtn').disabled,false);
assert.match(ui.field('filterDefaultsStatus').textContent,/Saved solver settings are unavailable/);
""", auth_ready=False)


def test_unavailable_installation_disables_native_design_and_refresh_recovers(tmp_path):
    run_ui(tmp_path, NATIVE_RESULT, NATIVE_BOOT + r"""
let installed=false;
const ui=create(request=>Promise.resolve(response(request.url.startsWith('/api/filter/nuhertz/status')
 ? {...available,available:installed,reason:'AEDT 2025 R2 is required.'}:payload)));
assert.equal(ui.requests.length,0);native(ui);await settle();
assert.equal(ui.requests[0].url,'/api/filter/nuhertz/status?design_kind=distributed');
assert.equal(ui.field('designBtn').disabled,true);
assert.match(ui.field('nuhertzStatus').textContent,/2025 R2/);
action(ui,'design');assert.equal(ui.requests.length,1);
installed=true;action(ui,'nuhertz-refresh');await settle();
assert.equal(ui.field('designBtn').disabled,false);
assert.match(ui.field('nuhertzStatus').textContent,/License availability is checked/);
action(ui,'design');await settle();
assert.equal(ui.requests[2].url,'/api/filter/design');
assert.equal(ui.field('nuhertzResults').hidden,false);
""")


def test_native_and_analytical_forms_preserve_their_independent_specifications(tmp_path):
    run_ui(tmp_path, NATIVE_RESULT, NATIVE_BOOT + r"""
const ui=create(request=>Promise.resolve(response(request.url.startsWith('/api/filter/nuhertz/status')
 ?available:request.body.engine?payload:{success:false,error:'end at analytical request'})));
ui.input('f0Ghz','3.5');ui.input('txZeros','-2.4, 1.55');
const description=ui.field('specText').value;
native(ui);await settle();
assert.equal(ui.field('analyticalSpec').hidden,true);
assert.equal(ui.field('nuhertzSpec').hidden,false);
action(ui,'design');await settle();
assert.deepEqual(ui.requests[1].body,{engine:'nuhertz_filtersolutions',spec:payload.spec});
assert.equal(ui.field('txZeros').value,'-2.4, 1.55');
ui.input('filterEngine','filterlib','change');
assert.equal(ui.field('specText').value,description);assert.equal(ui.field('f0Ghz').value,'3.5');
assert.equal(ui.field('nuhertzResults').hidden,true);assert.equal(ui.field('chartHost').children.length,0);
assert.equal(ui.field('analyticalSpec').hidden,false);assert.equal(ui.field('designBtn').disabled,false);
action(ui,'design');await settle();
assert.equal(ui.requests[2].body.engine,undefined);
assert.equal(ui.requests[2].body.spec.f0_hz,3.5e9);
assert.deepEqual(ui.requests[2].body.spec.tx_zeros,[-2.4,1.55]);
assert.equal(ui.requests[2].body.spec.topology,'folded');
""")


def test_native_result_uses_safe_text_and_only_native_downloads(tmp_path):
    run_ui(tmp_path, NATIVE_RESULT, NATIVE_BOOT + r"""
payload.native.netlist='<img src=x onerror=alert(1)>\n* native test netlist';
payload.native.aedt_version='<svg onload=alert(1)>';
payload.native.response_aedt_version=payload.native.aedt_version;
payload.warnings=['<script>alert(1)</script>'];
const ui=create(transport);const downloads=[];
const append=ui.document.body.appendChild.bind(ui.document.body);
ui.document.body.appendChild=n=>{if(n.tagName==='A')downloads.push({name:n.download,url:n.href});return append(n);};
native(ui);await settle();action(ui,'design');await settle();
assert.equal(ui.field('nuhertzNetlist').textContent,payload.native.netlist);
assert.equal(ui.field('nuhertzResults').querySelectorAll('img,svg,script').length,0);
assert.match(ui.field('nuhertzProvenance').textContent,/<script>alert/);
assert.match(ui.field('nuhertzProvenance').textContent,/Netlist: distributed parallel-coupled microstrip/);
assert.match(ui.field('nuhertzProvenance').textContent,/Curve: native LC ideal prototype/);
assert.match(ui.field('nuhertzResponseNote').textContent,/Substrate properties apply to the distributed netlist/);
assert.match(ui.field('nuhertzResponseNote').textContent,/does not analyze that distributed circuit/);
assert.match(ui.field('layoutHost').textContent,/No physical layout/);
assert.equal(ui.field('chartLegend').children.length,2);
assert.match(ui.field('chartLegend').textContent,/S11 Nuhertz native LC ideal prototype/);
assert.match(ui.field('chartLegend').textContent,/S21 Nuhertz native LC ideal prototype/);
assert.doesNotMatch(ui.field('chartLegend').textContent,/Qu~|realized|native HFSS/);
assert.equal(ui.field('matrixCard').hidden,true);assert.equal(ui.field('nativeHfssControls').hidden,true);
assert.equal(ui.field('legacyExports').hidden,true);
legacyExports.forEach(id=>assert.equal(ui.field(id).disabled,true));
// Bypass the disabled UI to verify that legacy action handlers also refuse native records.
for (const name of ['export-dxf','export-yaml','export-s2p','validate-hfss']) {
 const node=ui.document.querySelector('[data-ui-action="'+name+'"]');
 ui.emit(node,'click');
}
await settle();assert.equal(ui.requests.length,2);
action(ui,'nuhertz-netlist');action(ui,'nuhertz-yaml');await settle();
assert.deepEqual(downloads.map(d=>d.name),['nuhertz-filter.cir','nuhertz-filter-result.yaml']);
assert.equal(await (await fetch(downloads[0].url)).text(),payload.native.netlist);
const resultDownload=await fetch(downloads[1].url);
assert.deepEqual(Yaml.parse(await resultDownload.text()),payload);
""")


def test_lumped_native_response_keeps_lc_response_and_netlist_labels(tmp_path):
    run_ui(tmp_path, NATIVE_RESULT, NATIVE_BOOT + r"""
payload.spec={...payload.native.response_spec};payload.native.design_kind='lumped';
payload.native.response_source='nuhertz_lumped_ideal_response';
const ui=create(transport);native(ui);await settle();ui.input('nuhertzKind','lumped','change');await settle();
action(ui,'design');await settle();
assert.equal(ui.field('nuhertzResults').hidden,false);
assert.match(ui.field('nuhertzProvenance').textContent,/Netlist: lumped LC ladder/);
assert.match(ui.field('nuhertzProvenance').textContent,/Curve: native LC ideal response/);
assert.match(ui.field('chartLegend').textContent,/Nuhertz native LC ideal response/);
assert.doesNotMatch(ui.field('chartLegend').textContent,/prototype|distributed/);
assert.match(ui.field('nuhertzResponseNote').textContent,/native Nuhertz LC ideal filter response/);
assert.equal(ui.field('nuhertzNetlist').textContent,payload.native.netlist);
""")


def test_failed_native_rerun_clears_previous_result_before_request(tmp_path):
    run_ui(tmp_path, NATIVE_RESULT, NATIVE_BOOT + r"""
const pending=deferred();let designs=0;
const ui=create(request=>request.url.startsWith('/api/filter/nuhertz/status')
 ?Promise.resolve(response(available)):++designs===1?Promise.resolve(response(payload)):pending.promise);
native(ui);await settle();action(ui,'design');await settle();
assert.equal(ui.field('nuhertzJsonBtn').disabled,false);
action(ui,'design');
assert.equal(ui.field('nuhertzResults').hidden,true);assert.equal(ui.field('nuhertzJsonBtn').disabled,true);
assert.equal(ui.field('chartHost').children.length,0);assert.equal(ui.field('nuhertzNetlist').textContent,'');
pending.resolve(response({success:false,error:'<img src=x> License checkout failed'},503));await settle();
assert.match(ui.field('designStatus').textContent,/License checkout failed/);
assert.equal(ui.field('designStatus').querySelectorAll('img').length,0);
assert.match(ui.field('layoutHost').textContent,/Nuhertz design failed\. No result is available/);
assert.doesNotMatch(ui.field('layoutHost').textContent,/Preparing/);
assert.equal(ui.field('nuhertzResults').hidden,true);assert.equal(ui.field('designBtn').disabled,false);
assert.equal(ui.field('nuhertzNetlistBtn').disabled,true);assert.equal(ui.field('nuhertzJsonBtn').disabled,true);
assert.equal(ui.field('nuhertzProvenance').textContent,'');assert.equal(ui.field('chartLegend').children.length,0);
legacyExports.forEach(id=>assert.equal(ui.field(id).disabled,true));
assert.equal(ui.requests.length,3);assert(ui.requests.slice(1).every(r=>r.body.engine==='nuhertz_filtersolutions'));
""")


def test_native_transport_error_replaces_pending_panel_and_allows_retry(tmp_path):
    run_ui(tmp_path, NATIVE_RESULT, NATIVE_BOOT + r"""
let fail=true;
const ui=create(request=>request.url.startsWith('/api/filter/nuhertz/status')
 ?Promise.resolve(response(available)):fail?Promise.reject(new Error('Connection interrupted')):Promise.resolve(response(payload)));
native(ui);await settle();action(ui,'design');await settle();
assert.match(ui.field('designStatus').textContent,/Connection interrupted/);
assert.match(ui.field('layoutHost').textContent,/Nuhertz design failed\. No result is available/);
assert.equal(ui.field('nuhertzResults').hidden,true);assert.equal(ui.field('nuhertzJsonBtn').disabled,true);
assert.equal(ui.field('chartHost').children.length,0);assert.equal(ui.field('designBtn').disabled,false);
fail=false;action(ui,'design');await settle();
assert.equal(ui.field('nuhertzResults').hidden,false);assert.equal(ui.field('nuhertzJsonBtn').disabled,false);
assert.match(ui.field('layoutHost').textContent,/Native netlist available/);
""")


def test_changed_native_inputs_and_engine_switch_discard_late_results(tmp_path):
    run_ui(tmp_path, NATIVE_RESULT, NATIVE_BOOT + r"""
const pending=deferred();
const ui=create(request=>request.url.startsWith('/api/filter/nuhertz/status')
 ?Promise.resolve(response(available)):pending.promise);
native(ui);await settle();action(ui,'design');ui.input('nuhertzF0','3.5');
assert.equal(ui.field('designBtn').disabled,true);
ui.input('filterEngine','filterlib','change');
pending.resolve(response(payload));await settle();
assert.equal(ui.field('nuhertzResults').hidden,true);assert.equal(ui.field('chartHost').children.length,0);
assert.equal(ui.field('nuhertzJsonBtn').disabled,true);assert.equal(ui.field('designBtn').disabled,false);
assert.match(ui.field('designStatus').textContent,/retained analytical specification/);
native(ui);await settle();assert.equal(ui.field('nuhertzF0').value,'3.5');
""")


def test_lumped_butterworth_omits_irrelevant_ripple_substrate_and_legacy_fields(tmp_path):
    run_ui(tmp_path, NATIVE_RESULT, NATIVE_BOOT + r"""
const ui=create(request=>Promise.resolve(response(request.url.startsWith('/api/filter/nuhertz/status')
 ?available:{success:false,error:'end at request'})));
native(ui);await settle();ui.input('nuhertzKind','lumped','change');await settle();
assert.equal(ui.requests[1].url,'/api/filter/nuhertz/status?design_kind=lumped');
ui.input('nuhertzFamily','butterworth','change');
ui.input('nuhertzOrder','4');
assert.equal(ui.field('nuhertzSubstrate').hidden,true);assert.equal(ui.field('nuhertzRippleField').hidden,true);
action(ui,'design');await settle();
assert.deepEqual(ui.requests[2].body,{engine:'nuhertz_filtersolutions',spec:{
 design_kind:'lumped',filter_class:'band_pass',filter_type:'butterworth',order:4,
 f0_hz:2.44e9,bw_hz:200e6,z0:50,topology:'ladder'}});
""")


@pytest.mark.parametrize("kind", ["distributed", "lumped"])
def test_even_chebyshev_order_is_rejected_without_changing_inputs(tmp_path, kind):
    run_ui(tmp_path, NATIVE_RESULT, NATIVE_BOOT + "const kind=" + repr(kind) + r""";
const ui=create(request=>Promise.resolve(response(request.url.startsWith('/api/filter/nuhertz/status')
 ?available:{success:false,error:'end at request'})));
native(ui);await settle();
assert.equal(ui.field('nuhertzOrder').value,'5');
assert.match(ui.field('nuhertzOrderHint').textContent,/Chebyshev I: odd orders 3, 5, 7, 9 or 11/);
assert.match(ui.field('nuhertzOrderHint').textContent,/Butterworth: any integer from 2 to 12/);
ui.input('nuhertzKind',kind,'change');await settle();ui.input('nuhertzOrder','4');
const requestCount=ui.requests.length;action(ui,'design');await settle();
assert.equal(ui.requests.length,requestCount);
assert.match(ui.field('designStatus').textContent,/Chebyshev I requires an odd order/);
assert.equal(ui.field('nuhertzOrder').value,'4');
assert.equal(ui.field('nuhertzResults').hidden,true);assert.equal(ui.field('nuhertzJsonBtn').disabled,true);
assert.match(ui.field('layoutHost').textContent,/No result is available/);
ui.input('nuhertzFamily','butterworth','change');
assert.equal(ui.field('nuhertzOrder').value,'4');action(ui,'design');await settle();
assert.equal(ui.requests.length,requestCount+1);assert.equal(ui.requests.at(-1).body.spec.order,4);
assert.equal(ui.requests.at(-1).body.spec.filter_type,'butterworth');
assert.equal(ui.requests.at(-1).body.spec.design_kind,kind);
""")


def test_stale_detection_and_invalid_inputs_do_not_start_native_design(tmp_path):
    run_ui(tmp_path, NATIVE_RESULT, NATIVE_BOOT + r"""
const distributed=deferred();
const ui=create(request=>request.url.endsWith('distributed')?distributed.promise:
 Promise.resolve(response({...available,available:false,reason:'<img src=x> Missing API'})));
native(ui);ui.input('nuhertzKind','lumped','change');await settle();
distributed.resolve(response(available));await settle();
assert.equal(ui.field('designBtn').disabled,true);
assert.match(ui.field('nuhertzStatus').textContent,/Missing API/);
assert.equal(ui.field('nuhertzStatus').querySelectorAll('img').length,0);
const valid=create(transport);native(valid);await settle();valid.input('nuhertzOrder','4.5');
action(valid,'design');await settle();assert.equal(valid.requests.length,1);
assert.match(valid.field('designStatus').textContent,/integer from 2 to 12/);
assert.match(valid.field('layoutHost').textContent,/Nuhertz design failed\. No result is available/);
assert.equal(valid.field('designBtn').disabled,false);
""")


@pytest.mark.parametrize("invalid", [
    "payload.solver_execution_verified=false;",
    "payload.engine='filterlib';",
    "payload.response_ideal.f_hz=[2.44e9,2.2e9,2.7e9];",
    "payload.response_ideal.s21_db=[-1,null,-1];",
    "payload.native.netlist='';",
    "delete payload.native.response_source;",
    "payload.native.response_source='nuhertz_lumped_ideal_response';",
    "payload.native.response_design_kind='distributed';",
    "payload.native.response_aedt_version='2025.1';",
    "payload.native.response_spec.f0_hz=1e9;",
    "payload.native.response_spec.substrate=payload.spec.substrate;",
])
def test_incomplete_native_response_cannot_enable_outputs(tmp_path, invalid):
    run_ui(tmp_path, NATIVE_RESULT, NATIVE_BOOT + invalid + r"""
const ui=create(transport);native(ui);await settle();action(ui,'design');await settle();
assert.match(ui.field('designStatus').textContent,/incomplete Nuhertz execution evidence/);
assert.match(ui.field('layoutHost').textContent,/Nuhertz design failed\. No result is available/);
assert.equal(ui.field('nuhertzResults').hidden,true);assert.equal(ui.field('nuhertzJsonBtn').disabled,true);
assert.equal(ui.field('chartHost').children.length,0);legacyExports.forEach(id=>assert.equal(ui.field(id).disabled,true));
""")
