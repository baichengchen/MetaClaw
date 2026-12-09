"""Exercise the shipped installed-Dashboard handoff without tokens or a listener."""
from pathlib import Path
import shutil
import subprocess


def test_installed_dashboard_authentication_owner_and_connection_order() -> None:
    template = Path(__file__).parent / "templates" / "configurator.html"
    result = subprocess.run([shutil.which("node"), "-e", r"""
const fs=require('node:fs'),assert=require('node:assert/strict');
const html=fs.readFileSync(process.argv[1],'utf8');
const detection='  function isLoopbackHost(name) {'+html.split('  function isLoopbackHost(name) {')[1].split('  // ---- Transport:')[0];
const connection='  async function connect() {'+html.split('  async function connect() {')[1].split('  async function finishConnect(')[0];
const window={location:{origin:'http://127.0.0.1:9123',hostname:'127.0.0.1',protocol:'http:'}};
const document={querySelector:()=>({getAttribute:()=> 'hosted'})};
const events=[],S={conn:'idle'},Runtime={hosted:false,base:'',loadToken(){}};
let discoveryController=null,release,refuse=false;
const owner={origin:window.location.origin,ready:async signal=>{
  events.push('handoff');assert(signal instanceof AbortSignal);
  await new Promise(resolve=>{release=resolve});
  if(refuse)throw Error('Storage unavailable');events.push('published');
}};
const helpers=new Function('window','document',detection+'return {installedPageAuth,detectHosted};')(window,document);
assert.equal(helpers.detectHosted(),true,'ordinary static loopback remains hosted');
window.MetaClawLocalAuth=owner;assert.equal(helpers.detectHosted(),false);
assert.equal(helpers.installedPageAuth(),owner);
for(const bad of [{...owner,origin:'http://127.0.0.1:9124'},{...owner,ready:null}]) {
  window.MetaClawLocalAuth=bad;assert.equal(helpers.detectHosted(),true);
}
window.MetaClawLocalAuth=owner;window.location.hostname='example.invalid';
assert.equal(helpers.detectHosted(),true);window.location.hostname='127.0.0.1';
const found={base:'',hello:{configurator:{paired:true}}};
const connect=new Function('window','S','Runtime','installedPageAuth','candidateBases','renderProbes','setConn','log','loopbackPermission','findRuntime','finishConnect','disconnect','discoveryFailure','AbortController','suiteRuntime',
  'let discoveryController=null;'+connection+'return connect;')(
  window,S,Runtime,helpers.installedPageAuth,()=>[''],()=>{},value=>{S.conn=value},()=>{},async()=>{events.push('permission');return 'unknown'},
  async()=>{events.push('probe');return found},async()=>{events.push('connected')},async()=>{},()=> 'not ready',AbortController,()=>true);
(async()=>{
  let pending=connect();await Promise.resolve();assert.deepEqual(events,['handoff']);
  release();await pending;assert.deepEqual(events,['handoff','published','probe','connected']);
  S.conn='idle';events.length=0;refuse=true;pending=connect();await Promise.resolve();release();await pending;
  assert.deepEqual(events,['handoff']);assert.equal(S.conn,'error','failed storage cannot claim a connection');
  S.conn='idle';events.length=0;refuse=false;Runtime.hosted=true;pending=connect();await pending;
  assert.deepEqual(events,['permission','probe','connected'],'hosted pages never use installed handoff');
})().catch(error=>{console.error(error);process.exitCode=1;});
""", str(template)], capture_output=True, text=True, timeout=15, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
