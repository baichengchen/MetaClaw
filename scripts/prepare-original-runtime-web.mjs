/** Prepare the original static website and modeler pages for the Rust host.
 * Exact source files only, fresh output, no build/solver/install/network action. */
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {BROWSER_MODELER_ASSETS} from '../sites/metahz/prepare-browser-modelers.mjs';
import {KICAD_EXAMPLE_INSTALLED_ROUTE,KICAD_EXAMPLE_ROOTS,assertInstalledWebOmitsKicadExamples,inKicadExampleRoot,readKicadExampleAssets} from '../sites/metahz/kicad-example-assets.mjs';

export const STATIC_EXPORT = 'STATIC_EXPORT.json';
// Release decision D-R3 (2026-11-14): the bundled KiCad example projects of RFIC Studio are published on metahz.ai
// only. The suite packager (package-rust-suite.mjs WEB_TYPES) and the online installer (src/installer/online/suite.ts)
// admit no KiCad file type, so the installed web leaves the whole example folder out and the installed RFIC Studio
// lists no example. Reversing it needs an exact catalog rule in both of those rosters, not only removing this line.
// WEB-048: the decision has one owner, KICAD_EXAMPLE_INSTALLED_ROUTE in sites/metahz/kicad-example-assets.mjs; these
// two names are its folder and reason, kept for the receipt and the callers that already read them.
if(KICAD_EXAMPLE_INSTALLED_ROUTE.installed!=='excluded')throw Error('The installed KiCad example route changed; this preparer implements the exclusion only (WEB-048, D-R3)');
export const KICAD_EXAMPLES_EXCLUDED = KICAD_EXAMPLE_INSTALLED_ROUTE.excluded;
export const KICAD_EXAMPLES_EXCLUSION_REASON = KICAD_EXAMPLE_INSTALLED_ROUTE.reason;
const excludedExampleRoot = root => root===KICAD_EXAMPLES_EXCLUDED || root.startsWith(KICAD_EXAMPLES_EXCLUDED+'/');
const extensions = new Set(['.html','.js','.mjs','.css','.wasm','.json','.yaml','.yml','.svg','.png','.jpg','.jpeg','.gif','.webp','.ico','.woff','.woff2','.ttf','.txt','.glb','.webmanifest','.npz','.csv','.stl','.zip','.step','.3mf']);
// Bundled KiCad example files of RFIC Studio (KS-1): these two types only, and only for the exact files that the
// example manifests of the exported site name (sites/metahz/kicad-example-assets.mjs); never a general allowance.
const KICAD_EXTENSIONS = new Set(['.kicad_sch','.kicad_pcb']);
const admittedType = (name, kicad) => { const type = path.extname(name).toLowerCase();
  return extensions.has(type) || (KICAD_EXTENSIONS.has(type) && kicad.has(name)); };
export function safeName(name) {
  return typeof name === 'string' && name.length <= 512 && /^[A-Za-z0-9_.-]+(?:\/[A-Za-z0-9_.-]+)*$/.test(name)
    && name.split('/').every(part => !part.startsWith('.') && !part.endsWith('.') && !/^(con|prn|aux|nul|com\d|lpt\d)(\.|$)/i.test(part));
}
function plain(target) {
  for(let item=path.resolve(target);;item=path.dirname(item)) {
    if(fs.existsSync(item) && fs.lstatSync(item).isSymbolicLink()) throw Error(`Linked input/output: ${item}`);
    if(path.dirname(item)===item) break;
  }
}
/** `kicad`: the exact KiCad example files the export may declare (default none, so a caller without the catalog
 * admits no .kicad_sch or .kicad_pcb file). */
export function validateStaticExport(value, files, kicad = new Set()) {
  if(!value || Object.keys(value).sort().join()!=='files,routes,schema' || value.schema!=='metaclaw.static-export/1'
    || !Array.isArray(value.files) || !value.files.length || value.files.length>2048 || !value.routes || Array.isArray(value.routes) || typeof value.routes!=='object') throw Error('Static export declaration differs');
  const declared=new Set(value.files);
  if(declared.size!==value.files.length || value.files.some(name=>!safeName(name) || !admittedType(name,kicad) || name===STATIC_EXPORT || !files.has(name))) throw Error('Static export file is invalid or absent');
  if(declared.size!==files.size || [...files].some(name=>!declared.has(name))) throw Error('Static export roster is incomplete');
  if(value.routes['/']!=='index.html' || Object.keys(value.routes).length>4096) throw Error('Static export root route differs');
  for(const [route,name] of Object.entries(value.routes)) {
    const segment=route.slice(1).replace(/\/$/,'');
    if(!route.startsWith('/') || (segment && !safeName(segment)) || route.startsWith('/api/') || route==='/api' || !declared.has(name) || !name.endsWith('.html')) throw Error('Static export route is unsafe or absent');
  }
  return value;
}
/** Installed pages outlive a versioned R2 object. Resolve future downloads through
 * the public Dashboard, whose release owner always selects the current installer. */
export function installedInstallerLinks(html) {
  let count=0;
  let page=html.replace(/<(?:a|button)\b[^>]*\bid=(["'])runtime-installer-download\1[^>]*>[\s\S]*?<\/(?:a|button)>/gi,()=>{
    count++;
    return '<a class="btn primary" id="runtime-installer-download" href="https://metahz.ai/dashboard/" target="_blank" rel="noopener">Get the current Windows installer</a>';
  });
  if(count)page=page.replace(/(id="runtime-installer-download"[^>]*>[\s\S]*?<\/a>\s*<\/div>\s*)<p class="note">[\s\S]*?<\/p>/g,
    '$1<p class="note">The public Dashboard shows the current installer version, size and signing information.</p>');
  return {page,count};
}
export function prepareOriginalRuntimeWeb({source, web, output}) {
  source=path.resolve(source);web=path.resolve(web);output=path.resolve(output);
  plain(source);plain(web);plain(output);
  if(fs.existsSync(output) || output===web || output.startsWith(web+path.sep)) throw Error('Output must be a fresh separate directory');
  const files=new Map(), folded=new Set(), excluded=[]; let total=0;
  // The example catalog of the exported site; nothing else may sit in an example folder (KS-1). Example folders
  // under the excluded folder (D-R3, every folder today) contribute nothing, so this route admits no KiCad file.
  const kicad=new Set(readKicadExampleAssets(web,KICAD_EXAMPLE_ROOTS.filter(root=>!excludedExampleRoot(root))).assets);
  const add=(name,bytes)=>{
    if(inKicadExampleRoot(name) && !kicad.has(name)) throw Error(`Unlisted KiCad example file: ${name}`);
    if(!safeName(name) || !admittedType(name,kicad) || folded.has(name.toLowerCase()) || bytes.length>64*1024*1024 || (total+=bytes.length)>256*1024*1024 || files.size>=2048) throw Error(`Invalid, repeated or oversized frontend file: ${name}`);
    folded.add(name.toLowerCase());files.set(name,bytes);
  };
  const read=filename=>{plain(filename);const before=fs.statSync(filename);if(!before.isFile() || before.size>64*1024*1024)throw Error('Bounded file required');const data=fs.readFileSync(filename),after=fs.statSync(filename);if(before.ino!==after.ino || before.mtimeMs!==after.mtimeMs || before.size!==after.size || data.length!==before.size)throw Error('Source changed during read');return data;};
  const walk=(root,rel='')=>{for(const item of fs.readdirSync(path.join(root,rel),{withFileTypes:true})) {
    const name=rel?`${rel}/${item.name}`:item.name;
    const reason=name==='3d.html'?'original installed modeler template replaces its public transport':name==='static/browser-modelers.js'?'public Dashboard-grant transport is replaced by installed same-origin authentication':name==='api'?'existing authenticated Rust API owns these paths':name==='runtime-suite'?'public online-installer delivery chunks remain at metahz.ai':name==='.vite'?'build-only Vite manifest':['\u005fheaders','\u005fredirects'].includes(name)?'Cloudflare hosting configuration':name.endsWith('.d.ts')?'compile-time TypeScript declarations':name===KICAD_EXAMPLES_EXCLUDED?KICAD_EXAMPLES_EXCLUSION_REASON:null;
    if(reason){excluded.push({path:name,reason});continue;}
    if(item.isSymbolicLink() || !safeName(name))throw Error(`Unsafe frontend input: ${name}`);
    if(item.isDirectory())walk(root,name);else if(item.isFile())add(name,read(path.join(root,name)));else throw Error('Non-file frontend member');
  }};
  walk(web);
  // The receipt always names the D-R3 exclusion, also when the exported site carries no example folder (for
  // example when the example files are not on the release commit): present says whether the folder was there.
  const exampleRow=excluded.find(row=>row.path===KICAD_EXAMPLES_EXCLUDED);
  if(exampleRow)exampleRow.present=true;else excluded.push({path:KICAD_EXAMPLES_EXCLUDED,reason:KICAD_EXAMPLES_EXCLUSION_REASON,present:false});
  const templates=[];
  // The old scene page is retired (2026-11-20); its addresses come from the website's redirects below.
  for(const page of ['3d']) {
    let template=read(path.join(source,'python/simulation/templates',page+'.html')).toString('utf8');
    if(!template.includes('src="/static/control-auth.js"'))throw Error('Original modeler authentication hook changed: '+page);
    template=template.replaceAll(' nonce="{{ csp_nonce }}"','');
    template=template.replace('src="/static/control-auth.js"','src="/static/unit-cell-runtime.js"');
    if(/\{[{%]/.test(template) || template.includes('/static/control-auth.js'))throw Error('Unresolved original template/authentication expression');
    templates.push(template);add(page+'.html',Buffer.from(template));
  }
  const roster=JSON.parse(read(path.join(source,'rust/metaclaw-runtime/resources/unit-cell-assets.json')));
  const modelerRoster=[...new Set([...roster,...BROWSER_MODELER_ASSETS.map(name=>'static/'+name)])];
  for(const name of modelerRoster) {
    const filename=['static/unit-cell-runtime.js','static/local-runtime-auth.js'].includes(name)?path.join(source,'rust/metaclaw-runtime/web',path.basename(name)):path.join(source,'python/simulation',name);
    const bytes=read(filename);
    if(files.has(name)) {if(!files.get(name).equals(bytes))throw Error(`Original asset conflicts with website export: ${name}`);}
    else add(name,bytes);
  }
  let relativeAssetReferences=0,installerLinks=0;
  for(const [name,bytes] of files) if(name.endsWith('.html')) {
    const installed=installedInstallerLinks(bytes.toString('utf8'));installerLinks+=installed.count;
    const text=installed.page.replace(/\b(src|href)=(["'])(\.\/[^"']+)\2/g,(original,attribute,quote,reference)=>{
      const split=reference.search(/[?#]/),pathname=split<0?reference:reference.slice(0,split),suffix=split<0?'':reference.slice(split);
      const member=path.posix.normalize(path.posix.join(path.posix.dirname(name),pathname));
      if(!files.has(member))return original;
      relativeAssetReferences++;
      return `${attribute}=${quote}/${member}${suffix}${quote}`;
    });
    if(!/<head(?:\s[^>]*)?>/i.test(text))throw Error(`Frontend page lacks a head: ${name}`);
    files.set(name,Buffer.from(text.replace(/<head(?:\s[^>]*)?>/i,match=>match+'<script src="/static/local-runtime-auth.js"></script>')));
  }
  // The page retains its original DOM/CSS and all Three.js license headers.
  for(const template of templates)for(const match of template.matchAll(/(?:src|href)="((?:\.\.\/)?(?:\/)?static\/[^"?#]+)"/g)) {
    const name=match[1].replace(/^\.\.\//,'').replace(/^\//,'');
    if(!files.has(name))throw Error(`Original page dependency missing: ${name}`);
  }
  const routes={};
  for(const name of files.keys()) if(name.endsWith('.html')) {
    const stem=name.slice(0,-5),base=stem==='index'?'':stem.endsWith('/index')?stem.slice(0,-6):stem;
    routes[`/${base}`]=name;if(base)routes[`/${base}/`]=name;
  }
  // The retained Unit Cell navigation uses the original local runtime URL.
  // Its exact target is the same exported Dashboard page, not an SPA fallback.
  if(routes['/dashboard/'])routes['/configurator']=routes['/dashboard/'];
  // Existing internal document aliases keep their target page. External or
  // wildcard deployment rules are not interpreted as runtime access grants.
  const redirects=path.join(web,'_redirects');
  if(fs.existsSync(redirects))for(const line of read(redirects).toString('utf8').split(/\r?\n/)) {
    if(!line.trim() || line.trim().startsWith('#'))continue;
    const [from,to,status,...extra]=line.trim().split(/\s+/);
    if(extra.length || !['301','302'].includes(status) || !routes[to] || !from.startsWith('/') || !safeName(from.slice(1).replace(/\/$/,'')))throw Error('Unsupported installed document alias');
    routes[from]=routes[to];
  }
  const manifest={schema:'metaclaw.static-export/1',files:[...files.keys()].sort(),routes};
  // WEB-048 post-condition: whatever staged the files and aliases above, the export holds no example file or route.
  assertInstalledWebOmitsKicadExamples(manifest.files,Object.keys(routes));
  validateStaticExport(manifest,new Set(files.keys()),kicad);
  fs.mkdirSync(output,{recursive:true});
  for(const[name,bytes]of files){const dest=path.join(output,name);fs.mkdirSync(path.dirname(dest),{recursive:true});fs.writeFileSync(dest,bytes,{flag:'wx'});}
  fs.writeFileSync(path.join(output,STATIC_EXPORT),JSON.stringify(manifest,null,2)+'\n',{flag:'wx'});
  return {schema:'metaclaw.original-runtime-web-preparation/1',created_at:new Date().toISOString(),source,web,output,files:files.size,bytes:[...files.values()].reduce((sum,bytes)=>sum+bytes.length,0),unit_cell_assets:roster.length,modeler_assets:modelerRoster.length,modeler_routes:['/3d'],excluded,relative_asset_references_normalized:relativeAssetReferences,installer_links_to_public_dashboard:installerLinks,template_changes:['remove Flask nonce placeholder (host policy unchanged)','replace the public Unit Cell modeler document with the original installed template','retain installed Unit Cell transport before common same-origin auth injection','prepend private same-origin authentication to installed HTML pages','resolve declared relative asset URLs against their original document directory for extensionless/alias routes','installed installer links resolve through the current public Dashboard instead of a superseded versioned object'],native_dispatches:0};
}
if(process.argv[1] && path.resolve(process.argv[1])===fileURLToPath(import.meta.url)) {
  const args=process.argv.slice(2),take=key=>{const i=args.indexOf(key);if(i<0 || !args[i+1])throw Error(`Missing ${key}`);return args[i+1];};
  console.log(JSON.stringify(prepareOriginalRuntimeWeb({source:take('--source'),web:take('--web'),output:take('--output')}),null,2));
}
