"""Studio navigation preserves the existing workspaces and runtime boundaries."""
from pathlib import Path
import shutil
import subprocess
from html.parser import HTMLParser
from urllib.parse import urljoin


ROOT = Path(__file__).resolve().parent


class PageElements(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.links = []
        self.scripts = []
        self.ids = set()
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        if "id" in dict(attrs):
            self.ids.add(dict(attrs)["id"])
        if tag == "a":
            self.links.append(dict(attrs))
        if tag == "script":
            self.scripts.append(dict(attrs))


def test_studio_hub_and_legacy_workspaces_render_without_solver_calls(monkeypatch):
    import app as runtime

    monkeypatch.setattr(runtime, "_ui_state_payload", lambda: {})
    client = runtime.app.test_client()
    response = client.get("/metasurface")
    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "<h1>Metasurface Design Studio</h1>" in html
    assert "<h2>Unit Cell Designer</h2>" in html
    assert "<h2>Metasurface Designer</h2>" in html
    elements = PageElements(html)
    assert {"/3d", "/scene"} <= {link["href"] for link in elements.links}
    assert "mcnav-root" in elements.ids
    assert {script["src"] for script in elements.scripts} == {"/static/yaml-data.js", "/static/control-auth.js", "/static/metaclaw-nav.js"}
    policy = response.headers["Content-Security-Policy"]
    for script in elements.scripts:
        assert script.get("nonce")
        assert "'nonce-" + script["nonce"] + "'" in policy
    assert client.get("/static/metasurface-studio.css").status_code == 200
    for path, title in (("/3d", "Unit Cell Designer"), ("/scene", "Metasurface Designer")):
        child = client.get(path)
        assert child.status_code == 200
        child_html = child.get_data(as_text=True)
        assert f"<title>{title} · Metasurface Design Studio</title>" in child_html
        child_elements = PageElements(child_html)
        assert "mcnav-root" in child_elements.ids
        assert any(urljoin("http://localhost" + path, script.get("src", "")) == "http://localhost/static/metaclaw-nav.js" for script in child_elements.scripts)


def test_native_navigation_groups_both_designers_in_the_studio():
    node = shutil.which("node")
    assert node
    result = subprocess.run([node, "-e", r'''
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict');
const script=fs.readFileSync(process.argv[1],'utf8');
class Element {
 constructor(tag){this.tag=tag;this.children=[];this.dataset={};this.handlers={};}
 setAttribute(name,value){this[name]=value;}
 append(...children){this.children.push(...children);}
 appendChild(child){this.children.push(child);}
 replaceChildren(...children){this.children=children;}
 addEventListener(name,handler){this.handlers[name]=handler;}
}
for(const url of ['http://127.0.0.1:8505/configurator','http://127.0.0.1:8505/metasurface','http://127.0.0.1:8505/3d','http://127.0.0.1:8505/scene/','file:///workspace/3d.html','file:///workspace/scene.html']){
 const root=new Element('div'),elements=[],hits=[],location=new URL(url);location.assign=value=>hits.push(value);
 const document={getElementById:id=>id==='mcnav-root'?root:null,createElement:tag=>{const element=new Element(tag);elements.push(element);return element;}};
 vm.runInNewContext(script,{document,window:{location}});
 const links=elements.find(element=>element.className==='mcnav-links').children;
 const active=links.filter(link=>link['aria-current']==='page');
 assert.deepEqual(links.map(link=>link.textContent),['Home','Dashboard','Metasurface','EM','Filter','RFIC','Learning','MCWorld','Roadmap']);
 assert.equal(active.length,1);assert.equal(active[0].textContent,location.pathname==='/configurator'?'Dashboard':'Metasurface');
 assert.equal(links.find(link=>link.textContent==='Metasurface').href,location.protocol==='file:'?'metasurface.html':'/metasurface');
 assert.equal(links.find(link=>link.textContent==='Dashboard').href,location.protocol==='file:'?'configurator.html':'/configurator');
 assert.equal(links.find(link=>link.textContent==='Filter').href,'https://metahz.ai/filter');
 assert.equal(links.find(link=>link.textContent==='RFIC').href,'https://metahz.ai/rfic');
 assert.equal(links.some(link=>['/3d','/scene','/fabrication'].includes(link.href)),false);
 for(const link of links){assert.equal(link.tag,'a');assert.equal(link.target||'_self','_self');
  const destination=new URL(link.href,location);
  assert.ok([location.origin,'https://metahz.ai','https://mcworld.metahz.ai'].includes(destination.origin));
  assert.equal(destination.search,'');assert.equal(destination.hash,'');
 }
 assert.deepEqual(hits,[],'Rendering navigation must not navigate automatically');
}
''', str(ROOT / "static" / "metaclaw-nav.js")], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stdout + result.stderr


def test_dashboard_studio_link_is_same_origin_and_defaults_open_the_hub():
    html = (ROOT / "templates" / "configurator.html").read_text(encoding="utf-8")
    elements = PageElements(html)
    assert "mcnav-root" in elements.ids
    assert sum(script.get("src") == "/static/metaclaw-nav.js" for script in elements.scripts) == 1
    assert 'else if (path === "/3d" || path === "/scene") openRuntimePage("/metasurface");' in html
