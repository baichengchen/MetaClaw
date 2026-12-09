"""Execute the actual typed-form/chat script with controlled DOM/HTTP boundaries."""
from pathlib import Path
import json
import shutil
import subprocess

from simulation.rf_calculator_catalog import public_catalog


HERE = Path(__file__).resolve().parent
HARNESS = r"""
const fs=require('node:fs'),assert=require('node:assert/strict');
new Function('module',fs.readFileSync(process.argv[1]+'/static/yaml-data.js','utf8'))(undefined);
const Yaml=globalThis.MetaClawYaml;
const catalogue=JSON.parse(process.argv[2]);
class Event {constructor(type,options={}){this.type=type;Object.assign(this,options);}preventDefault(){}}
class Element {
 constructor(tag='div'){this.tagName=tag.toUpperCase();this.children=[];this.events={};this.attributes={};this.dataset={};this._value='';this._text='';this.disabled=false;this.nodeType=1;}
 get textContent(){return this._text+this.children.map(c=>c.textContent).join('');}
 set textContent(v){this._text=String(v);this.children=[];}
 get value(){return this.tagName==='SELECT'?(this._value||this.children[0]?.value||''):this._value;}
 set value(v){this._value=String(v);}
 append(...nodes){nodes.forEach(n=>{n.parentNode=this;this.children.push(n);});}
 prepend(...nodes){nodes.forEach(n=>{n.parentNode=this;});this.children.unshift(...nodes);}
 replaceChildren(...nodes){this.children=[];this._text='';this._value='';this.append(...nodes);}
 remove(){this.parentNode.children=this.parentNode.children.filter(n=>n!==this);}
 addEventListener(type,fn){(this.events[type]??=[]).push(fn);}
 dispatchEvent(event){if(!event.target)event.target=this;(this.events[event.type]||[]).forEach(fn=>fn(event));if(event.bubbles&&this.parentNode)this.parentNode.dispatchEvent(event);return true;}
 setAttribute(name,value){this.attributes[name]=String(value);}
 reportValidity(){return true;}scrollIntoView(){}focus(){}
}
const ids={};
const template=fs.readFileSync(process.argv[1]+'/templates/calc.html','utf8');
for(const match of template.matchAll(/<([a-z]+)[^>]*\bid="([^"]+)"/g))ids[match[2]]=new Element(match[1]);
ids.rfFixedForm.append(ids.rfFields,ids.rfFixedSubmit);
const document=new Element();document.createElement=tag=>new Element(tag);document.getElementById=id=>id==='gcpwForm'?null:ids[id]||null;
const window={},calls=[],pending=[];
const fetch=(url,options)=>{assert.equal(options.headers['Content-Type'],'application/yaml');calls.push(Yaml.parse(options.body));return new Promise(resolve=>pending.push(resolve));};
new Function('window','document','module',fs.readFileSync(process.argv[1]+'/static/rf-calculator.js','utf8'))(window,document,undefined);
new Function('window','document','fetch','Event','CustomEvent','module',fs.readFileSync(process.argv[1]+'/static/rf-calculator-forms.js','utf8'))(window,document,fetch,Event,Event,undefined);
const tick=()=>new Promise(setImmediate);
const respond=async(index,result,ok=true)=>{pending[index]({ok,text:async()=>Yaml.serialize(result)});await tick();};
const descendants=root=>root.children.flatMap(child=>[child,...descendants(child)]);
const input=name=>descendants(ids.rfFields).find(el=>el.name===name);
const edit=(element,value,type='input')=>{assert(element,'input exists');element.value=value;element.dispatchEvent(new Event(type,{bubbles:true}));};
const click=element=>element.dispatchEvent(new Event('click',{bubbles:true}));
const choose=id=>edit(ids.rfCalculatorSelect,id,'change');
const example=id=>{choose(id);click(ids.rfLoadExample);};
const submit=()=>ids.rfFixedForm.dispatchEvent(new Event('submit'));
const chat=value=>{edit(ids.chatInput,value);click(ids.sendBtn);};
(async()=>{
await respond(0,{success:true,definitions:catalogue,lm:{configured:LM,model:'Synthetic model'}});
"""


def run_ui(body, *, lm=False):
    node = shutil.which('node')
    assert node, 'Node.js is required for calculator form regression tests.'
    result = subprocess.run(
        [node, '-e', HARNESS.replace('configured:LM', 'configured:' + str(lm).lower()) + body
         + '\n})().catch(error=>{console.error(error);process.exitCode=1;});', str(HERE), json.dumps(public_catalog())],
        capture_output=True, text=True, timeout=30, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_every_catalogued_form_renders_and_submits_its_typed_example_without_model():
    run_ui(r"""
const expected=catalogue.filter(item=>!item.id.startsWith('grounded_coplanar'));
assert.equal(ids.rfCalculatorSelect.children.length,expected.length);
assert.match(ids.rfChatStatus.textContent,/Chat needs a local model/);
for(const definition of expected){
 example(definition.id);submit();const index=calls.length-1;
 assert.equal(calls[index].calculator,definition.id,ids.rfFixedResult.textContent);
 for(const [key,value]of Object.entries(definition.example))assert.deepEqual(calls[index].params[key],value,definition.id+':'+key);
 await respond(index,{success:true,result:{calculator:definition.id,output:123}});
 assert.equal(ids.rfFixedSubmit.disabled,false);
}
const count=calls.length;chat('noise figure for LNA');assert.equal(calls.length,count);
assert.match(ids.chatMessages.textContent,/fixed input forms/);
""")


def test_conversion_selection_and_nested_stage_edits_are_submitted_exactly():
    run_ui(r"""
example('dbm_watts');edit(input('conversion_input'),'watts','change');edit(input('watts'),'0.5');submit();
assert.deepEqual(calls[1].params,{watts:.5});await respond(1,{success:true,result:{watts:.5}});
example('noise_figure_cascade');
const add=descendants(ids.rfFields).find(el=>el.tagName==='BUTTON'&&el.textContent==='Add stage');click(add);
edit(input('stages[2].gain_db'),'20');edit(input('stages[2].nf_db'),'3');submit();
assert.equal(calls[2].params.stages.length,3);assert.equal(calls[2].params.stages[2].gain_db,20);
await respond(2,{success:true,result:{total_nf_db:2}});
const remove=descendants(ids.rfFields).find(el=>el.tagName==='BUTTON'&&el.textContent==='Remove');click(remove);submit();
assert.equal(calls[3].params.stages.length,2);assert.equal(calls[3].params.stages[0].name,'Mixer');
""")


def test_input_edits_discard_stale_success_and_error_and_preserve_current_busy_state():
    run_ui(r"""
example('free_space_path_loss');submit();edit(input('distance_m'),'200');submit();
await respond(1,{success:true,result:{fspl_db:1}});assert.match(ids.rfFixedResult.textContent,/Calculating/);assert.equal(ids.rfFixedSubmit.disabled,true);
await respond(2,{success:true,result:{fspl_db:2}});assert.match(ids.rfFixedResult.textContent,/2/);assert.equal(ids.rfFixedSubmit.disabled,false);
submit();choose('dbm_watts');await respond(3,{success:false,error:'obsolete'},false);assert.equal(ids.rfFixedResult.textContent,'');
example('dbm_watts');submit();await respond(4,{success:false,error:'Current failure'},false);assert.equal(ids.rfFixedResult.textContent,'Current failure');assert.equal(ids.rfFixedSubmit.disabled,false);
""")


def test_missing_input_context_is_preserved_then_cleared_after_calculation():
    run_ui(r"""
chat('calculate noise cascade');assert.deepEqual(calls[1].context,[]);
await respond(1,{success:true,result:{status:'needs_input',message:'What are the stage gains and noise figures?'}});
chat('LNA 15 dB gain and 1.2 dB NF');assert.equal(calls[2].context.length,2);assert.equal(calls[2].context[0].content,'calculate noise cascade');
await respond(2,{success:true,result:{calculator:'noise_figure_cascade',total_nf_db:1.2}});
chat('20 dBm in watts');assert.deepEqual(calls[3].context,[]);
await respond(3,{success:true,result:{status:'needs_input',message:'Please confirm power'}});
click(ids.rfChatClear);chat('new request');assert.deepEqual(calls[4].context,[]);
""", lm=True)


def test_chat_edit_blocks_obsolete_response_and_no_model_response_keeps_forms_usable():
    run_ui(r"""
chat('first calculation');edit(ids.chatInput,'changed request');await respond(1,{success:true,result:{old_result:42}});
assert.doesNotMatch(ids.chatMessages.textContent,/old result/);assert.equal(ids.sendBtn.disabled,false);
chat('changed request');await respond(2,{success:true,result:{status:'needs_model',message:'Chat needs a local model or connected LM service.'}});
assert.match(ids.rfChatStatus.textContent,/Chat needs a local model/);
example('free_space_path_loss');submit();assert.equal(calls[3].calculator,'free_space_path_loss');
""", lm=True)


def test_template_preserves_dedicated_waveguide_and_uses_text_only_form_script():
    template=(HERE/'templates/calc.html').read_text(encoding='utf8')
    script=(HERE/'static/rf-calculator-forms.js').read_text(encoding='utf8')
    assert 'id="gcpwForm"' in template
    assert '/static/rf-calculator-forms.js' in template
    assert 'innerHTML' not in script
    assert 'sendCalc(' not in template
    assert 'id="rfChatClear"' in template
