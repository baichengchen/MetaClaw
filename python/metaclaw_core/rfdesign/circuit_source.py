"""Bounded recursive inspection of cell SPICE, without interpreting model code.

Declared primitive signatures are a boundary, not a provenance authority. Their
compact-model internals may legitimately contain controlled sources. This
inspector never mistakes those internals for an admitted cell-level gain block.
"""
import re
import math


def inspect_circuit_source(text, *, top, primitive_signatures):
    """Flatten explicit local subcircuits; reject hidden/recursive cell behavior.

    Supported cell leaves are X calls to declared primitive boundaries and
    scalar R/C/L or uniform T diagnostic leaves. Includes, conditional decks,
    parameter expressions and other unsupported syntax fail closed. No source
    text is executed, no model files are opened and no physical checks occur.
    """
    if not isinstance(text,str) or len(text)>2_000_000:raise ValueError('Bounded circuit source required')
    lines=[]
    for raw in text.splitlines():
        line=raw.strip()
        if not line or line.startswith('*'):continue
        if line.startswith('+'):
            if not lines:raise ValueError('Circuit continuation without a statement')
            lines[-1]+=' '+line[1:].strip()
        else:lines.append(line)
    definitions={};current=None
    for line in lines:
        words=line.split();card=words[0].lower()
        if card=='.subckt':
            if current is not None or len(words)<4:raise ValueError('Malformed/nested subcircuit definition')
            name=words[1].lower()
            if name in definitions:raise ValueError('Duplicate case-insensitive subcircuit '+name)
            pins=words[2:]
            if any('=' in p or p.lower()=='params:' for p in pins):raise ValueError('Unexpanded subcircuit parameter expressions')
            definitions[name]={'pins':pins,'lines':[]};current=name
        elif card=='.ends':
            if current is None or len(words)>2 or len(words)==2 and words[1].lower()!=current:raise ValueError('Unmatched subcircuit end')
            current=None
        elif current is None:raise ValueError('Cell source contains top-level directive or executable statement')
        else:definitions[current]['lines'].append(words)
    if current is not None:raise ValueError('Unterminated subcircuit')
    boundaries={k.lower():v for k,v in primitive_signatures.items()}
    if top.lower() not in definitions:raise ValueError('Top cell is missing')
    if top.lower() in boundaries:raise ValueError('Top active cell cannot be an opaque primitive boundary')
    leaves=[]
    def expand(name,path,netmap,stack):
        if name in stack:raise ValueError('Recursive subcircuit path '+path)
        if len(stack)>=32:raise ValueError('Circuit hierarchy exceeds depth32 at '+path)
        definition=definitions[name];seen=set()
        def net(token):return netmap.get(token.lower(),path+'.'+token)
        for words in definition['lines']:
            local=words[0];identity=path+'.'+local
            if local.lower() in seen:raise ValueError('Duplicate circuit instance '+identity)
            seen.add(local.lower());card=local[0].upper()
            if card in ('X','M','Q','D'):
                first=next((i for i,w in enumerate(words) if '=' in w or w.lower()=='params:'),len(words))
                if first<3:raise ValueError('Malformed primitive call '+identity)
                model=words[first-1].lower();nodes=words[1:first-1];params=words[first:]
                if any(w.lower()=='params:' or w.count('=')!=1 for w in params):raise ValueError('Unexpanded call parameters '+identity)
                names=set()
                for parameter in params:
                    key,value=parameter.split('=')
                    if key.lower() in names:raise ValueError('Duplicate model parameter '+identity)
                    names.add(key.lower())
                    try:numeric=float(value)
                    except ValueError:raise ValueError('Unexpanded model parameter expression '+identity) from None
                    if not math.isfinite(numeric):raise ValueError('Nonfinite model parameter '+identity)
                if model in boundaries:
                    pins=boundaries[model]
                    if len(nodes)!=len(pins):raise ValueError('Primitive terminal count mismatch '+identity)
                    leaves.append({'id':identity,'card':card,'model':model,'nodes':[net(n) for n in nodes],
                        'model_terminal_order':list(pins),'parameters':params})
                else:
                    if card!='X':raise ValueError('Unresolved primitive model '+identity)
                    if model not in definitions:raise ValueError('Opaque unresolved subcircuit '+identity+' -> '+model)
                    child=definitions[model]
                    if params:raise ValueError('Parameterized local hierarchy must be expanded '+identity)
                    if len(nodes)!=len(child['pins']):raise ValueError('Subcircuit terminal count mismatch '+identity)
                    expand(model,identity,{p.lower():net(n) for p,n in zip(child['pins'],nodes)},stack+(name,))
            elif card in ('R','C','L'):
                if len(words)!=4:raise ValueError('Unsupported passive model/expression '+identity)
                try:value=float(words[3])
                except ValueError:raise ValueError('Passive value must be expanded SI numeric '+identity) from None
                if not math.isfinite(value):raise ValueError('Nonfinite passive value '+identity)
                leaves.append({'id':identity,'card':card,'nodes':[net(n) for n in words[1:3]],'value':value})
            elif card=='T':
                if len(words)!=7 or set(w.split('=')[0].upper() for w in words[5:])!={'Z0','TD'}:
                    raise ValueError('Unsupported line syntax '+identity)
                try:values={w.split('=')[0].upper():float(w.split('=')[1]) for w in words[5:]}
                except ValueError:raise ValueError('Unexpanded line parameter expression '+identity) from None
                if any(not math.isfinite(v) for v in values.values()) or values['Z0']<=0 or values['TD']<0:
                    raise ValueError('Invalid diagnostic line parameters '+identity)
                leaves.append({'id':identity,'card':'T','nodes':[net(n) for n in words[1:5]],'parameters':words[5:]})
            else:raise ValueError('Cell-level behavioral/source/unsupported card '+identity)
            if len(leaves)>8192:raise ValueError('Circuit leaf ceiling exceeded')
    expand(top.lower(),top,{p.lower():p for p in definitions[top.lower()]['pins']},())
    return {'schema':'metahz.rfdesign-circuit-source-inspection/v1','top':top,'leaves':leaves,
        'recursive_expansion_checked':True,'model_authenticity_verified':False,'physical_qualified':False,
        'scope':'Explicit cell hierarchy and declared model signatures only; primitive source authenticity is not established'}
