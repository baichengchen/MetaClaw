"""Reversible key-dictionary transport; canonical RF validation lives in delivery.

No references, content omission, authority flags, or external resources. The
wire is at most 16 MiB; expanded compact JSON at most 32 MiB, one million nodes,
64 levels. Per-evidence limits are still applied by canonical validators.
"""
import json
import math
import re
from metaclaw_core import yaml_io

SCHEMA='metahz.rfdesign-bundle-keydict/1'
MAX_BYTES=16*1024**2
MAX_DECODED_BYTES=32*1024**2
MAX_NODES=1_000_000
MAX_DEPTH=64
MAX_KEYS=65536
MAX_KEY_BYTES=16384
MAX_DICTIONARY_BYTES=1024**2
FORBIDDEN_KEYS=frozenset(('__proto__','prototype','constructor'))


def _json(value):return json.dumps(value,ensure_ascii=False,allow_nan=False,separators=(',',':'))


class _Budget:
    def __init__(self,maximum):self.nodes=0;self.bytes=0;self.maximum=maximum;self.active=set()
    def tick(self,depth):
        self.nodes+=1
        if self.nodes>MAX_NODES or depth>MAX_DEPTH:raise ValueError('Bundle transport node/depth bound exceeded')
    def add(self,n):
        self.bytes+=n
        if self.bytes>self.maximum:raise ValueError('Bundle transport decoded byte bound exceeded')


def _key(key):
    if not isinstance(key,str) or key in FORBIDDEN_KEYS:raise ValueError('Unsafe bundle transport property name')
    try:encoded=_json(key).encode('utf-8')
    except UnicodeError as error:raise ValueError('Valid Unicode property required') from error
    if len(encoded)>MAX_KEY_BYTES:raise ValueError('Bundle transport property length exceeded')
    return len(encoded)


def _walk(value,budget,*,depth=0,key_for=lambda k:k,transform_key=lambda k:k):
    budget.tick(depth)
    if type(value) in (dict,list):
        identity=id(value)
        if identity in budget.active:raise ValueError('Cyclic bundle transport tree')
        budget.active.add(identity)
        try:
            budget.add(2+max(0,len(value)-1))
            if isinstance(value,list):return [_walk(v,budget,depth=depth+1,key_for=key_for,transform_key=transform_key) for v in value]
            result={}
            for encoded_key,child in value.items():
                key=key_for(encoded_key);length=_key(key);budget.tick(depth+1);budget.add(length+1)
                output_key=transform_key(key)
                if output_key in result:raise ValueError('Duplicate decoded bundle transport property')
                result[output_key]=_walk(child,budget,depth=depth+1,key_for=key_for,transform_key=transform_key)
            return result
        finally:budget.active.remove(identity)
    if value is not None and type(value) not in (str,int,float,bool):raise ValueError('Finite JSON tree required')
    if type(value) is int and abs(value)>9007199254740991 or type(value) is float and (not math.isfinite(value) or abs(value)>9007199254740991 and value.is_integer()):
        raise ValueError('Finite safely representable JSON number required')
    try:budget.add(len(_json(value).encode('utf-8')))
    except (ValueError,UnicodeError) as error:raise ValueError('Finite Unicode JSON value required') from error
    return value


def encode_bundle_transport(bundle):
    """Encode complete data; callers must still validate the canonical bundle."""
    if not isinstance(bundle,dict) or bundle.get('schema')!='metahz.rfdesign-bundle/v1':raise ValueError('Canonical RF bundle required')
    keys=[];indexes={};dictionary_bytes=0
    def index(key):
        nonlocal dictionary_bytes
        if key not in indexes:
            dictionary_bytes+=_key(key)
            if len(keys)>=MAX_KEYS or dictionary_bytes>MAX_DICTIONARY_BYTES:raise ValueError('Bundle key dictionary bound exceeded')
            indexes[key]=str(len(keys));keys.append(key)
        return indexes[key]
    value=_walk(bundle,_Budget(MAX_DECODED_BYTES),transform_key=index)
    envelope=dict(schema=SCHEMA,keys=keys,value=value)
    _walk(envelope,_Budget(MAX_BYTES))
    text=_json(envelope)
    if len(text.encode('utf-8'))>MAX_BYTES:raise ValueError('Encoded bundle exceeds 16 MiB')
    return text


def decode_bundle_transport(value):
    """Decode only the explicit transport; unchanged plain objects pass through."""
    if not isinstance(value,dict) or value.get('schema')!=SCHEMA:return value
    _walk(value,_Budget(MAX_BYTES))
    if set(value)!= {'schema','keys','value'}:raise ValueError('Closed bundle transport envelope required')
    keys=value['keys']
    if not isinstance(keys,list) or len(keys)>MAX_KEYS:raise ValueError('Bounded bundle key dictionary required')
    total=0;seen=set()
    for key in keys:
        total+=_key(key)
        if key in seen:raise ValueError('Duplicate bundle dictionary property')
        seen.add(key)
    if total>MAX_DICTIONARY_BYTES:raise ValueError('Bundle key dictionary byte bound exceeded')
    if len(_json(value).encode('utf-8'))>MAX_BYTES:raise ValueError('Encoded bundle exceeds 16 MiB')
    used=set()
    def original(key):
        if not isinstance(key,str) or not re.fullmatch(r'0|[1-9][0-9]{0,4}',key):raise ValueError('Canonical decimal dictionary index required')
        i=int(key)
        if i>=len(keys):raise ValueError('Bundle dictionary index out of range')
        used.add(i);return keys[i]
    result=_walk(value['value'],_Budget(MAX_DECODED_BYTES),key_for=original)
    if len(used)!=len(keys):raise ValueError('Unused bundle dictionary property')
    if not isinstance(result,dict) or result.get('schema')!='metahz.rfdesign-bundle/v1':raise ValueError('Transport must contain one canonical RF bundle')
    return result


def load_bundle_transport(text):
    """Strict duplicate-key parsing before bounded expansion."""
    return decode_bundle_transport(yaml_io.loads(text,max_bytes=MAX_BYTES,max_nodes=MAX_NODES,max_depth=MAX_DEPTH))


def plain_bundle_json(bundle):
    value=_walk(bundle,_Budget(MAX_BYTES))
    return _json(value)


def bounded_bundle_tree(bundle):
    """Bound finite expanded data before expensive canonical replay."""
    return _walk(bundle,_Budget(MAX_DECODED_BYTES))
