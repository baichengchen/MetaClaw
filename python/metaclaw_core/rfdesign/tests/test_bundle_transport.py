"""Transport-only boundaries plus unchanged canonical bundle admission."""
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import pytest
from metaclaw_core import rfdesign
from metaclaw_core.rfdesign import bundle_transport as t,delivery
from metaclaw_core.rfdesign.records import has_errors
from metaclaw_core.rfdesign.tests.test_circuit_serializer_replay import supplied_serializer_development


def transport_tree():
    # Explicit inert codec fixture, not a schema-valid RF result.
    return dict(schema=delivery.BUNDLE_SCHEMA,examples=[{'repeated_key':'µ波','empty':{},'array':[True,None,-0.0,1.25],'0':'literal numeric key'}]*3)


def test_exact_finite_tree_and_negative_zero_roundtrip():
    tree=transport_tree();original=deepcopy(tree);text=t.encode_bundle_transport(tree)
    decoded=t.load_bundle_transport(text)
    assert decoded==tree==original and math.copysign(1,decoded['examples'][0]['array'][2])==-1
    assert t.decode_bundle_transport(json.loads(text))==tree
    assert not has_errors(delivery.reopen_bundle(delivery.serialize_bundle(rfdesign.export_bundle(rfdesign.create_project('monolithic_on_die')),compact=True))['issues'])


def test_full_native_development_preserved_and_canonical_verdicts_still_enforced():
    project,entry=supplied_serializer_development();bundle=rfdesign.export_bundle(project,circuit_diagnostics={entry['id']:entry})
    compact=delivery.serialize_bundle(bundle,compact=True);decoded=t.load_bundle_transport(compact)
    assert decoded==bundle and len(compact.encode())<len(json.dumps(bundle).encode())
    opened=delivery.reopen_bundle(compact);assert not has_errors(opened['issues'])
    assert opened['circuit_diagnostics']==bundle['circuit_diagnostics']
    decoded['circuit_diagnostics'][entry['id']]['physical_development']['physical_qualified']=True
    assert has_errors(delivery.reopen_bundle(t.encode_bundle_transport(decoded))['issues'])
    with pytest.raises(ValueError):delivery.serialize_bundle(decoded,compact=True)


@pytest.mark.parametrize('defect',['dictionary_duplicate','unused','index_leading_zero','index_negative','index_range','extra','prototype','constructor','nonfinite','nested_transport'])
def test_malformed_transport_is_rejected(defect):
    value=json.loads(t.encode_bundle_transport(transport_tree()))
    if defect=='dictionary_duplicate':value['keys'].append(value['keys'][0])
    elif defect=='unused':value['keys'].append('never_used')
    elif defect=='index_leading_zero':value['value']['00']=value['value'].pop('0')
    elif defect=='index_negative':value['value']['-1']=None
    elif defect=='index_range':value['value']['65535']=None
    elif defect=='extra':value['trusted']=True
    elif defect in ('prototype','constructor'):value['keys'][0]='__proto__' if defect=='prototype' else 'constructor'
    elif defect=='nonfinite':value['value']['0']=float('inf')
    else:value['value']['0']=t.SCHEMA
    with pytest.raises(ValueError):t.decode_bundle_transport(value)


@pytest.mark.parametrize('text',[
    '{"schema":"metahz.rfdesign-bundle-keydict/1","schema":"other","keys":[],"value":{}}',
    '{"schema":"metahz.rfdesign-bundle-keydict/1","keys":["schema"],"value":{"0":"a","0":"b"}}',
])
def test_duplicate_wire_keys_reject_before_decoder(text):
    with pytest.raises(ValueError):t.load_bundle_transport(text)


def test_separate_decoded_limit_does_not_raise_wire_or_node_limits():
    key='long_'+('x'*1019)
    tree=dict(schema=delivery.BUNDLE_SCHEMA,rows=[{key:0} for _ in range(17000)])
    encoded=t.encode_bundle_transport(tree)
    assert len(encoded.encode())<t.MAX_BYTES and len(json.dumps(tree,separators=(',',':')).encode())>t.MAX_BYTES
    assert t.load_bundle_transport(encoded)==tree
    tree['rows']*=2
    with pytest.raises(ValueError,match='byte bound'):t.encode_bundle_transport(tree)
    # Repeated short indexes cannot expand unboundedly through long keys.
    wire=dict(schema=t.SCHEMA,keys=['schema','rows',key],value={'0':delivery.BUNDLE_SCHEMA,'1':[{'2':0} for _ in range(34000)]})
    with pytest.raises(ValueError,match='byte bound'):t.decode_bundle_transport(wire)
    with pytest.raises(ValueError):t.load_bundle_transport(' '*t.MAX_BYTES+'{}')
    deep=[];cursor=deep
    for _ in range(65):child=[];cursor.append(child);cursor=child
    with pytest.raises(ValueError,match='depth'):t.encode_bundle_transport(dict(schema=delivery.BUNDLE_SCHEMA,deep=deep))


def test_cycles_unsafe_integers_and_unsupported_values_do_not_serialize():
    for invalid in (float('nan'),9007199254740992,object(),{'__proto__':{}}):
        with pytest.raises(ValueError):t.encode_bundle_transport(dict(schema=delivery.BUNDLE_SCHEMA,value=invalid))
    cyclic=[];cyclic.append(cyclic)
    with pytest.raises(ValueError,match='Cyclic'):t.encode_bundle_transport(dict(schema=delivery.BUNDLE_SCHEMA,value=cyclic))


def test_node_budget_counts_values_and_property_names():
    with pytest.raises(ValueError,match='node/depth'):t.encode_bundle_transport(dict(schema=delivery.BUNDLE_SCHEMA,rows=[None]*1_000_000))


def test_process_evidence_ceiling_is_not_transport_expansion_permission():
    from metaclaw_core.rfdesign.process_evidence import _bounded
    evidence={'synthetic_test_only':'x'*(12*1024**2)}
    with pytest.raises(ValueError,match='byte ceiling'):_bounded(evidence)


def test_opt_in_actual_complete_bundle_preserves_every_attachment():
    source=os.environ.get('METACLAW_TRANSPORT_BUNDLE')
    if not source:pytest.skip('Set METACLAW_TRANSPORT_BUNDLE inside the root worker to an actual admitted full bundle')
    text=Path(source).read_text(encoding='utf-8');original=t.load_bundle_transport(text)
    encoded=delivery.serialize_bundle(original,compact=True);decoded=t.load_bundle_transport(encoded)
    assert decoded==original and len(encoded.encode('utf-8'))<=t.MAX_BYTES
    reopened=delivery.reopen_bundle(encoded);assert not has_errors(reopened['issues'])
    for key in ('process_geometry_artifacts','process_geometry_evidence','controller_layout_artifacts','circuit_diagnostics'):
        assert reopened.get(key,{})==original.get(key,{})
