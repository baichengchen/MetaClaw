"""Generated-source contract only; never invoke generated main or a solver."""
import ast
import copy
import hashlib
import json

from metaclaw_hfss.runtime import native_protocol
from simulation.adapters.hfss_adapter import render_hfss_pyaedt_script


def test_generated_mesh_review_accepts_current_and_inspects_original_only():
    source=render_hfss_pyaedt_script()
    names={'mesh_policy_review_audit_integrity_payload','_legacy_mesh_policy_review_audit_integrity_sha256',
           'inspect_original_mesh_policy_review_audit_payload','mesh_policy_review_audit_integrity_sha256',
           'verify_mesh_policy_review_audit_payload'}
    tree=ast.parse(source)
    functions=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in names]
    assert {node.name for node in functions} == names
    namespace={'hashlib':hashlib,'json':json,'native_data':native_protocol,'json_safe':lambda value:value}
    exec(compile(ast.Module(body=functions,type_ignores=[]),'<generated-mesh-contract>','exec'),namespace)
    current={'schema_version':2,'encoding':native_protocol.ENCODING,'accepted':True,'review_note':'fixture review only'}
    current['audit_integrity_sha256']=namespace['mesh_policy_review_audit_integrity_sha256'](current)
    assert namespace['verify_mesh_policy_review_audit_payload'](current)['valid']
    old={'schema_version':1,'accepted':True,'review_note':'original fixture only'}
    old['audit_integrity_sha256']=hashlib.sha256(json.dumps(old,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    before=copy.deepcopy(old)
    inspected=namespace['inspect_original_mesh_policy_review_audit_payload'](old)
    assert inspected['original_integrity_verified'] and not inspected['current_authorization_granted']
    assert not namespace['verify_mesh_policy_review_audit_payload'](old)['valid']
    assert old==before


def test_original_generation_two_cannot_render_or_translate(tmp_path):
    import pytest
    from simulation.adapters import hfss_adapter_v2
    with pytest.raises(RuntimeError,match='read-only'):
        hfss_adapter_v2.render_hfss_pyaedt_script()
    with pytest.raises(RuntimeError,match='read-only'):
        hfss_adapter_v2.HfssPyaedtAdapter().translate({},tmp_path/'no-output')
    assert not (tmp_path/'no-output').exists()
