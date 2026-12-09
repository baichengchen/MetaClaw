"""Actual journal-source loading, without a journal mutation or native launch."""
import ast
from pathlib import Path
import pytest
from metaclaw_hfss.runtime import p0hpc_journal
from simulation.adapters.hfss_adapter import render_hfss_pyaedt_script
from simulation.adapters.hfss_construction.backend import load_backend


def snapshot_loader(inject):
    source=ast.parse(render_hfss_pyaedt_script())
    function=next(node for node in source.body if isinstance(node,ast.FunctionDef)
        and node.name=='close_p0_host_dso_transaction_after_release')
    def assigns(node,name):
        return isinstance(node,ast.Assign) and any(isinstance(target,ast.Name) and target.id==name for target in node.targets)
    start=next(i for i,node in enumerate(function.body) if assigns(node,'module_name'))
    stop=next(i for i,node in enumerate(function.body) if assigns(node,'intent_authority'))
    body=function.body[start:stop]
    if not inject:
        body=[node for node in body if not (isinstance(node,ast.Assign)
            and any(isinstance(target,ast.Attribute) and target.attr=='native_protocol' for target in node.targets))]
    return compile(ast.fix_missing_locations(ast.Module(body=body,type_ignores=[])),'generated-terminal-loader','exec')


def test_actual_journal_snapshot_fails_before_and_loads_with_frozen_protocol_after():
    backend=load_backend()
    path=Path(p0hpc_journal.__file__)
    namespace={**backend.__dict__,'snapshot_raw':path.read_bytes(),'snapshot_path':path}
    with pytest.raises(ImportError,match='relative import'):
        exec(snapshot_loader(False),namespace)
    exec(snapshot_loader(True),namespace)
    module=namespace['module']
    assert module.__package__ is None
    assert module.native_protocol is backend.native_data
    assert module.ENCODING==backend.native_data.ENCODING
    assert module.native_protocol.loads(b'status: retained\n')=={'status':'retained'}
    assert callable(module.close_after_inprocess_restore)
