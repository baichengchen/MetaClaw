"""Explicit interrupted-campaign reconciliation without hidden native replay."""
from copy import deepcopy
from pathlib import Path

from metaclaw_core import yaml_io
from metaclaw_core.rfic_inverse_contract import closed


def reconcile(campaign,ledger,root,receipt):
    closed(receipt,('schema','campaign_id','state_revision','operation','action','reason'),'Reconciliation')
    if receipt['schema']!='metahz.rfic-inverse-reconciliation/1' or receipt['campaign_id']!=campaign['id']:
        raise ValueError('Reconciliation belongs to another campaign')
    if receipt['action']!='retry_failed_operation' or not isinstance(receipt['reason'],str) or not receipt['reason']:
        raise ValueError('Only an explicit explained retry is admitted')
    state=ledger.store.get(campaign['id'])
    if state['revision']!=receipt['state_revision'] or state['pending']!=receipt['operation'] or not state['pending']:
        raise ValueError('Reconciliation does not match the exact pending operation revision')
    usage=ledger.snapshot()
    if any(e['status']=='running' for e in usage['executions']):
        raise RuntimeError('A native operation remains reserved; establish its actual stopped ownership before recovery')
    # No unsuccessful artifact is relabeled successful. Retry consumes new budget.
    state.setdefault('reconciliations',[]).append(deepcopy(receipt))
    state.update(retry_operation=deepcopy(state['pending']),pending=None,status='interrupted',error=None)
    state=ledger.store.save('domain_campaign',state,state['revision'],'explicit_failed_operation_reconciled')
    path=Path(root)/('reconciliation_'+str(state['revision'])+'.yaml')
    yaml_io.write_yaml(path,receipt)
    return state
