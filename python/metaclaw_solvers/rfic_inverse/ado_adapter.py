"""RFIC physical grammar and numerical feedback adapter for the existing ADO."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from metaclaw_core import yaml_io
from metaclaw_core.ado.controller import domain_feedback_controller
from metaclaw_core.ado.ollama import OllamaClient
from metaclaw_core.rfic_inverse_contract import proposal_schema, validate_proposal
from . import stages60
from .objectives import rank_key


class RficAdoDomain:
    def __init__(self, campaign, evaluator, ledger, root):
        self.campaign, self.evaluator, self.ledger, self.root = campaign, evaluator, ledger, Path(root)
        config=campaign['engines']['search']
        self.model=config['model']
        self.client=OllamaClient(config['endpoint'])

    def readiness(self):
        return self.evaluator.readiness()

    def baseline(self):
        return self.evaluator.create_candidate(
            {p['id']:p['initial'] for p in self.campaign['search_space']},
            parent_id=None,proposal_source='physical_baseline')

    def deliberate_perturbation(self, baseline):
        parameters=dict(baseline['parameters'])
        for p in self.campaign['search_space']:
            current=parameters[p['id']]
            trial=p['maximum'] if current!=p['maximum'] else p['minimum']
            if p['minimum'] <= trial <= p['maximum'] and trial != current:
                parameters[p['id']]=trial
                return self.evaluator.create_candidate(parameters,parent_id=baseline['id'],
                    proposal_source='deliberate_geometry_perturbation')
        raise ValueError('Admitted search space has no legal geometry perturbation')

    def propose(self, parent, history, round_index, repair):
        feedback=[]
        for result in history[-8:]:
            row={key:result.get(key) for key in ('id','candidate_id','status','parameters','fidelity_id')}
            row['metrics']={key:value for key,value in (result.get('metrics') or {}).items() if key not in {'samples','frequencies','frequencies_Hz'}}
            feedback.append(row)
        evidence=dict(campaign_id=self.campaign['id'],parent_candidate_id=parent['id'],
            current_parameters=parent['parameters'],physical_parameters=self.campaign['search_space'],
            fixed_analysis=self.campaign['analysis'],specification=self.campaign['specification'],
            numerical_feedback=feedback,previous_rejection=repair,
            instruction='Propose one fresh physical edit. Do not repeat evaluated parameter combinations.')
        with self.ledger.run(family='model',case=f'ADO feedback round {round_index+1}',
                engine='Ollama '+self.model,timeout_seconds=120,heavy=True) as execution:
            proposal, receipt=self.client.propose(role='geometry',model=self.model,evidence=evidence,
                schema=proposal_schema(parent['id'],self.campaign['search_space']),
                decision_index=self.ledger.snapshot()['counts']['model'],
                master_seed=self.campaign['search']['master_seed'],timeout_seconds=120,
                context_tokens=8192,prompt_profile='rfic_physical_v1')
            receipt.update(execution_id=execution['id'],feedback_evaluation_ids=[r['id'] for r in feedback])
            return proposal,receipt

    def compile(self,parent,proposal):
        parameters=validate_proposal(proposal,parent_id=parent['id'],
            search_space=self.campaign['search_space'],current_parameters=parent['parameters'])
        return self.evaluator.create_candidate(parameters,parent_id=parent['id'],
            proposal_source='live_ADO',proposal=proposal)

    def evaluate(self,candidate,*,fresh=False):
        result=self.evaluator.evaluate(candidate,fresh=fresh)
        # Geometry is retained once in the immutable numerical artifact, not
        # duplicated in every ADO journal revision or model feedback prompt.
        return {**result,'layout':None,'circuit':None}

    def rank(self,evaluation):
        return rank_key(evaluation)

    def verify_perturbation(self,baseline,perturbed):
        return self.evaluator.verify_perturbation(baseline,perturbed)

    def verification(self,baseline,finalists):
        return self.evaluator.verify(baseline,finalists)

    def cancelled(self):
        return getattr(self,'cancel_path',self.root/'cancel.requested').exists()


class StagedRficAdoDomain(RficAdoDomain):
    """ADO edits select, size/bias, place and route, and owns the check gate.

    Each proposal is compiled through the physical60 compiler and must pass the
    check stage (and the configured official DRC/LVS, when supplied) before
    the evaluator spends any numerical work. Check failures return to the
    model as stage-attributed repair feedback. The evaluator alone produces
    and ranks RF metrics; this domain never invents them.
    """
    maximum_proposal_attempts = 3

    def __init__(self, campaign, evaluator, ledger, root, client=None, official_checks=None):
        self.campaign, self.evaluator, self.ledger, self.root = campaign, evaluator, ledger, Path(root)
        config=campaign['engines']['search']
        self.model=config['model']
        self.client=client if client is not None else OllamaClient(config['endpoint'])
        # official_checks(scene, directory) -> {'drc_passed','lvs_passed',...}
        self.official_checks=official_checks
        self.directory=self.root/'staged'
        self.directory.mkdir(parents=True,exist_ok=True)

    def _next_id(self):
        return 'staged60_%03d'%len(list(self.directory.glob('*.check.yaml')))

    def _checks(self, limit=6):
        rows=sorted(self.directory.glob('*.check.yaml'))[-limit:]
        return [{k:v for k,v in yaml_io.read_yaml(row).items() if k in ('candidate_id','status','violations','official')}
                for row in rows]

    def _build(self, design, *, parent, source, proposal=None):
        candidate_id=self._next_id()
        lineage=dict(source=source,parent_candidate_id=parent['id'] if parent else None,proposal=deepcopy(proposal))
        scene,check=stages60.compile_and_check(design,candidate_id=candidate_id,
            parent_candidate_id=lineage['parent_candidate_id'],lineage=lineage)
        if scene is not None and self.official_checks is not None:
            official=self.official_checks(scene,self.directory/candidate_id)
            check['official']=official
            check['official_drc'],check['official_lvs']=official['drc_passed'],official['lvs_passed']
            for name in ('drc','lvs'):
                if not official[name+'_passed']:
                    check['violations'].append(dict(check='official_'+name,stages=['place','route'],
                        message=f'Official PDK {name.upper()} failed; see {candidate_id}/{name}'))
            if check['violations']:
                check['status'],scene='failed',None
        yaml_io.write_yaml(self.directory/(candidate_id+'.check.yaml'),check,overwrite=False)
        if scene is None:
            raise ValueError(stages60.repair_feedback(check))
        yaml_io.write_yaml(self.directory/(candidate_id+'.yaml'),scene,overwrite=False)
        return dict(id=candidate_id,parameters=deepcopy(check['design']),design=deepcopy(check['design']),
            parent_id=lineage['parent_candidate_id'],proposal_source=source,proposal=deepcopy(proposal),
            scene='staged/'+candidate_id+'.yaml',check='staged/'+candidate_id+'.check.yaml')

    def baseline(self):
        return self._build(stages60.default_design(),parent=None,source='physical_baseline')

    def deliberate_perturbation(self, baseline):
        # The first geometric step that passes the check stage, in grammar order.
        rejected=[]
        for item in stages60.GRAMMAR:
            if item['kind']!='number' or item['unit']!='um':
                continue
            current=baseline['design'][item['id']]
            trial=current+item['step'] if current+item['step']<=item['maximum'] else current-item['step']
            design=dict(baseline['design'],**{item['id']:trial})
            try:
                return self._build(design,parent=baseline,source='deliberate_geometry_perturbation')
            except ValueError as exc:
                rejected.append(str(exc))
        raise ValueError('No legal staged geometry perturbation passed the check stage: '+'; '.join(rejected))

    def propose(self, parent, history, round_index, repair):
        feedback=[]
        for result in history[-8:]:
            row={key:result.get(key) for key in ('id','candidate_id','status','fidelity_id')}
            row['metrics']={key:value for key,value in (result.get('metrics') or {}).items() if key not in {'samples','frequencies','frequencies_Hz'}}
            feedback.append(row)
        evidence=dict(campaign_id=self.campaign['id'],parent_candidate_id=parent['id'],
            current_design=parent['design'],stages=stages60.grammar_by_stage(),
            specification=self.campaign['specification'],numerical_feedback=feedback,
            check_feedback=self._checks(),previous_rejection=repair,
            instruction='Propose one fresh staged edit. Do not repeat evaluated designs; repair the stage named by any check failure.')
        with self.ledger.run(family='model',case=f'Staged ADO round {round_index+1}',
                engine='Ollama '+self.model,timeout_seconds=120,heavy=True) as execution:
            proposal, receipt=self.client.propose(role='geometry',model=self.model,evidence=evidence,
                schema=stages60.proposal_schema(parent['id']),
                decision_index=self.ledger.snapshot()['counts']['model'],
                master_seed=self.campaign['search']['master_seed'],timeout_seconds=120,
                context_tokens=16384,prompt_profile='rfic_staged_v1')
            receipt.update(execution_id=execution['id'],feedback_evaluation_ids=[r['id'] for r in feedback])
            return proposal,receipt

    def compile(self,parent,proposal):
        design=stages60.validate_proposal(proposal,parent_id=parent['id'],current_design=parent['design'])
        return self._build(design,parent=parent,source='live_ADO',proposal=proposal)

    def rank(self,evaluation):
        rank=getattr(self.evaluator,'rank',None)
        if callable(rank):
            return rank(evaluation)
        from .coupling60 import rank_candidate
        return rank_candidate(evaluation)


def optimize(campaign,evaluator,ledger,root):
    domain=RficAdoDomain(campaign,evaluator,ledger,root)
    return domain_feedback_controller(ledger.store,campaign,domain).run()


def optimize_staged(campaign,evaluator,ledger,root,*,client=None,official_checks=None):
    domain=StagedRficAdoDomain(campaign,evaluator,ledger,root,client=client,official_checks=official_checks)
    return domain_feedback_controller(ledger.store,campaign,domain).run()
