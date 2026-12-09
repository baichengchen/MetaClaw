"""One physical candidate evaluator shared by headless ADO and runtime workers."""
from __future__ import annotations

from copy import deepcopy, copy
from datetime import datetime, timezone
import importlib.util
from pathlib import Path
import uuid

import numpy as np

from metaclaw_core import yaml_io
from metaclaw_core.ado.ollama import OllamaClient
from metaclaw_core.rfic_inverse_contract import CAPABILITIES,READINESS_SCHEMA,EVALUATION_SCHEMA,validate_campaign
from metaclaw_solvers.rfic_amplifier.source_model import native_executable,MODEL_REVISION,admitted_models
from metaclaw_solvers.rfic_amplifier.circuit import native_version
from metaclaw_solvers.rfic_amplifier.validation import model_limits
from metaclaw_solvers.rfic_amplifier.native_boundary import solve_candidate_dc,characterize_candidate_compact
from .geometry import resolve_seed,compile_candidate,is_geometry_noop
from .partition import EM_PORT_NODES
from .dc_spreading import prepare_candidate_dc
from .coupling import NetworkBlock,compose_networks
from .objectives import amplifier_metrics,rank_key
from .circuit_view import circuit_payload


def resolve_engines(seed):
    executable=native_executable()
    if executable is None:raise FileNotFoundError('Admitted ngspice executable is unavailable')
    admitted_models()
    client=OllamaClient('http://127.0.0.1:11434')
    models=client.models()
    model='gemma4:e4b'
    if model not in {m['name'] for m in models}:
        raise RuntimeError('Campaign model gemma4:e4b is not installed; no silent model switch')
    return dict(search=dict(engine='Agentic Discovery Operator',model=model,endpoint='http://127.0.0.1:11434',
                    entrypoint='metaclaw_core.ado.controller.domain_feedback_controller',profile='ado.rfic.physical.v1'),
        passive_EM=dict(engine='PNGF',entrypoint='metaclaw_solvers.pngf_gpu.engine.PngfEngine',
            material_extension='metaclaw_solvers.pngf_gpu.material.solve_material_sources',
            background='native FDFD / cuDSS',bank_scope=seed['revision']),
        active_circuit=dict(engine=native_version(),executable=str(executable),model='npn13G2',
            model_paths=[str(path) for path in admitted_models()],
            model_revision=MODEL_REVISION,terminal_order=['c','b','e','bn'],fingers=10),
        numerical=dict(native_residual_max=1e-10,condition_max=1e12,reciprocity_max=1e-3,
            passivity_sigma_max=1.001,complex_S_refinement_max=.02,gain_refinement_max_dB=.2,
            coherent_field_error_max=.05,improvement_resolution=.2,absolute_wave_floor=1e-15,
            guard_coverage='No full-partition guard frequencies admitted: retained HBT measurements span 0.1–65 GHz, '
                'but broadband RFcmim/rhigh/ptap/material coverage and the fixed 50 GHz external Q13 fixture are not qualified. '
                'The in-band study does not establish all-frequency stability.'),
        guard_frequencies_Hz=[])


def native_readiness_detail(repository,campaign_id,geometry_revision):
    """Select current bound recovery status without treating it as qualification."""
    report=Path(repository)/'docs/rfic-studio/inverse-design/pngf/readiness.yaml'
    if not report.is_file():return None
    native=yaml_io.read_yaml(report)
    pointer=native.get('current_recovery_pointer')
    if pointer:
        relative=Path(pointer);path=Path(repository)/relative
        if relative.is_absolute() or '..' in relative.parts or not path.resolve().is_relative_to(Path(repository).resolve()):
            raise ValueError('Native recovery receipt must remain in this repository')
        if path.is_file():
            current=yaml_io.read_yaml(path)
            if (current.get('schema')=='metahz.rfic-pngf-recovery-readiness/1'
                    and current.get('campaign_id')==campaign_id and current.get('geometry_revision')==geometry_revision):
                return current.get('reason','Physical recovery still requires qualified native evidence')
    if native.get('geometry_revision')==geometry_revision and native.get('physical_bank_completed') is False:
        return ('Historical native RFIC preparation predicted '+format(native['estimated_device_bytes']/2**30,'.1f')+
            ' GiB device memory; the then-tested GPU had '+format(native['physical_gpu_MiB']/1024,'.1f')+
            ' GiB. No bound current physical qualification receipt supersedes that attempt.')
    return None


class CandidateEvaluator:
    def __init__(self,campaign,out,ledger):
        self.campaign=validate_campaign(campaign);self.root=Path(out);self.ledger=ledger
        self.root.mkdir(parents=True,exist_ok=True)
        self.seed=resolve_seed()
        self.cancel_path=self.root/'cancel.requested'
        self.source_matches=(self.campaign['search_space']==self.seed['search_space']
            and self.campaign['partition']==self.seed['partition']
            and self.campaign['seed']['revision']==self.seed['revision'])
        snapshot=Path(self.campaign['seed'].get('geometry_path',''))
        if snapshot.is_file():
            frozen=yaml_io.read_yaml(snapshot,max_bytes=16*1024*1024)
            self.source_matches=self.source_matches and all(frozen.get('numerical_geometry',{}).get(key)==self.seed['numerical_geometry'].get(key)
                for key in ('schema','units','conductors','stack'))
        else:self.source_matches=False

    def qualification_receipt(self):
        """Follow only an explicitly selected immutable recovery receipt."""
        pointer=self.root/'qualification-current.yaml'
        path=self.root/'qualification.yaml'
        if pointer.is_symlink():raise ValueError('Qualification pointer must remain in its owned campaign')
        if pointer.is_file():
            choice=yaml_io.read_yaml(pointer)
            if choice.get('schema')!='metahz.rfic-qualification-pointer/1' or choice.get('campaign_id')!=self.campaign['id']:
                raise ValueError('Qualification pointer belongs to another campaign')
            relative=Path(choice.get('proof',''))
            if relative.is_absolute() or not relative.parts or '..' in relative.parts:
                raise ValueError('Qualification receipt must remain in its owned campaign')
            path=self.root/relative
            if (not path.resolve().is_relative_to(self.root.resolve())
                    or any((self.root/Path(*relative.parts[:i])).is_symlink()
                           for i in range(1,len(relative.parts)+1))):
                raise ValueError('Qualification receipt must remain in its owned campaign')
        return yaml_io.read_yaml(path) if path.is_file() else {}

    def readiness(self):
        blockers=[]
        executable=native_executable()
        if executable is None:blockers.append('Admitted native ngspice executable is unavailable')
        if not self.source_matches:blockers.append('Current physical source differs from the frozen campaign; pre-search amendment or new campaign required')
        geometry_ready=self.seed['qualification'].get('ready') is True
        if not geometry_ready:blockers.append(self.seed['qualification'].get('reason','Physical partition unqualified'))
        adapter=importlib.util.find_spec('metaclaw_solvers.rfic_inverse.pngf_adapter') is not None
        if not adapter:blockers.append('RFIC PNGF native adapter is not available')
        proof=self.qualification_receipt()
        qualified=(self.source_matches and geometry_ready and proof.get('passed') is True and proof.get('geometry_revision')==self.seed['revision']
            and proof.get('partition_revision')==self.seed['partition']['revision'])
        if not qualified:blockers.append('Current RFIC physical PNGF/coupled qualification has not passed')
        fields=qualified and geometry_ready and self.source_matches and proof.get('fields_qualified') is True
        pngf_detail='Current complete RFIC multiport qualification required'
        detail=native_readiness_detail(Path(__file__).resolve().parents[3],self.campaign['id'],self.seed['revision'])
        if detail:
            pngf_detail=detail
            if not qualified:blockers.append(detail)
        capabilities={key:dict(ready=False,detail='Not qualified') for key in CAPABILITIES}
        capabilities.update(native_transistor=dict(ready=executable is not None,detail='Existing native IHP/ngspice implementation'),
            physical_partition=dict(ready=geometry_ready,detail=self.seed['qualification'].get('reason','Physical partition admitted')),
            pngf_multiport=dict(ready=qualified,detail=pngf_detail),
            coupled_evaluator=dict(ready=qualified,detail='Current same-geometry coupled evaluation required'),
            ado_feedback=dict(ready=True,detail='Existing local Ollama adapter; each run still checks installed model and live inference'),
            candidate_fields=dict(ready=fields,detail='Independent same-geometry coherent field verification required'),
            physical_nonlinear=dict(ready=False,detail='No broadband/DC/harmonic physical network qualification'))
        return dict(schema=READINESS_SCHEMA,campaign_id=self.campaign['id'],ready=not blockers,blockers=blockers,capabilities=capabilities)

    def create_candidate(self,parameters,*,parent_id,proposal_source,proposal=None):
        if not self.source_matches:raise RuntimeError('Current physical source differs from frozen campaign input')
        geometry=compile_candidate(parameters)
        identity='candidate_'+uuid.uuid4().hex[:12]
        directory=self.root/'candidates'/identity;directory.mkdir(parents=True)
        if parent_id:
            parent=yaml_io.read_yaml(self.root/'candidates'/parent_id/'geometry.yaml',max_bytes=16*1024*1024)
            if is_geometry_noop(parent,geometry):raise ValueError('Physical parameter edit did not change actual numerical geometry')
        candidate=dict(id=identity,parameters=geometry['parameters'],parent_id=parent_id,
            proposal_source=proposal_source,proposal=proposal,geometry_revision=geometry['revision'],
            physics_revision=identity+'_'+geometry['revision'],
            geometry_path=str(directory/'geometry.yaml'))
        yaml_io.write_yaml(directory/'geometry.yaml',geometry,max_bytes=16*1024*1024)
        yaml_io.write_yaml(directory/'candidate.yaml',candidate)
        return candidate

    def evaluate(self,candidate,*,fresh=False,frequencies_Hz=None,family='search',fidelity='search'):
        if not self.source_matches:
            raise RuntimeError('Current physical source differs from the frozen campaign; native dispatch is not admitted')
        geometry=yaml_io.read_yaml(candidate['geometry_path'],max_bytes=16*1024*1024)
        if geometry['parameters']!=candidate['parameters'] or geometry['revision']!=candidate['geometry_revision']:
            raise ValueError('Candidate geometry binding mismatch')
        if geometry!=compile_candidate(candidate['parameters']):
            raise ValueError('Saved candidate differs from its current canonical physical geometry or qualification')
        if geometry['qualification'].get('ready') is not True:
            raise RuntimeError('Physical geometry is not admitted: '+geometry['qualification'].get('reason','unknown'))
        readiness=self.readiness()
        if readiness.get('ready') is not True:
            raise RuntimeError('Current physical qualification does not admit native dispatch: '+
                               '; '.join(readiness.get('blockers',[])))
        if self.ledger.bundle_id is None and self.ledger.snapshot().get('accounting_policy'):
            with self.ledger.bundle(family=family,case='Physical RFIC candidate '+candidate['id']+' '+fidelity,
                    max_operations=16,resources=dict(candidate_id=candidate['id'],geometry_revision=geometry['revision'],
                    frequencies_Hz=list(frequencies_Hz or self.campaign['analysis']['search_frequencies_Hz']),
                    fidelity=fidelity,fresh=fresh)) as grouped:
                bound=copy(self);bound.ledger=grouped
                return bound.evaluate(candidate,fresh=fresh,frequencies_Hz=frequencies_Hz,family=family,fidelity=fidelity)
        from .pngf_adapter import RFICEvaluator
        eval_id='evaluation_'+uuid.uuid4().hex[:12]
        directory=self.root/'candidates'/candidate['id']/'evaluations'/eval_id;directory.mkdir(parents=True)
        f=list(frequencies_Hz or self.campaign['analysis']['search_frequencies_Hz'])
        dc_proof=prepare_candidate_dc(geometry,directory/'dc-spreading',ledger=self.ledger,
            collector_supply_V=self.campaign['analysis']['collector_supply_V'],
            base_bias_supply_V=self.campaign['analysis']['bias_supply_V'],
            cancel_check=self.cancel_path.exists,family=family)
        spec=dc_proof['native_spec']
        yaml_io.write_yaml(directory/'native-partition.yaml',spec)
        dc=solve_candidate_dc(spec,directory/'dc',ledger=self.ledger,family=family,cancel_check=self.cancel_path.exists)
        active=characterize_candidate_compact(spec,dc,f,directory/'active',ledger=self.ledger,family=family,cancel_check=self.cancel_path.exists)
        if (list(active['frequencies_Hz'])!=f or active['port_nodes']!=spec['compact_port_nodes']
                or active.get('convention')!='RMS_exp_positive_j_omega_t' or active.get('current_direction')!='into_block'):
            raise ValueError('Native compact frequency/terminal/convention metadata differs from the frozen circuit boundary')
        native=RFICEvaluator(geometry,f,directory/'pngf',self.ledger)
        native.cancel_path=self.cancel_path
        passive=native.evaluate(geometry,fresh=fresh,family=family,fidelity=fidelity)
        if passive.get('qualified') is not True:raise RuntimeError('RFIC passive PNGF result failed its numerical qualification')
        if (passive.get('port_nodes')!=list(EM_PORT_NODES) or passive.get('frequencies_Hz')!=f
                or passive.get('phase_convention')!='RMS_exp_positive_j_omega_t'
                or passive.get('current_direction')!='into_network'
                or passive.get('reference_impedances_ohm')!=[50.]*len(EM_PORT_NODES)):
            raise ValueError('Passive frequency/port/convention metadata differs from frozen physical boundary')
        active_block=NetworkBlock('native_IHP_compact',[(n,'0') for n in active['port_nodes']],'Y',active['Y_S'])
        em_block=NetworkBlock('physical_PNGF',[(n,'0') for n in passive['port_nodes']],'S',passive['S'])
        incident=np.zeros((len(f),2),complex);incident[:,0]=np.sqrt(1e-6)
        fixtures=spec['fixtures']+[dict(id=name+'_SOURCE',kind='V',p=name,n='0',value=0) for name in spec['supplies']]
        coupled=compose_networks(f,[active_block,em_block],fixtures,[('RF_IN','0'),('RF_OUT','0')],incident_waves=incident)
        compact=coupled['excited_interfaces']['native_IHP_compact']
        indices={node:i for i,node in enumerate(active['port_nodes'])}
        v=compact['voltage_rms_V'];currents=compact['current_into_rms_A']
        be=np.sqrt(2)*float(np.max(np.abs(v[:,indices['B']]-v[:,indices['E']])))
        ce=np.sqrt(2)*float(np.max(np.abs(v[:,indices['C']]-v[:,indices['E']])))
        ic=np.sqrt(2)*float(np.max(np.abs(currents[:,indices['C']])))
        extrema=dict(VBE_V=[dc['VBE_V']-be,dc['VBE_V']+be],VCE_V=[dc['VCE_V']-ce,dc['VCE_V']+ce],
            collector_current_A=[dc['collector_current_A']-ic,dc['collector_current_A']+ic])
        drive_violations=sorted(set(model_limits(extrema['VBE_V'][0],extrema['VCE_V'][0],extrema['collector_current_A'][0])+
            model_limits(extrema['VBE_V'][1],extrema['VCE_V'][1],extrema['collector_current_A'][1])))
        np.savez(directory/'coupled-response.npz',frequencies_Hz=f,S=coupled['S'],
                 EM_incident=coupled['excited_interfaces']['physical_PNGF']['incident_sqrt_W'])
        def area(points):
            p=np.asarray(points,float)
            return .5*abs(float(np.dot(p[:,0],np.roll(p[:,1],1))-np.dot(p[:,1],np.roll(p[:,0],1))))
        # Declared tie-breaker: sum of actual conductor polygon areas by layer;
        # holes subtracted, overlaps retained consistently for all candidates.
        metal_area=sum(area(row['outer_um'])-sum(area(h) for h in row['holes_um'])
            for row in geometry['numerical_geometry']['conductors'])
        metrics=amplifier_metrics(f,coupled['S'],dc['Pdc_total_W'],self.campaign['specification'],metal_area_um2=metal_area)
        metrics['metal_area_definition']='Sum of EM-owned conductor/via polygon areas by layer, subtracting holes; overlapping source polygons counted separately'
        result=dict(schema=EVALUATION_SCHEMA,id=eval_id,candidate_id=candidate['id'],
            status='model_limit_violation' if drive_violations else ('completed_feasible' if metrics['feasible'] else 'completed_infeasible'),eligible=not drive_violations,
            parameters=deepcopy(candidate['parameters']),layout=geometry['layout'],circuit=circuit_payload(spec),metrics=metrics,
            fidelity_id='rfic_'+fidelity+'_finite_volume_v1',physics_revision=candidate['physics_revision'],
            partition_revision=spec['partition_revision'],reference_impedances_ohm=[50.,50.],
            numerical_grid=deepcopy(passive['finite_volume_grid']),
            specification=deepcopy(self.campaign['specification']),coverage=geometry['numerical_geometry']['coverage'],
            artifacts={'directory':str(directory),'evaluation':str(directory/'evaluation.yaml'),
                'coupled_response':'coupled-response.npz','incident_power_W':1e-6},
            engine_identities={'circuit':active['solver'],'PNGF':passive['engine']})
        result['linearized_drive']=dict(incident_power_W=1e-6,extrema=extrema,violations=drive_violations,
            scope='Conservative sampled linearized electrical envelope around the native DC point; no nonlinear stability claim')
        yaml_io.write_yaml(directory/'evaluation.yaml',result,max_bytes=16*1024*1024)
        return result

    def qualify(self,*,recovery_reason=None):
        from .pngf_adapter import qualify_rfic
        destination=self.root/'qualification'
        if recovery_reason is not None:
            if not isinstance(recovery_reason,str) or not recovery_reason.strip():
                raise ValueError('An explicit recovery qualification reason is required')
            destination=self.root/'qualification-recovery'/('attempt_'+uuid.uuid4().hex[:12])
            destination.mkdir(parents=True)
        proof=qualify_rfic(self.seed,self.campaign,destination,self.ledger)
        proof.update(geometry_revision=self.seed['revision'],partition_revision=self.seed['partition']['revision'])
        if recovery_reason is not None:
            proof['recovery_reason']=recovery_reason
            path=destination/'qualification.yaml'
            yaml_io.write_yaml(path,proof,overwrite=False)
            pointer=self.root/'qualification-current.yaml'
            yaml_io.write_yaml(pointer,dict(schema='metahz.rfic-qualification-pointer/1',campaign_id=self.campaign['id'],
                proof=path.relative_to(self.root).as_posix(),reason=recovery_reason,
                recorded_at=datetime.now(timezone.utc).isoformat(timespec='milliseconds')),overwrite=pointer.exists())
            return proof
        path=self.root/'qualification.yaml'
        if path.exists():
            if yaml_io.read_yaml(path)==proof:return proof
            raise ValueError('Qualification evidence exists with different outcome; preserve it before a new explicit attempt')
        yaml_io.write_yaml(path,proof,overwrite=False)
        return proof

    def verify(self,baseline,finalists):
        from .verification import verify_finalists
        return verify_finalists(self,baseline,finalists)

    def verify_perturbation(self,baseline,perturbed):
        def scattering(result):
            with np.load(Path(result['artifacts']['directory'])/'coupled-response.npz',allow_pickle=False) as data:
                return data['S'].copy()
        if baseline['parameters']==perturbed['parameters']:raise ValueError('Perturbation is a parameter no-op')
        first,second=scattering(baseline),scattering(perturbed)
        relative=float(np.linalg.norm(second-first)/max(np.linalg.norm(first),1e-15))
        tolerance=max(1e-7,10*self.campaign['numerical']['native_residual_max'])
        proof=dict(schema='metahz.rfic-geometry-causality/1',baseline_id=baseline['candidate_id'],
            perturbed_id=perturbed['candidate_id'],relative_complex_S_change=relative,
            equation_noise_floor=tolerance,passed=relative>tolerance,
            limitation='Equation-level causality; mesh uncertainty remains a separate finalist gate')
        yaml_io.write_yaml(self.root/'geometry-causality.yaml',proof,overwrite=(self.root/'geometry-causality.yaml').exists())
        if not proof['passed']:raise RuntimeError('Geometry changed but coupled response is not resolved above numerical equation noise')
        return proof
