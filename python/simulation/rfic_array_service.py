"""Canonical RFIC array revisions and jobs on the existing local runtime.

Uses the existing RFIC service's owner isolation, SQLiteJobStore and owned-process
environment. It does not import numerical solvers or launch physical analyses.
"""
from __future__ import annotations
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from pathlib import Path
import re
import os
import math
import subprocess
import sys
import threading
import time
import uuid
from metaclaw_core import owned_process, rfdesign, yaml_io
from metaclaw_core.file_lock import RunLock
from metaclaw_core.rfdesign.component_models import catalog
from metaclaw_core.rfdesign.project import DESIGN_OPS
from metaclaw_core.rfdesign import process_geometry
from metaclaw_core.rfdesign import native_ticket
from metaclaw_core.rfdesign import whitebox
from metaclaw_core.rfdesign import extraction_evidence
from metaclaw_core.rfdesign import process_evidence
from metaclaw_core.rfdesign.beam import BEAM_SCHEMA, SEARCH_SCHEMA
try:
    from .rfic_service import RficService, RficNotFoundError, utc_now, TERMINAL
except ImportError:
    from rfic_service import RficService, RficNotFoundError, utc_now, TERMINAL

DOCUMENT_LIMIT = 16 * 1024 * 1024
KEY = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}\Z')
DESIGNS = ('design_monolithic_on_die', 'design_single_die_aip')
LEARNING_LAYOUT_ASSET = Path(__file__).resolve().parents[1] / 'metaclaw_solvers/rfic_amplifier/assets/SG13G2.xml'


def _closed(value, keys):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise ValueError('Expected fields: ' + ', '.join(sorted(keys)))
    return value


class RficArrayService(RficService):
    WORKER_MODULE = 'simulation.rfic_array_worker'
    WORKER_TIMEOUT = 45

    def __init__(self, root, *, admission_guard=nullcontext):
        root = Path(root).resolve()
        root.mkdir(parents=True, exist_ok=True)
        # Reuse the existing crash-released OS lock: two runtime processes must
        # not reconcile/admit against the same unreserved ticket remainder.
        with RunLock(root):
            super().__init__(root, admission_guard=admission_guard)
            self.documents = self.root / 'projects.yaml'
            if not self.documents.exists():
                yaml_io.write_yaml(self.documents, {'owners': {}}, max_bytes=DOCUMENT_LIMIT)

    def _data(self):
        return yaml_io.read_yaml(self.documents, max_bytes=DOCUMENT_LIMIT)

    def _save(self, data):
        yaml_io.write_yaml(self.documents, data, overwrite=True, max_bytes=DOCUMENT_LIMIT)

    @contextmanager
    def _document_lock(self):
        """Reentrant per-service guard backed by one cross-process writer lock."""
        with self.lock:
            if getattr(self, '_document_lock_held', False):
                yield
                return
            with RunLock(self.root):
                self._document_lock_held = True
                try:
                    yield
                finally:
                    self._document_lock_held = False

    def _initialize(self, owner):
        if not isinstance(owner, str) or not KEY.fullmatch(owner):
            raise ValueError('Invalid runtime owner')
        with self._document_lock():
            data = self._data()
            if owner not in data['owners']:
                designs = {}
                for architecture in ('monolithic_on_die', 'single_die_aip'):
                    project = rfdesign.create_project(architecture=architecture)
                    designs[project['design_id']] = {'current': project, 'revisions': {'rev_0001': project}}
                data['owners'][owner] = {'designs': designs, 'exports': {}, 'submissions': {}}
                self._save(data)

    def _design(self, data, owner, design_id):
        try:
            return data['owners'][owner]['designs'][design_id]
        except (KeyError, TypeError):
            raise RficNotFoundError('Unknown array design') from None

    def readiness(self, owner):
        self._initialize(owner)
        data = self._data()
        try:
            self._geometry_engine()
            geometry = {'ready': True, 'evidence_domain': 'generated_process_geometry',
                        'qualification': 'candidate_geometry_only'}
        except (ValueError,RuntimeError,OSError) as exc:
            geometry = {'ready': False, 'reason': str(exc)}
        try:
            self._learning_engine()
            learning = {'ready': True, 'scope': 'Selected CMIM capacitor geometry only',
                        'native_status': 'NOT_EXECUTED', 'physical_qualified': False}
        except (ValueError, RuntimeError, OSError) as exc:
            learning = {'ready': False, 'reason': str(exc), 'physical_qualified': False}
        try:
            self._learning_evaluation_engine()
            learning_evaluation = {'ready': True, 'authorization': 'Existing campaign checked at dispatch',
                'kinds': ['native_extraction','device_circuit'], 'physical_qualified': False}
        except (ValueError, RuntimeError, OSError) as exc:
            learning_evaluation = {'ready': False, 'reason': str(exc), 'physical_qualified': False}
        try:
            self._process_extraction_policy(self._process_extraction_engine())
            process_extraction={'ready':True,'scope':'Native extraction of a prepared phase repair only',
                'physical_qualified':False}
        except (ValueError,RuntimeError,OSError) as exc:
            process_extraction={'ready':False,'reason':str(exc),'physical_qualified':False}
        try:
            ticket = self._native_ticket()
            native_ticket.validate(ticket)
            # Readiness proves room for the smallest admitted campaign; the
            # exact requested amount is reserved only by submission.
            native_ticket.reserve(ticket,
                [stored.job.get('native_reservation') for stored in self.store.recover()],
                ticket['design_ids'][0], {'wall_seconds':240, 'max_native_attempts':1})
            native = {'ready': True, 'evidence_domain': 'device_circuit',
                      'scope': 'Server-owned ticket required; each dispatch reserves aggregate resources'}
        except (ValueError, RuntimeError, OSError) as exc:
            native = {'ready': False, 'evidence_domain': 'device_circuit', 'reason': str(exc)}
        if (self.root/'learning-evaluation-worker.yaml').exists():
            try:
                engine=self._learning_evaluation_engine()
                policy=self._completion_execution_policy(engine)
                native={'ready':True,'evidence_domain':'device_circuit',
                    'scope':'Existing completion campaign; full authority and unresolved-worker checks at dispatch',
                    'execution_policy':policy,
                    'physical_qualified':False}
            except (ValueError,RuntimeError,OSError) as exc:
                native={'ready':False,'evidence_domain':'device_circuit','reason':str(exc)}
        return {'schema': 'metahz.rfic-array-readiness/1', 'ready': True,
                'edit_operations': list(DESIGN_OPS),
                'designs': [{'design_id': p['current']['design_id'],
                             'architecture': p['current']['architecture'],
                             'current_revision_id': p['current']['revision']['design_revision_id']}
                            for p in data['owners'][owner]['designs'].values()],
                'capabilities': {'edit': {'ready': True}, 'evaluate_word': {'ready': True},
                                 'find_word': {'ready': True}, 'cancel': {'ready': True}, 'beam_evaluate': {'ready': True},
                                 'beam_search': {'ready': True}, 'export': {'ready': True},
                                 'ado': {'ready': False, 'reason': 'Whole-transmitter physical optimization requires the connected extracted model.'},
                                 'component_campaign': native,
                                 'process_geometry': geometry,
                                 'process_extraction': process_extraction,
                                 'learning_physical': learning,
                                 'learning_filter': dict(learning, scope='Whole series-L / shunt-C / series-L process geometry only'),
                                 'learning_evaluation': learning_evaluation,
                                 'analytical_array_factor': {'available': True, 'ready': True, 'evidence_domain': 'analytical'},
                                 'integrated_cosim': {'available': False, 'reason': 'Actual switch, amplifier and finite-array extracted models are not yet assembled.'}},
                'operating_models': [{'id': 'analytical_array_factor', 'ready': True,
                    'evidence_domain': 'analytical', 'label': 'Ideal analytical array factor'}],
                'limitations': ['Device and antenna extraction are not assembled into a physical array response.'],
                'physical_rf_qualified': False}

    def _native_ticket(self):
        path = self.root / 'native-ticket.yaml'
        if not path.is_file() or path.is_symlink():
            raise native_ticket.TicketBlocked('No server-owned native ticket; solver dispatch is disabled. Existing results remain readable.')
        return yaml_io.read_yaml(path, max_bytes=16384)

    def design(self, design_id, owner, revision_id=None):
        self._initialize(owner)
        with self.lock:
            record = self._design(self._data(), owner, design_id)
            project = record['current'] if revision_id is None else record['revisions'].get(revision_id)
            if project is None:
                raise RficNotFoundError('Unknown array revision')
            return {'project': deepcopy(project), 'physical_model': rfdesign.generate_physical(project),
                    'history': deepcopy(record['current']['history'])}

    def transact(self, design_id, request, owner):
        with self.admission_guard(), self._document_lock():
            self._initialize(owner)
            data = self._data()
            record = self._design(data, owner, design_id)
            for operation in request.get('operations', []):
                if isinstance(operation, dict) and operation.get('op') == 'bind_process_geometry':
                    binding=operation.get('binding',{})
                    artifact=self._geometry_by_artifact(binding.get('artifact_id'),owner)
                    process_geometry.validate_projection(artifact,binding=binding)
                    source_id=binding['artifact_id'].removeprefix('process_')
                    captured=yaml_io.read_yaml(self.root/source_id/'request.yaml',max_bytes=DOCUMENT_LIMIT)['project']
                    if binding['source_input']!=process_geometry.source_input(captured):
                        raise ValueError('Process binding input differs from the owned geometry job')
            result = rfdesign.apply_transaction(record['current'], request)
            if result['status'] in {'applied', 'replayed'}:
                project = result['project']
                physical = rfdesign.generate_physical(project)
                record['current'] = project
                # A phase-word edit changes operating state, not the immutable
                # design snapshot. Jobs save their complete state separately.
                record['revisions'].setdefault(project['revision']['design_revision_id'], project)
                self._save(data)
                result['physical_model'] = physical
            return result

    @staticmethod
    def _public(job):
        state = ('cancelling' if job.get('cancel_requested') and job['status'] not in TERMINAL
                 else {'success': 'succeeded', 'error': 'failed'}.get(job['status'], job['status']))
        return {'job_id': job['id'], 'run_id': job['id'], 'state': state, 'status': state,
                'operation': job.get('job_kind','beam'),
                'result_ids': ['result_'+job['id']] if state=='succeeded' and job.get('job_kind','beam') in {'beam','learning_physical','learning_filter','learning_evaluation','process_extraction'} else [],
                **{k: job.get(k) for k in ('design_id', 'design_revision_id', 'job_kind', 'component_id', 'created_at', 'updated_at', 'error', 'execution')}}

    def _finalize_manifest(self, job):
        # Existing base restart reconciliation calls this before subclass init.
        if job['status'] in TERMINAL:
            path = self.root / job['id'] / 'run.yaml'
            if path.parent.is_dir():
                yaml_io.write_yaml(path, self._public(job), overwrite=path.exists())

    def submit_beam(self, design_id, request, owner):
        _closed(request, {'revision_id', 'phase_bits', 'word', 'mode', 'operating_model', 'request', 'locked_bits', 'idempotency_key'})
        if request['operating_model'] != 'analytical_array_factor':
            raise ValueError('Requested physical operating model is not available; no analytical fallback was made.')
        if request['mode'] not in {'evaluate_word', 'find_word'} or request['locked_bits'] != {}:
            raise ValueError('Unsupported beam mode or locked-bit constraints')
        key = request['idempotency_key']
        if not isinstance(key, str) or not KEY.fullmatch(key):
            raise ValueError('Invalid idempotency key')
        bits = request['phase_bits']
        if not isinstance(bits, list) or len(bits) != 16 or any(type(b) is not int or b not in (0, 1) for b in bits):
            raise ValueError('Exactly sixteen integer phase bits are required')
        if type(request['word']) is not int or request['word'] != sum(b << i for i, b in enumerate(bits)):
            raise ValueError('Logical word and phase bits disagree')
        _closed(request['request'], {'theta_rad', 'phi_rad', 'frequency_hz'})
        for name, value in request['request'].items():
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f'{name} must be a finite number')
        if not 0 <= request['request']['theta_rad'] <= math.pi or request['request']['frequency_hz'] <= 0:
            raise ValueError('Beam direction or frequency is outside its domain')
        return self._submit_job(design_id, request, owner, 'beam')

    def submit_component_campaign(self, design_id, request, owner):
        _closed(request, {'revision_id', 'idempotency_key', 'campaign'})
        campaign = request['campaign']
        _closed(campaign, {'schema', 'campaign_id', 'component_id', 'frequencies_hz', 'variable_steps',
                          'initial_step', 'objective', 'constraints', 'budget'})
        if not re.fullmatch(r'(pa|pc)_ch_(0[0-9]|1[0-5])', str(campaign['component_id'])):
            raise ValueError('Select one amplifier or phase-cell instance')
        budget = campaign['budget']
        _closed(budget, {'max_candidates', 'max_native_attempts', 'wall_seconds'})
        completion=(self.root/'learning-evaluation-worker.yaml').exists()
        if completion:self._learning_evaluation_engine()
        for name, maximum in (('max_candidates', 8), ('max_native_attempts', 16), ('wall_seconds', 600)):
            if type(budget[name]) is not int or budget[name]<1 or not completion and budget[name]>maximum:
                raise ValueError(f'{name} requires an integer in 1..{maximum}')
        if not completion and budget['wall_seconds'] < 240:
            raise ValueError('The native adapter requires at least a 240 second campaign allocation')
        return self._submit_job(design_id, request, owner, 'component_campaign')

    def _geometry_engine(self, *, require_amplifier_assets=True):
        path=self.root/'geometry-worker.yaml'
        if not path.is_file():
            raise RuntimeError('Process geometry requires an explicitly configured geometry-worker.yaml Python/PDK engine')
        config=yaml_io.read_yaml(path)
        _closed(config,{'python_executable','python_paths','pdk_source'})
        if not isinstance(config['python_paths'],list) or not 1<=len(config['python_paths'])<=4:
            raise ValueError('Geometry engine requires bounded dependency paths')
        for value in [config['python_executable'],config['pdk_source'],*config['python_paths']]:
            if not isinstance(value,str) or not Path(value).is_absolute() or not Path(value).exists():
                raise RuntimeError('A configured process-geometry dependency is unavailable')
        assets=Path(__file__).resolve().parents[1]/'metaclaw_solvers/rfic_amplifier/assets'
        for name in (('SG13G2.xml','gds/50_ghz_mpa_core.gds') if require_amplifier_assets else ()):
            if not (assets/name).is_file():
                raise RuntimeError('Process geometry source asset is missing: '+name)
        return config

    def submit_process_geometry(self,design_id,request,owner):
        _closed(request,{'revision_id','component_ids','z_translation_m','idempotency_key'}|({'repair'} if isinstance(request,dict) and 'repair' in request else set()))
        ids=request['component_ids']
        if (not isinstance(ids,list) or not 1<=len(ids)<=32 or len(set(ids))!=len(ids)
                or any(not isinstance(cid,str) or not re.fullmatch(r'(pa|pc)_ch_(0[0-9]|1[0-5])',cid) for cid in ids)):
            raise ValueError('Select unique canonical amplifier/phase components')
        z=request['z_translation_m']
        if type(z) not in (int,float) or not math.isfinite(z) or abs(z)>.01:
            raise ValueError('Explicit finite display alignment within 10 mm is required')
        self._geometry_engine()
        if 'repair' in request:
            selector=request['repair'];_closed(selector,{'source_id','operation'})
            if ids!=['pc_ch_00'] or selector['operation'] not in ('return_join','input_bus','output_bus','selector_input_pair','selector_output_pair','selector_stem','selector_complement'):
                raise ValueError('Select one phase and an admitted repair operation')
            sources=self._repair_sources(design_id,owner)
            matches=[s for s in sources['sources'] if s['source_id']==selector['source_id']]
            if len(matches)!=1 or not matches[0]['current'] or matches[0]['next_operation']!=selector['operation']:
                raise ValueError('Registered current campaign repair source is unavailable or wrong-stage')
        return self._submit_job(design_id,request,owner,'process_geometry')

    def _repair_sources(self,design_id,owner):
        project=self.design(design_id,owner)['project'];result={'availability':'unavailable','reason':'CAMPAIGN_NOT_CONFIGURED','sources':[]}
        if not (self.root/'learning-evaluation-worker.yaml').is_file():return result
        from metaclaw_core.ado.campaign import CampaignLedger
        try:
            config=self._learning_evaluation_engine();ledger=CampaignLedger(config['campaign_ledger'])
        except (OSError,ValueError,RuntimeError) as error:
            return dict(result,reason='CAMPAIGN_DEPENDENCY_UNAVAILABLE',diagnostic=str(error))
        binding=dict(project_id=project['project_id'],design_id=project['design_id'],design_revision_id=project['revision']['design_revision_id'],architecture=project['architecture'])
        for row in ledger.store.list('phase_repair_source'):
            events=ledger.store.events(row['id'])
            if (row.get('schema')!='metahz.phase-repair-source/1' or row.get('revision')!=1
                    or row.get('authority_ref')!=config['authority_ref'] or len(events)!=1
                    or events[0]['operation']!='register_phase_repair_source' or events[0]['state']!=row):
                raise ValueError('Immutable campaign repair source journal differs')
            result['sources'].append({'source_id':row['id'],'source_artifact_id':row['geometry_artifact_id'],
                'source_binding':row['source_binding'],'stage':row['stage'],
                'next_operation':{'delay_branch':'return_join','return_join':'input_bus','input_bus':'output_bus','output_bus':'selector_input_pair',
                    'selector_input_pair':'selector_output_pair','selector_output_pair':'selector_stem','selector_stem':'selector_complement'}.get(row['stage']),
                'current':row['source_binding']==binding and row.get('source_input')==process_geometry.source_input(project),
                'readiness':'requires_native_source_revalidation','physical_qualified':False})
        result.update(availability='registered' if result['sources'] else 'unavailable',reason='REGISTERED_REFERENCES_ONLY' if result['sources'] else 'NO_REGISTERED_PHASE_SOURCE')
        return result

    def _learning_engine(self):
        geometry = self._geometry_engine(require_amplifier_assets=False)
        if not LEARNING_LAYOUT_ASSET.is_file() or LEARNING_LAYOUT_ASSET.is_symlink():
            raise RuntimeError('Learning geometry requires the packaged SG13G2.xml layout asset')
        path = self.root / 'learning-worker.yaml'
        if not path.is_file() or path.is_symlink():
            raise RuntimeError('Learning physical generation requires server-owned learning-worker.yaml')
        config = yaml_io.read_yaml(path, max_bytes=8192)
        _closed(config, {'node_executable', 'canonical_cli'})
        for value in config.values():
            if (not isinstance(value, str) or not Path(value).is_absolute()
                    or not Path(value).is_file() or Path(value).is_symlink()):
                raise RuntimeError('Configured Learning canonical runtime is unavailable')
        return dict(config, geometry_engine=geometry)

    def submit_learning_physical(self, design_id, request, owner):
        _closed(request, {'revision_id', 'idempotency_key', 'seed', 'component_id'})
        seed = request['seed']
        if (not isinstance(seed, dict) or seed.get('schema') != 'metahz.learning-physical-seed/1'
                or seed.get('physical_qualified') is not False):
            raise ValueError('Unqualified canonical Learning physical seed required')
        if not isinstance(request['component_id'], str) or not KEY.fullmatch(request['component_id']):
            raise ValueError('Canonical selected target component identity required')
        rfdesign.dumps(seed)
        self._learning_engine()
        return self._submit_job(design_id, request, owner, 'learning_physical')

    def _completion_execution_policy(self,engine):
        """Read the applicable persisted successor; configuration alone is not proof."""
        from metaclaw_core.ado.campaign import CampaignLedger
        from metaclaw_solvers.rfic_array.component_execution import policy
        root=Path(engine['campaign_ledger'])
        if not (root/'ado.sqlite3').is_file():raise ValueError('Existing completion ledger required')
        return policy(CampaignLedger(root),engine['authority_ref'])

    def submit_learning_filter(self, design_id, request, owner):
        _closed(request, {'revision_id', 'idempotency_key', 'seed'})
        seed = request['seed']
        if (not isinstance(seed, dict) or seed.get('schema') != 'metahz.learning-physical-seed/1'
                or seed.get('physical_qualified') is not False or seed.get('process_binding') is not None):
            raise ValueError('Unqualified canonical Learning filter seed required')
        rfdesign.dumps(seed)
        self._learning_engine()
        return self._submit_job(design_id, request, owner, 'learning_filter')

    def _learning_evaluation_engine(self):
        path=self.root/'learning-evaluation-worker.yaml'
        if not path.is_file() or path.is_symlink():
            raise RuntimeError('Learning evaluation requires server-owned learning-evaluation-worker.yaml')
        config=yaml_io.read_yaml(path,max_bytes=8192)
        _closed(config, {'campaign_ledger','authority_ref','extraction_profile_job',
                         'circuit_model_root','ngspice_executable'})
        if not isinstance(config['authority_ref'],str) or not KEY.fullmatch(config['authority_ref']):
            raise ValueError('Explicit existing campaign authority reference required')
        for key,member in (('campaign_ledger','ado.sqlite3'),('extraction_profile_job','extraction-plan.yaml')):
            value=config[key]
            if (not isinstance(value,str) or not Path(value).is_absolute() or Path(value).is_symlink()
                    or not (Path(value)/member).is_file()):
                raise RuntimeError('Configured existing Learning evaluation dependency unavailable: '+key)
        for key,member in (('circuit_model_root','ngspice/cornerCAP.lib'),('ngspice_executable',None)):
            value=config[key]
            if (not isinstance(value,str) or not Path(value).is_absolute() or Path(value).is_symlink()
                    or not ((Path(value)/member).is_file() if member else Path(value).is_file())):
                raise RuntimeError('Configured Learning circuit dependency unavailable: '+key)
        return dict(config,geometry_engine=self._geometry_engine(require_amplifier_assets=False))

    def submit_learning_evaluation(self,design_id,geometry_job_id,request,owner):
        _closed(request, {'evaluation_kind','idempotency_key'})
        if request['evaluation_kind'] not in ('native_extraction','device_circuit'):
            raise ValueError('Unsupported Learning component evaluation kind')
        with self._document_lock():
            source=self._owned(geometry_job_id,owner).job
            if (source.get('job_kind')!='learning_physical' or source['design_id']!=design_id
                    or source['status']!='success'):
                raise RficNotFoundError('A successful owned Learning geometry job is required')
            report=self.result(geometry_job_id,owner)
            self._learning_evaluation_engine()
            captured=yaml_io.read_yaml(self.root/geometry_job_id/'request.yaml',max_bytes=DOCUMENT_LIMIT)['project']
            submission=dict(request,revision_id=source['design_revision_id'],
                source_geometry_job_id=geometry_job_id,source_artifact_id=report['artifact_id'],
                component_id=source['component_id'])
            return self._submit_job(design_id,submission,owner,'learning_evaluation',captured_project=captured)

    def _process_extraction_engine(self):
        """Extraction uses no circuit executable or model library."""
        path=self.root/'learning-evaluation-worker.yaml'
        if not path.is_file() or path.is_symlink():raise RuntimeError('Existing campaign configuration required')
        config=yaml_io.read_yaml(path,max_bytes=8192)
        required={'campaign_ledger','authority_ref','extraction_profile_job'}
        if not isinstance(config,dict) or not required<=set(config) or set(config)-required-{'circuit_model_root','ngspice_executable'}:
            raise ValueError('Closed existing extraction campaign configuration required')
        if not isinstance(config['authority_ref'],str) or not KEY.fullmatch(config['authority_ref']):
            raise ValueError('Existing campaign authority reference required')
        for key,member in (('campaign_ledger','ado.sqlite3'),('extraction_profile_job','extraction-plan.yaml')):
            value=config[key]
            if not isinstance(value,str) or not Path(value).is_absolute() or Path(value).is_symlink() or not (Path(value)/member).is_file():
                raise RuntimeError('Configured extraction dependency unavailable: '+key)
        return {k:config[k] for k in required}|{'geometry_engine':self._geometry_engine(require_amplifier_assets=False)}

    def _process_extraction_policy(self,engine):
        from metaclaw_core.ado.campaign import CampaignLedger
        policy=CampaignLedger(engine['campaign_ledger']).effective_execution_policy()
        if (policy.get('policy_id') is None or 'static_device_extraction' not in policy.get('scope',{}).get('families',[])
                or policy.get('limits',{}).get('per_job_seconds')!={'mode':'unbounded'}
                or policy.get('authority_snapshot',{}).get('base_authority_ref')!=engine['authority_ref']):
            raise ValueError('Persisted completion policy for original native extraction authority required')
        return policy

    def _process_extraction_source(self,design_id,source_id,owner,revision_id,*,require_current=True):
        if not isinstance(source_id,str) or not re.fullmatch(r'[0-9a-f]{12}',source_id):
            raise ValueError('Exact owned source geometry job ID required')
        source=self._owned(source_id,owner).job
        if (source.get('job_kind')!='process_geometry' or source.get('design_id')!=design_id
                or source.get('status')!='success'):
            raise RficNotFoundError('A successful owned repair geometry job is required')
        tree=source.get('execution',{}).get('process_tree',{})
        if (source.get('execution',{}).get('worker_completion_status')!='stopped'
                or tree.get('scope')!='windows_job_including_descendants'
                or any(type(tree.get(k)) is not int or tree[k]!=0 for k in
                       ('active_processes','root_exit_code','terminated_by_limit'))):
            raise ValueError('Source geometry worker completion is not established')
        source_root=self.root/source_id
        captured=yaml_io.read_yaml(source_root/'request.yaml',max_bytes=DOCUMENT_LIMIT)['project']
        if captured['revision']['design_revision_id']!=revision_id or source['design_revision_id']!=revision_id:
            raise ValueError('Extraction revision differs from captured geometry')
        if require_current and self.design(design_id,owner)['project']!=captured:
            raise ValueError('Prepared geometry is stale for the current design; no extraction was admitted')
        report=self.result(source_id,owner)
        repair=report.get('repair',{})
        if (repair.get('status')!='prepared_unverified' or repair.get('native_execution')!='not_dispatched'
                or repair.get('adopted') is not False or report.get('component_ids')!=['pc_ch_00']):
            raise ValueError('Owned prepared phase repair required; ordinary geometry is not an extraction plan')
        geometry=self._process_geometry_root(source_id)
        preparation=yaml_io.read_yaml(source_root/'repair-preparation.yaml',max_bytes=DOCUMENT_LIMIT)
        if (preparation.get('schema')!='metahz.phase-repair-preparation/1'
                or preparation.get('status')!='prepared_unverified'
                or preparation.get('native_execution')!='not_dispatched'
                or preparation.get('candidate_artifact_id')!=report['artifact_id']
                or preparation.get('source_id')!=repair.get('source_id')
                or preparation.get('operation')!=repair.get('operation')
                or preparation.get('conductor_open') is not False
                or preparation.get('geometry_root')!=str(geometry)):
            raise ValueError('Prepared native source differs from immutable geometry result')
        # Prepared plans are outside the immutable geometry and remain source
        # artifacts, never client-selected paths or writable geometry children.
        for key,folder,member in (('prepared_extraction','native-prepared','extraction-plan.yaml'),
                                  ('prepared_process_rules','rules-prepared','process-rule-plan.yaml')):
            path=geometry.parent/folder
            if preparation.get(key)!=str(path) or path.is_symlink() or not (path/member).is_file():
                raise ValueError('Original prepared repair dependency is unavailable: '+key)
        raw_output=yaml_io.read_yaml(source_root/'result.yaml',max_bytes=DOCUMENT_LIMIT)
        if raw_output.get('result')!=report:raise ValueError('Source geometry result envelope changed')
        return {'project':captured,'source_result':raw_output,'source_preparation':preparation,
            'source_runtime_root':str(source_root),'source_geometry_root':str(geometry)}

    def submit_process_extraction(self,design_id,request,owner):
        keys={'source_geometry_job_id','revision_id','idempotency_key'}
        _closed(request,keys | ({'retry'} if isinstance(request,dict) and 'retry' in request else set()))
        if 'retry' in request:
            retry=_closed(request['retry'],{'job_id','diagnosis','change_description'})
            if not isinstance(retry['job_id'],str) or not re.fullmatch(r'[0-9a-f]{12}',retry['job_id']):
                raise ValueError('Exact failed extraction job ID required for retry')
            for field in ('diagnosis','change_description'):
                value=retry[field]
                if not isinstance(value,str) or not 1<=len(value)<=2000 or value!=value.strip():
                    raise ValueError('Retry '+field+' must be nonempty trimmed text of at most 2000 characters')
        self._process_extraction_policy(self._process_extraction_engine())
        # Atomic source/currentness and duplicate checks happen under the same
        # cross-process admission lock as durable job creation below.
        return self._submit_job(design_id,request,owner,'process_extraction')

    def _submit_job(self, design_id, request, owner, kind, *, captured_project=None, campaign_owner_run_id=None):
        key = request['idempotency_key']
        if not isinstance(key, str) or not KEY.fullmatch(key):
            raise ValueError('Invalid idempotency key')
        with self.admission_guard(), self._document_lock():
            self._initialize(owner)
            data = self._data()
            submissions = data['owners'][owner]['submissions']
            # SQLite is authoritative even after a crash between job admission
            # and the optional project-level submission index update.
            durable_jobs = self.store.recover()
            for stored in durable_jobs:
                if stored.owner_id == owner and stored.job.get('idempotency_key') == key:
                    if (stored.job.get('submission') != request or stored.job.get('design_id') != design_id
                            or stored.job.get('job_kind', 'beam') != kind):
                        raise ValueError('Idempotency key reused for a different request')
                    return self._public(stored.job)
            if key in submissions:
                prior = submissions[key]
                if prior['request'] != request or prior['design_id'] != design_id:
                    raise ValueError('Idempotency key reused for a different request')
                return self.status(prior['job_id'], owner)
            project = captured_project or self.design(design_id, owner, request['revision_id'])['project']
            if any(stored.job.get('execution', {}).get('worker_completion_status') == 'unknown'
                   for stored in durable_jobs):
                raise RuntimeError('Owned worker cleanup is unconfirmed; resolve the retained job before another dispatch.')
            if self.active or any(stored.job['status'] not in TERMINAL for stored in durable_jobs):
                raise RuntimeError('An array job is already active; wait or cancel it.')
            extraction_source=None
            if kind=='process_extraction':
                predecessors=[stored.job for stored in durable_jobs if stored.owner_id==owner
                    and stored.job.get('design_id')==design_id and stored.job.get('job_kind')==kind
                    and stored.job.get('submission',{}).get('source_geometry_job_id')==request['source_geometry_job_id']]
                if predecessors:
                    if 'retry' not in request:
                        raise ValueError('This source geometry already has an extraction job; a diagnosed retry of its stopped failure is required')
                    self._validate_extraction_retry(predecessors,request['retry']['job_id'])
                elif 'retry' in request:
                    raise ValueError('Retry predecessor is not an owned extraction of this source')
                extraction_source=self._process_extraction_source(design_id,request['source_geometry_job_id'],owner,request['revision_id'])
                if extraction_source['project']!=project:raise ValueError('Captured extraction project changed')
            reservation = None
            completion_engine=None
            if kind=='component_campaign':
                if campaign_owner_run_id is not None:
                    original=yaml_io.read_yaml(self.root/campaign_owner_run_id/'request.yaml',max_bytes=DOCUMENT_LIMIT)
                    completion_engine=original.get('completion_engine')
                elif (self.root/'learning-evaluation-worker.yaml').exists():
                    engine=self._learning_evaluation_engine()
                    completion_engine={k:engine[k] for k in ('campaign_ledger','authority_ref')}
            if kind == 'component_campaign' and completion_engine is None:
                reservation = native_ticket.reserve(self._native_ticket(),
                    [stored.job.get('native_reservation') for stored in durable_jobs],
                    design_id, request['campaign']['budget'])
            run_id, stamp = uuid.uuid4().hex[:12], utc_now()
            directory = self.root / run_id
            directory.mkdir()
            payload = {'job_id': run_id, 'project': project}
            if kind == 'beam':
                beam = {'frequency_hz': request['request']['frequency_hz'],
                        'target': {k: request['request'][k] for k in ('theta_rad', 'phi_rad')},
                        'grid': {'theta_count': 91, 'phi_count': 72}}
                if request['mode'] != 'find_word':
                    beam['phase_bits'] = request['phase_bits']
                payload.update(mode=request['mode'], beam=beam)
            elif kind == 'component_campaign':
                payload['campaign'] = request['campaign']
                payload['native_reservation'] = reservation
                if completion_engine is not None:payload['completion_engine']=completion_engine
                if campaign_owner_run_id is not None:
                    payload['campaign_owner_run_id'] = campaign_owner_run_id
            elif kind == 'learning_physical':
                payload['learning'] = {k: request[k] for k in ('seed', 'component_id')}
                payload['learning_engine'] = self._learning_engine()
            elif kind == 'learning_filter':
                payload['learning_filter'] = {'seed': request['seed'], 'component_id': 'filter_lp3'}
                payload['learning_engine'] = self._learning_engine()
            elif kind == 'learning_evaluation':
                source_id=request['source_geometry_job_id']
                payload['evaluation']={k:request[k] for k in
                    ('evaluation_kind','source_geometry_job_id','source_artifact_id','component_id')}
                payload['evaluation']['source_component_root']=str(self.root/source_id/'physical')
                payload['evaluation']['source_result']=self.result(source_id,owner)
                payload['evaluation_engine']=self._learning_evaluation_engine()
            elif kind=='process_extraction':
                payload['extraction']={k:v for k,v in extraction_source.items() if k!='project'}
                payload['extraction'].update(source_geometry_job_id=request['source_geometry_job_id'],
                    source_artifact_id=extraction_source['source_result']['result']['artifact_id'],component_id='pc_ch_00')
                payload['extraction_engine']=self._process_extraction_engine()
            else:
                payload['geometry']={k:request[k] for k in ('component_ids','z_translation_m')}
                if 'repair' in request:payload['geometry']['repair']=deepcopy(request['repair'])
                payload['geometry_engine']=self._geometry_engine()
            yaml_io.write_yaml(directory / 'request.yaml', payload, max_bytes=DOCUMENT_LIMIT)
            if kind=='process_geometry' and (self.root/'learning-evaluation-worker.yaml').exists():
                engine=self._learning_evaluation_engine()
                yaml_io.write_yaml(directory/'geometry-execution.yaml',{
                    'campaign_ledger':engine['campaign_ledger'],'authority_ref':engine['authority_ref']})
            job = {'id': run_id, 'status': 'queued', 'design_id': design_id,
                   'design_revision_id': project['revision']['design_revision_id'],
                   'job_kind': kind,
                   'campaign_owner_run_id': campaign_owner_run_id,
                   'component_id': 'pc_ch_00' if kind=='process_extraction' else 'filter_lp3' if kind == 'learning_filter' else request.get('component_id', request.get('campaign', {}).get('component_id')),
                   'idempotency_key': key, 'submission': deepcopy(request),
                   'created_at': stamp, 'updated_at': stamp}
            if reservation is not None:
                job['native_reservation'] = reservation
            self.store.create(job, owner)
            self.store.allocate_queue_sequence(run_id, owner, max_pending=1)
            submissions[key] = {'request': deepcopy(request), 'design_id': design_id, 'job_id': run_id}
            self._save(data)
            self.active.add(run_id)
            threading.Thread(target=self._run, args=(run_id, owner), daemon=True, name=f'rfic-array-{run_id}').start()
            return self._public(job)

    def _campaign_directory(self, job):
        root_id = job.get('campaign_owner_run_id') or job['id']
        if not re.fullmatch(r'[0-9a-f]{12}', root_id):
            raise ValueError('Invalid retained campaign owner')
        pointer=self.root / root_id / 'campaign-location.yaml'
        if pointer.is_file():
            location=yaml_io.read_yaml(pointer,max_bytes=8192)
            original=yaml_io.read_yaml(self.root / root_id / 'request.yaml',max_bytes=DOCUMENT_LIMIT)
            engine=original.get('completion_engine',{})
            target=Path(location.get('campaign_directory',''))
            if (location.get('schema')!='metahz.runtime-component-campaign-location/1'
                    or location.get('owner_run_id')!=root_id or target.name!='campaign'
                    or target.parent.name!=root_id or not target.is_absolute() or target.is_symlink()
                    or location.get('ledger_root')!=str(Path(engine.get('campaign_ledger','')).resolve())
                    or location.get('authority_ref')!=engine.get('authority_ref')):
                raise ValueError('Invalid original component campaign location')
            return target
        return self.root / root_id / 'campaign'

    def resume_component_campaign(self, run_id, request, owner):
        _closed(request, {'idempotency_key'})
        with self.admission_guard(), self.lock:
            job = self._owned(run_id, owner).job
            if job.get('job_kind') != 'component_campaign' or job['status'] not in TERMINAL:
                raise RuntimeError('Only a stopped component campaign can resume')
            root = self._campaign_directory(job)
            if self.active:
                raise RuntimeError('Wait for the active array job to stop before resuming')
            report = yaml_io.read_yaml(root / 'campaign.yaml', max_bytes=DOCUMENT_LIMIT)
            if report['status'] not in ('paused', 'cancelled', 'blocked_interrupted', 'running', 'ready'):
                raise RuntimeError('This campaign has converged or exhausted its original allocation')
            original = yaml_io.read_yaml(self.root / run_id / 'request.yaml', max_bytes=DOCUMENT_LIMIT)
            submission = dict(job['submission'], idempotency_key=request['idempotency_key'])
            return self._submit_job(job['design_id'], submission, owner, 'component_campaign',
                captured_project=original['project'], campaign_owner_run_id=root.parent.name)

    def cancel(self, run_id, owner):
        with self.lock:
            record = self._owned(run_id, owner)
            if record.job['status'] in TERMINAL:
                return self._public(record.job)
            (self.root / run_id / 'cancel.requested').write_text(utc_now(), encoding='utf-8')
            job = dict(record.job, cancel_requested=True, updated_at=utc_now())
            self.store.save(job, owner, lease_owner=record.lease_owner)
            return self._public(job)

    def _run(self, run_id, owner):
        directory = self.root / run_id
        execution = None
        execution_started = None
        code = None
        try:
            with self.lock:
                if self.store.claim(run_id, self.worker_id, os.getpid()) is None:
                    return
                record = self._owned(run_id, owner)
                submitted = record.job
                if submitted.get('cancel_requested') or (directory / 'cancel.requested').exists():
                    job = dict(submitted, status='cancelled', updated_at=utc_now())
                    self.store.save(job, owner, lease_owner=self.worker_id, expected_version=record.version)
                    self._finalize_manifest(job)
                    return
                campaign = submitted.get('job_kind') == 'component_campaign'
                captured_campaign=yaml_io.read_yaml(directory/'request.yaml',max_bytes=DOCUMENT_LIMIT) if campaign else {}
                completion_campaign=campaign and 'completion_engine' in captured_campaign
                geometry = submitted.get('job_kind') == 'process_geometry'
                learning = submitted.get('job_kind') in {'learning_physical', 'learning_filter'}
                extraction = submitted.get('job_kind') == 'process_extraction'
                evaluation = submitted.get('job_kind') in ('learning_evaluation','process_extraction')
                if extraction:
                    self._process_extraction_source(submitted['design_id'],submitted['submission']['source_geometry_job_id'],
                        owner,submitted['design_revision_id'])
                    original=yaml_io.read_yaml(directory/'request.yaml',max_bytes=DOCUMENT_LIMIT)
                    if original['extraction_engine']!=self._process_extraction_engine():
                        raise ValueError('Native extraction configuration changed before dispatch')
                    self._process_extraction_policy(original['extraction_engine'])
                completion_geometry=geometry and (directory/'geometry-execution.yaml').is_file()
                module = ('metaclaw_solvers.rfic_array.component_campaign_worker' if campaign else
                          'metaclaw_solvers.rfic_array.process_extraction_execution' if extraction else
                          'simulation.rfic_learning_worker' if completion_geometry else
                          'simulation.rfic_learning_worker' if learning or evaluation else
                          'metaclaw_solvers.rfic_array.process_geometry_worker' if geometry else self.WORKER_MODULE)
                timeout = None if learning or evaluation or completion_geometry or completion_campaign else submitted['submission']['campaign']['budget']['wall_seconds'] + 15 if campaign else 180 if geometry else self.WORKER_TIMEOUT
                if campaign and not completion_campaign:
                    reservation = submitted.get('native_reservation')
                    if not reservation or reservation.get('ticket') != self._native_ticket():
                        raise native_ticket.TicketBlocked('Native authorization changed before launch')
                    timeout = min(timeout, native_ticket.remaining_dispatch_seconds(reservation))
                executable,environment=sys.executable,self._worker_environment()
                if geometry or learning or evaluation:
                    captured = yaml_io.read_yaml(directory/'request.yaml', max_bytes=DOCUMENT_LIMIT)
                    engine = (captured['extraction_engine']['geometry_engine'] if extraction else
                        captured['evaluation_engine']['geometry_engine'] if evaluation else
                        captured['learning_engine']['geometry_engine'] if learning else captured['geometry_engine'])
                    executable=engine['python_executable']
                    environment['PYTHONPATH']=os.pathsep.join([environment['PYTHONPATH'],*engine['python_paths']])
                execution_started = time.monotonic()
                execution = {'started_at':utc_now(), 'requested_module':module,
                             'elapsed_seconds':None, 'exit_code':None, 'result_admitted':False,
                             'clock':'process_monotonic', 'reservation_refund_seconds':0}
                if learning or evaluation or completion_geometry or completion_campaign:
                    execution['execution_policy'] = {'deadline': {'mode': 'unbounded'},
                        'scope': 'process_extraction' if extraction else 'component_campaign' if completion_campaign else 'campaign_process_geometry' if completion_geometry else 'learning_component_evaluation' if evaluation else 'learning_process_geometry_only',
                        'native_rf_dispatch': (evaluation and not extraction) or completion_campaign,
                        'memory_bytes': 2*1024**3, 'cancellation': 'owned_process_tree'}
                    if extraction:execution['execution_policy']['native_extraction_dispatch']=True
                self.store.save(dict(submitted, execution=execution), owner,
                                lease_owner=self.worker_id, expected_version=record.version)
            execution_deadline = None if timeout is None else execution_started + timeout
            with (directory / 'worker.log').open('wb') as log:
                with self._owned_worker(run_id, owner, execution,
                        geometry or learning or evaluation or completion_campaign,
                        [executable, '-B', '-m', module, '--run-dir', str(directory)],
                        env=environment, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                        max_memory_bytes=2*1024**3 if geometry or learning or evaluation or completion_campaign else 4*1024**3) as process:
                    deadline, heartbeat, cancel_seen = execution_deadline, 0, None
                    while process.poll() is None:
                        now = time.monotonic()
                        if now >= heartbeat:
                            if campaign and not completion_campaign:
                                if self._native_ticket() != reservation['ticket']:
                                    raise native_ticket.TicketBlocked('Native ticket was closed or changed during execution')
                                native_ticket.remaining_dispatch_seconds(reservation)
                            if not self.store.heartbeat(run_id, self.worker_id):
                                raise RuntimeError('Job lease ended')
                            heartbeat = now + 5
                        if (directory / 'cancel.requested').exists():
                            cancel_seen = cancel_seen or now
                            if now - cancel_seen >= (5.0 if campaign or evaluation or completion_geometry else 1.0):
                                process.terminate()
                                break
                        if deadline is not None and now > deadline:
                            process.terminate()
                            raise TimeoutError(f'Array worker exceeded its {timeout}second deadline')
                        time.sleep(.025)
                    code = process.wait(timeout=5)
                    if geometry or learning or evaluation or completion_campaign:
                        # The canonical Node process shares this owned tree.
                        # Root exit alone must not publish success while a
                        # validator/generator descendant is still active.
                        while True:
                            tree = process.tree_status()
                            if (tree.get('scope') != 'windows_job_including_descendants'
                                    or type(tree.get('active_processes')) is not int or tree['active_processes'] < 0):
                                raise RuntimeError('Learning worker requires observed owned-tree completion')
                            if tree['active_processes'] == 0:
                                if (process.poll() is None or type(tree.get('root_exit_code')) is not int
                                        or tree['root_exit_code'] != code):
                                    raise RuntimeError('Owned root completion was not observed')
                                execution['worker_completion_status'] = 'stopped'
                                execution['process_tree'] = tree
                                execution['memory'] = process.resource_usage()
                                if tree.get('terminated_by_limit') != 0:
                                    raise RuntimeError('Learning descendant was terminated by a resource limit')
                                break
                            if (directory / 'cancel.requested').exists():
                                process.terminate()
                            if deadline is not None and time.monotonic() >= deadline:
                                raise TimeoutError('Owned descendants exceeded the original worker deadline')
                            if not self.store.heartbeat(run_id, self.worker_id):
                                raise RuntimeError('Job lease ended during descendant cleanup')
                            time.sleep(.025)
            # Native/source validation can be expensive. It must not own the
            # document/UI lock while rereading immutable evidence. Keep the job
            # running and its lease alive until validation and terminal commit.
            with self.lock:
                collection_record = self._owned(run_id, owner)
                if collection_record.job['status'] != 'running' or collection_record.lease_owner != self.worker_id:
                    return
                collect = code == 0 and not collection_record.job.get('cancel_requested')
            if collect:
                self._check_collection_authority(campaign and not completion_campaign, reservation if campaign and not completion_campaign else None,
                                                 execution_deadline)
                with self._collection_lease(run_id):
                    self._read_result(run_id, deepcopy(collection_record.job))
                self._check_collection_authority(campaign and not completion_campaign, reservation if campaign and not completion_campaign else None,
                                                 execution_deadline)
            with self.lock:
                record = self._owned(run_id, owner)
                if record.job['status'] != 'running' or record.lease_owner != self.worker_id:
                    return  # Restart/lease reconciliation owns the durable terminal record.
                job = dict(record.job, updated_at=utc_now())
                if job.get('cancel_requested'):
                    job.update(status='cancelled')
                elif code != 0:
                    detail='Array worker failed; retained worker.log has details.'
                    failed_result=directory/'result.yaml'
                    if (geometry or learning or evaluation) and failed_result.is_file():
                        failed=yaml_io.read_yaml(failed_result,max_bytes=DOCUMENT_LIMIT).get('failure',{})
                        if isinstance(failed,dict) and isinstance(failed.get('message'),str):
                            detail=str(failed.get('type','GeometryError'))+': '+failed['message'][:1200]
                    job.update(status='error', error=detail)
                else:
                    if not collect:
                        raise RuntimeError('Result was not validated for admission')
                    latest = self._owned(run_id, owner)
                    if latest.job['status'] != 'running' or latest.lease_owner != self.worker_id:
                        return
                    record = latest
                    job = dict(latest.job, updated_at=utc_now(), status='cancelled' if
                        latest.job.get('cancel_requested') or (directory / 'cancel.requested').exists()
                        else 'success')
                job['execution'] = dict(execution, ended_at=utc_now(),
                    elapsed_seconds=max(0., time.monotonic()-execution_started), exit_code=code,
                    result_admitted=job['status']=='success')
                self.store.save(job, owner, lease_owner=self.worker_id, expected_version=record.version)
                self._finalize_manifest(job)
        except Exception as exc:
            with self.lock:
                record = self._owned(run_id, owner)
                if record.job['status'] != 'running' or record.lease_owner != self.worker_id:
                    return  # Never rewrite terminal evidence or a replacement worker's state.
                job = dict(record.job, status='cancelled' if record.job.get('cancel_requested') else 'error',
                           error=str(exc), updated_at=utc_now())
                if execution is not None:
                    job['execution'] = dict(execution, ended_at=utc_now(),
                        elapsed_seconds=max(0., time.monotonic()-execution_started), exit_code=code)
                self.store.save(job, owner, lease_owner=self.worker_id, expected_version=record.version)
                self._finalize_manifest(job)
        finally:
            self.active.discard(run_id)

    @contextmanager
    def _collection_lease(self, run_id):
        """Renew the existing worker lease during readback, without a UI lock."""
        if not self.store.heartbeat(run_id,self.worker_id):
            raise RuntimeError('Job lease ended before result collection')
        stop=threading.Event();lost=threading.Event()
        def renew():
            while not stop.wait(5):
                try:
                    if not self.store.heartbeat(run_id,self.worker_id):
                        lost.set();return
                except Exception:
                    lost.set();return
        heartbeat=threading.Thread(target=renew,name='rfic-result-lease-'+run_id,daemon=True)
        heartbeat.start()
        try:
            yield
            if lost.is_set() or not self.store.heartbeat(run_id,self.worker_id):
                raise RuntimeError('Job lease ended during result collection')
        finally:
            stop.set()
            # Event wakeup ends the renewal thread; no elapsed job deadline.
            if heartbeat.ident is not None:heartbeat.join()

    @staticmethod
    def _stop_and_observe(process):
        """Cleanup grace is for termination observation, never a work deadline."""
        termination_error = None
        try:
            process.terminate()
        except Exception as exc:
            termination_error = str(exc)
        end = time.monotonic() + 5.0
        try:
            while True:
                tree = process.tree_status()
                if (tree.get('scope') != 'windows_job_including_descendants'
                        or type(tree.get('active_processes')) is not int or tree['active_processes'] < 0):
                    raise RuntimeError('Invalid owned-tree cleanup observation')
                if (tree['active_processes'] == 0 and process.poll() is not None
                        and type(tree.get('root_exit_code')) is int):
                    return {'state': 'stopped', 'process_tree': tree, 'termination_error': termination_error}
                if time.monotonic() >= end:
                    return {'state': 'unknown', 'process_tree': tree, 'termination_error': termination_error,
                            'error': 'Owned process termination was not observed within cleanup grace'}
                time.sleep(.025)
        except Exception as exc:
            return {'state': 'unknown', 'error': str(exc), 'termination_error': termination_error}

    @contextmanager
    def _owned_worker(self, run_id, owner, execution, track_tree, command, **kwargs):
        with owned_process.popen(command, **kwargs) as process:
            if not track_tree:
                yield process
                return
            execution['worker_completion_status'] = 'unknown'
            try:
                # Persist uncertainty while the actual process still exists, so
                # restart reconciliation cannot turn it into new admission.
                with self.lock:
                    row = self._owned(run_id, owner)
                    self.store.save(dict(row.job, execution=deepcopy(execution)), owner,
                        lease_owner=self.worker_id, expected_version=row.version)
                yield process
                if execution.get('worker_completion_status') != 'stopped':
                    raise RuntimeError('Owned process returned without observed tree completion')
            except BaseException:
                observation = ({'state': 'stopped', 'process_tree': execution['process_tree'],
                                'basis': 'empty_owned_tree_observed_before_error'}
                    if execution.get('worker_completion_status') == 'stopped'
                    else self._stop_and_observe(process))
                execution['cleanup_observation'] = observation
                execution['worker_completion_status'] = observation['state']
                # A collection error after an observed empty tree does not
                # erase that observation.
                raise

    def _check_collection_authority(self, campaign, reservation, execution_deadline):
        """Exit zero cannot bypass the original watchdog or live authorization."""
        if execution_deadline is not None and time.monotonic() >= execution_deadline:
            raise TimeoutError('Array worker collection exceeded its original deadline')
        if campaign:
            if not reservation or self._native_ticket() != reservation['ticket']:
                raise native_ticket.TicketBlocked('Native ticket changed or closed before result admission')
            native_ticket.remaining_dispatch_seconds(reservation)

    def _read_result(self, run_id, job):
        output = yaml_io.read_yaml(self.root / run_id / 'result.yaml', max_bytes=DOCUMENT_LIMIT)
        if any(output.get(k) != v for k, v in {'job_id': run_id, 'design_id': job['design_id'],
                                              'design_revision_id': job['design_revision_id']}.items()):
            raise ValueError('Worker result does not belong to this job revision')
        rfdesign.dumps(output)
        project = yaml_io.read_yaml(self.root / run_id / 'request.yaml', max_bytes=DOCUMENT_LIMIT)['project']
        if job.get('job_kind')=='process_extraction':
            return self._read_process_extraction_result(run_id,job,output['result'])
        if job.get('job_kind') == 'learning_filter':
            stored = self.store.get(run_id)
            canonical = self._design(self._data(), stored.owner_id, job['design_id'])['revisions'].get(job['design_revision_id'])
            if canonical is None or rfdesign.dumps(project) != rfdesign.dumps(canonical):
                raise ValueError('Learning filter captured project differs from its canonical stored revision')
            result = output['result']
            expected = {'project_id': project['project_id'], 'design_id': job['design_id'],
                'design_revision_id': job['design_revision_id'], 'architecture': project['architecture'],
                'job_id': run_id, 'artifact_id': 'learning_filter_' + run_id, 'component_id': 'filter_lp3'}
            if (not isinstance(result, dict) or result.get('schema') != 'metahz.learning-process-filter/1'
                    or result.get('design_binding') != expected or result.get('seed') != job['submission']['seed']
                    or any(result.get(k) is not False for k in
                           ('physical_qualified', 'fabrication_ready', 'electrical_netlist_executable'))
                    or result.get('native_status') != 'NOT_EXECUTED'
                    or result.get('rf_status') != 'BLOCKED_NO_ADMITTED_INDUCTOR_AND_COUPLED_MODEL'
                    or not isinstance(result.get('scene'), dict)):
                raise ValueError('Learning filter result differs from its captured seed or source binding')
            directory = self.root / run_id
            source = directory / 'physical'
            def retained(path):
                if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(directory.resolve()):
                    raise ValueError('Learning filter source bundle is missing or outside its owned job')
                return yaml_io.read_yaml(path, max_bytes=DOCUMENT_LIMIT)
            if source.is_symlink() or not source.is_dir():
                raise ValueError('Learning filter source bundle is missing or redirected')
            captured = retained(directory / 'request.yaml')
            engine = captured['learning_engine']
            if (captured.get('learning_filter') != {'seed': job['submission']['seed'], 'component_id': 'filter_lp3'}
                    or rfdesign.dumps(retained(source/'filter.json')) != rfdesign.dumps(result)
                    or rfdesign.dumps(retained(source/'scene.json')) != rfdesign.dumps(result['scene'])
                    or rfdesign.dumps(retained(source/'seed.json')) != rfdesign.dumps(result['seed'])
                    or rfdesign.dumps(retained(directory/'seed-canonical.json')) != rfdesign.dumps(result['seed'])
                    or Path(result.get('pdk_source','')).resolve() != Path(engine['geometry_engine']['pdk_source']).resolve()):
                raise ValueError('Learning filter result differs from its retained source bundle')
            generation = retained(directory/'geometry-generation.yaml')
            command = generation.get('command', [])
            expected_tail = ['-B', '-m', 'metaclaw_solvers.rfic_array.learning_filter',
                '--request', str(directory/'request.yaml'), '--seed', str(directory/'seed-canonical.json'),
                '--out', str(source)]
            if (generation.get('schema') != 'metahz.learning-geometry-generation/1'
                    or type(generation.get('exit_code')) is not int or generation['exit_code'] != 0
                    or generation.get('result') != 'physical/filter.json'
                    or generation.get('physical_qualified') is not False or not isinstance(command,list)
                    or not command or command[1:] != expected_tail
                    or Path(command[0]).resolve() != Path(engine['geometry_engine']['python_executable']).resolve()):
                raise ValueError('Learning filter generation receipt differs from its captured engine and source')
            return dict(result, result_id='result_' + run_id, job_id=run_id,
                        design_id=job['design_id'], design_revision_id=job['design_revision_id'])
        if job.get('job_kind')=='learning_evaluation':
            request=yaml_io.read_yaml(self.root/run_id/'request.yaml',max_bytes=DOCUMENT_LIMIT)
            source=request['evaluation']['source_result'];result=output['result']
            binding={k:source['design_binding'][k] for k in
                ('project_id','design_id','design_revision_id','architecture','component_id')}
            method={k:source['seed'][k] for k in ('method_id','method_version','invocation')}
            expected={'schema':'metahz.learning-component-evaluation/1','job_id':run_id,
                'evaluation_id':'evaluation_'+run_id,'source_geometry_job_id':job['submission']['source_geometry_job_id'],
                'source_artifact_id':job['submission']['source_artifact_id'],'source_binding':binding,
                'source_method':method,'evaluation_kind':job['submission']['evaluation_kind'],'physical_qualified':False}
            if (not isinstance(result,dict) or any(result.get(k)!=v for k,v in expected.items())
                    or not isinstance(result.get('payload'),dict) or result['payload'].get('physical_qualified') is not False
                    or result.get('rf_qualified') is not False
                    or not isinstance(result.get('rawrefs'),list) or not result['rawrefs']
                    or any(not isinstance(ref,dict) or set(ref)!={'path','role'}
                           or not all(isinstance(ref[k],str) and ref[k] for k in ('path','role'))
                           for ref in result['rawrefs'])):
                raise ValueError('Learning evaluation differs from its immutable source binding')
            payload=result['payload'];full_binding=source['design_binding']
            if job['submission']['evaluation_kind']=='native_extraction':
                valid=(payload.get('schema')=='metahz.learning-cmim-native-assessment/1'
                    and payload.get('expectation',{}).get('design_binding')==full_binding
                    and payload.get('request_binding',{}).get('geometry_artifact_id')==source['artifact_id'])
            else:
                valid=(payload.get('schema')=='metahz.learning-cmim-circuit-result/1'
                    and payload.get('design_binding')==full_binding
                    and payload.get('artifact_id')==source['artifact_id'])
            if not valid:raise ValueError('Learning evaluation payload belongs to another source')
            return dict(result,result_id='result_'+run_id)
        if job.get('job_kind') == 'learning_physical':
            result = output['result']
            expected = {'project_id': project['project_id'], 'design_id': job['design_id'],
                'design_revision_id': job['design_revision_id'], 'architecture': project['architecture'],
                'job_id': run_id, 'artifact_id': 'learning_' + run_id,
                'component_id': job['submission']['component_id']}
            if (not isinstance(result, dict) or result.get('schema') != 'metahz.learning-process-component/1'
                    or result.get('design_binding') != expected
                    or result.get('seed') != job['submission']['seed']
                    or result.get('component_id') != expected['component_id']
                    or result.get('physical_qualified') is not False
                    or result.get('native_status') != 'NOT_EXECUTED'
                    or not isinstance(result.get('scene'), dict)):
                raise ValueError('Learning process result differs from its captured seed, component or revision')
            return dict(result, result_id='result_' + run_id, job_id=run_id)
        if job.get('job_kind') == 'process_geometry':
            result=output['result']
            if (self.root/run_id/'geometry-execution.yaml').is_file():
                receipt=yaml_io.read_yaml(self.root/run_id/'geometry-campaign-execution.yaml',max_bytes=DOCUMENT_LIMIT)
                charge=receipt.get('ledger_receipt',{});tree=receipt.get('process_tree',{})
                if (receipt.get('status')!='PROCESS_COMPLETED' or receipt.get('family')!='software'
                        or receipt.get('case')!='runtime_geometry_'+run_id
                        or receipt.get('command',[])[-2:]!=['--run-dir',str(self.root/run_id)]
                        or receipt.get('execution_policy',{}).get('deadline')!={'mode':'unbounded'}
                        or charge.get('worker_completion_status')!='stopped'
                        or tree.get('scope')!='windows_job_including_descendants'
                        or any(type(tree.get(k)) is not int or tree[k]!=0 for k in
                               ('active_processes','terminated_by_limit','root_exit_code'))):
                    raise ValueError('Process geometry requires its stopped campaign execution receipt')
            if (result.get('schema')!='metahz.rfic-process-job-result/1' or result.get('physical_qualified') is not False
                    or result.get('fabrication_ready') is not False or result.get('artifact_id')!='process_'+run_id):
                raise ValueError('Invalid process geometry result identity or qualification')
            source=yaml_io.read_yaml(self._process_geometry_root(run_id)/'project.json', max_bytes=DOCUMENT_LIMIT)
            if source!=project:
                raise ValueError('Process polygons were generated from a different project')
            return result
        if job.get('job_kind') == 'component_campaign':
            result = output['result']
            if (result.get('request') != job['submission']['campaign']
                    or result.get('physical_qualified') is not False):
                raise ValueError('Campaign output does not match the frozen request')
            captured=yaml_io.read_yaml(self.root/run_id/'request.yaml',max_bytes=DOCUMENT_LIMIT)
            if 'completion_engine' in captured:
                engine=captured['completion_engine']
                if (result.get('ledger_root')!=str(Path(engine['campaign_ledger']).resolve())
                        or result.get('execution_authority')!=engine['authority_ref']
                        or result.get('execution_policy',{}).get('deadline')!={'mode':'unbounded'}):
                    raise ValueError('Campaign report differs from its original completion authority')
            base = yaml_io.read_yaml(self._campaign_directory(job) / 'base-project.yaml', max_bytes=DOCUMENT_LIMIT)
            if base != project:
                raise ValueError('Campaign base project differs from the captured job input')
            return dict(result, result_id='result_' + run_id, job_id=run_id,
                        design_id=job['design_id'], design_revision_id=job['design_revision_id'])
        outer = output['result']
        search = job['submission']['mode'] == 'find_word'
        expected_schema = SEARCH_SCHEMA if search else BEAM_SCHEMA
        if not isinstance(outer, dict) or outer.get('schema') != expected_schema:
            raise ValueError('Unsupported analytical result schema for this job operation')
        result = outer.get('evaluation') if search else outer
        if not isinstance(result, dict) or result.get('schema') != BEAM_SCHEMA:
            raise ValueError('Unsupported analytical evaluation schema')
        if outer.get('evidence_domain') != 'analytical' or outer.get('physical_rf_evidence') is not False:
            raise ValueError('Analytical result provenance has an invalid evidence domain')
        provenance = result.get('provenance', {})
        if (result.get('evidence_domain') != 'analytical' or result.get('physical_rf_evidence') is not False
                or provenance.get('revision', {}).get('design_revision_id') != job['design_revision_id']
                or not rfdesign.evidence_currency(project, result)['current']):
            raise ValueError('Analytical record provenance does not match the captured job input')
        return dict(output['result'], result_id='result_' + run_id, job_id=run_id, created_at=job['created_at'])

    def result(self, run_id, owner):
        record = self._owned(run_id, owner)
        if record.job['status'] != 'success':
            raise RuntimeError('This job has no admitted complete result')
        result=self._read_result(run_id, record.job)
        if record.job.get('job_kind') in {'learning_evaluation', 'learning_filter'}:
            current=self.design(record.job['design_id'],owner)['project']['revision']['design_revision_id']
            result=dict(result,source_currency={'current':current==record.job['design_revision_id'],
                'source_revision_id':record.job['design_revision_id'],'current_revision_id':current})
        if record.job.get('job_kind')=='process_extraction':
            current=self.design(record.job['design_id'],owner)['project']
            captured=yaml_io.read_yaml(self.root/run_id/'request.yaml',max_bytes=DOCUMENT_LIMIT)['project']
            result=dict(result,source_currency={'current':captured==current,
                'source_revision_id':record.job['design_revision_id'],
                'current_revision_id':current['revision']['design_revision_id']})
        return result

    def _read_process_extraction_result(self,run_id,job,result):
        """Read actual retained native files; never infer RF/DRC/adoption."""
        from metaclaw_core.ado.campaign import CampaignLedger
        import stat
        owner=self.store.get(run_id).owner_id
        request=yaml_io.read_yaml(self.root/run_id/'request.yaml',max_bytes=DOCUMENT_LIMIT)
        source=self._process_extraction_source(job['design_id'],job['submission']['source_geometry_job_id'],
            owner,job['design_revision_id'],require_current=False)
        expected_source={k:v for k,v in source.items() if k!='project'}
        expected_source.update(source_geometry_job_id=job['submission']['source_geometry_job_id'],
            source_artifact_id=source['source_result']['result']['artifact_id'],component_id='pc_ch_00')
        if request['extraction']!=expected_source or request['project']!=source['project']:
            raise ValueError('Extraction captured source changed')
        engine=request['extraction_engine']
        if engine!=self._process_extraction_engine():raise ValueError('Original extraction configuration unavailable or changed')
        ledger=CampaignLedger(engine['campaign_ledger']);authority=ledger.store.get(engine['authority_ref'])
        attempt=Path(authority['execution_root']).resolve(strict=True)/'runtime-extractions'/run_id
        native=attempt/'native';repair=source['source_result']['result']['repair']
        pointer={'schema':'metahz.runtime-process-extraction-pointer/1','job_id':run_id,
            'source_geometry_job_id':job['submission']['source_geometry_job_id'],
            'source_artifact_id':source['source_result']['result']['artifact_id'],'source_id':repair['source_id'],
            'operation':repair['operation'],'campaign_attempt':str(attempt),'native_job':str(native),
            'campaign_ledger':engine['campaign_ledger'],'authority_ref':engine['authority_ref']}
        if yaml_io.read_yaml(self.root/run_id/'extraction-pointer.yaml',max_bytes=8192)!=pointer:
            raise ValueError('Extraction pointer differs from original campaign namespace')
        for path in (native,*native.parents):
            if path==attempt.parent:break
            info=path.lstat()
            if path.is_symlink() or getattr(info,'st_file_attributes',0)&getattr(stat,'FILE_ATTRIBUTE_REPARSE_POINT',0x400):
                raise ValueError('Native extraction cannot use links/reparse paths')
        _closed(result,{'schema','job_id','source_geometry_job_id','source_artifact_id','source_binding',
            'request','record','local_observation','rawrefs','raw_members','physical_qualified','rf_qualified','adopted',
            'execution_pointer','execution_receipt'})
        project=source['project'];binding={k:project[k] for k in ('project_id','design_id','architecture')}
        binding.update(design_revision_id=job['design_revision_id'],component_id='pc_ch_00')
        if (result['schema']!='metahz.rfic-process-extraction-job-result/1' or result['job_id']!=run_id
                or result['source_binding']!=binding or result['execution_pointer']!=pointer
                or result['source_geometry_job_id']!=pointer['source_geometry_job_id']
                or result['source_artifact_id']!=pointer['source_artifact_id']
                or any(result[k] is not False for k in ('physical_qualified','rf_qualified','adopted'))):
            raise ValueError('Native extraction report identity or qualification differs')
        receipt=yaml_io.read_yaml(native/'execution.yaml',max_bytes=DOCUMENT_LIMIT)
        row=receipt.get('ledger_receipt',{})
        rows=[r for r in ledger.snapshot()['executions'] if r['id']==row.get('id')]
        stop=yaml_io.read_yaml(native/'owned-process-stop.yaml',max_bytes=8192)
        tree=stop.get('process_tree',{})
        if (result['execution_receipt']!=receipt or rows!=[row]
                or row.get('family')!='static_device_extraction'
                or row.get('status')!='process_completed' or row.get('worker_completion_status')!='stopped'
                or row.get('resources',{}).get('job_dir')!=str(native)
                or stop.get('execution_id')!=row.get('id') or stop.get('job_dir')!=str(native)
                or stop.get('command')!=row.get('resources',{}).get('command')
                or type(stop.get('root_pid')) is not int or stop['root_pid']<=0
                or type(stop.get('root_exit_code')) is not int or stop['root_exit_code']!=0
                or tree.get('scope')!='windows_job_including_descendants'
                or any(type(tree.get(k)) is not int or tree[k]!=0 for k in ('active_processes','root_exit_code','terminated_by_limit'))):
            raise ValueError('Native extraction requires exact original stopped owned-tree evidence')
        actual=yaml_io.read_yaml(native/'request.yaml',max_bytes=DOCUMENT_LIMIT)
        record=yaml_io.read_yaml(native/'result.yaml',max_bytes=DOCUMENT_LIMIT)
        if (result['request']!=process_evidence.request_projection(actual) or result['record']!=record
                or actual['source_binding']!={k:v for k,v in binding.items() if k!='component_id'}
                or actual['component_id']!='pc_ch_00' or actual['geometry_artifact_id']!=result['source_artifact_id']):
            raise ValueError('Native extraction raw request/result differs from source')
        if (record.get('schema')!=extraction_evidence.SCHEMA_V2
                or record.get('execution')!={'status':'completed','exit_code':0,'producer':'klayout_official_ihp'}):
            raise ValueError('Actual completed official extraction record required')
        extraction_evidence.inspect_result(record,request=actual,artifact_root=native)
        local=yaml_io.read_yaml(attempt/'local-observation.yaml',max_bytes=DOCUMENT_LIMIT)
        if result['local_observation']!=local:raise ValueError('Retained saved-native observation changed')
        process_evidence.validate_local_observation(local,actual)
        if local is None or local['device_count']!=len(record['devices']):raise ValueError('Saved-native device inventory differs')
        process_evidence._raw_members(result['raw_members'],record)
        if (not isinstance(result['rawrefs'],list) or not result['rawrefs']
                or any(not isinstance(ref,dict) or set(ref)!={'path','role'}
                    or any(not isinstance(v,str) or not v for v in ref.values()) for ref in result['rawrefs'])):
            raise ValueError('Retained native references required')
        return dict(result,result_id='result_'+run_id)

    @staticmethod
    def _validate_extraction_retry(predecessors, predecessor_id):
        # A unique terminal leaf establishes latest-attempt identity without
        # timestamp tie breaking. Historical attempts and their charge stay intact.
        by_id={job['id']:job for job in predecessors}
        referenced={job.get('submission',{}).get('retry',{}).get('job_id') for job in predecessors}
        leaves=set(by_id)-referenced
        if leaves!={predecessor_id}:
            raise ValueError('Retry must reference the latest owned extraction of this source')
        if any(job.get('status')=='success' for job in predecessors):
            raise ValueError('A successful extraction cannot be retried')
        job=by_id[predecessor_id]
        if job.get('status')!='error':
            raise ValueError('Only a failed extraction may be explicitly retried')
        execution=job.get('execution',{});tree=execution.get('process_tree',{})
        if (execution.get('worker_completion_status')!='stopped'
                or tree.get('scope')!='windows_job_including_descendants'
                or type(tree.get('active_processes')) is not int or tree['active_processes']!=0
                or type(tree.get('root_exit_code')) is not int
                or type(tree.get('terminated_by_limit')) is not int
                or tree['terminated_by_limit']<0):
            raise ValueError('Failed extraction owned worker and descendant stop is not established')
        return job

    def process_extractions(self,design_id,owner):
        self.design(design_id,owner)
        rows=self.store.recover()
        jobs=[row.job for row in rows if row.owner_id==owner and row.job.get('design_id')==design_id
              and row.job.get('job_kind')=='process_extraction']
        entries=[]
        for job in jobs:
            source_id=job.get('submission',{}).get('source_geometry_job_id')
            eligibility={'ready':False,'reason':'Only a stopped failed extraction can be retried'}
            if job.get('status')=='error':
                try:
                    self._validate_extraction_retry([other for other in jobs
                        if other.get('submission',{}).get('source_geometry_job_id')==source_id],job['id'])
                    if self.active or any(row.job['status'] not in TERMINAL or
                            row.job.get('execution',{}).get('worker_completion_status')=='unknown' for row in rows):
                        raise ValueError('An owned job is active or cleanup is unconfirmed')
                    self._process_extraction_policy(self._process_extraction_engine())
                    self._process_extraction_source(design_id,source_id,owner,job['design_revision_id'])
                    eligibility={'ready':True,'reason':None}
                except (ValueError,RuntimeError,KeyError,OSError) as exc:
                    eligibility={'ready':False,'reason':str(exc)}
            entries.append({'job':self._public(job),'source_geometry_job_id':source_id,
                'retry_eligibility':eligibility,
                'report':self.result(job['id'],owner) if job['status']=='success' else None})
        return {'extractions':entries}

    def results(self, design_id, owner):
        self.design(design_id, owner)
        return {'results': [self.result(r.job['id'], owner) for r in self.store.recover()
                            if r.owner_id == owner and r.job.get('design_id') == design_id and r.job['status'] == 'success'
                            and r.job.get('job_kind', 'beam') == 'beam']}

    def component_campaigns(self, design_id, owner):
        self.design(design_id, owner)
        campaigns = []
        for stored in self.store.recover():
            job = stored.job
            if stored.owner_id != owner or job.get('design_id') != design_id or job.get('job_kind') != 'component_campaign':
                continue
            report = self._campaign_directory(job) / 'campaign.yaml'
            entry = {'job': self._public(job), 'report': None}
            if job['status'] == 'success':
                entry['report'] = self.result(job['id'], owner)
            elif report.exists():
                entry['report'] = yaml_io.read_yaml(report, max_bytes=DOCUMENT_LIMIT)
            if entry['report'] is not None:
                original=yaml_io.read_yaml(self.root/job['id']/'request.yaml',max_bytes=DOCUMENT_LIMIT)
                value=dict(entry['report'])
                if 'completion_engine' in original:
                    effective=self._completion_execution_policy(original['completion_engine'])
                    if value.get('execution_policy')!=effective:
                        raise ValueError('Campaign reporting policy differs from its persisted applicable authority')
                elif value.get('execution_policy') is not None:
                    raise ValueError('Campaign completion policy has no server-owned authority binding')
                value['campaign_accounting']=self._campaign_attempt_accounting(value,report.parent)
                entry['report']=value
            campaigns.append(entry)
        return {'campaigns': campaigns}

    @staticmethod
    def _campaign_attempt_accounting(report,directory):
        """Read only this campaign's actual child receipts; never shared totals."""
        root=Path(directory).resolve();seen=set();executions=set();count=0;elapsed=0.;unknown=0;rows=[]
        for candidate in report['candidates']:
            if report.get('evidence_domain')=='device_circuit' and not isinstance(candidate.get('attempts'),list):
                raise ValueError('Native campaign accounting requires candidate attempt records')
            for attempt in candidate.get('attempts',[]):
                relative=attempt.get('run_path','')
                if (not isinstance(relative,str) or re.fullmatch(r'candidate_[0-9]{4}/(amplifier|state_[01])',relative) is None
                        or relative.split('/')[0]!=candidate['candidate_id'] or relative in seen):
                    raise ValueError('Invalid or duplicate campaign-local attempt path')
                seen.add(relative);path=(root/relative).resolve()
                if not path.is_relative_to(root) or path.is_symlink():raise ValueError('Attempt escapes its original campaign')
                row={'run_path':relative,'candidate_id':candidate['candidate_id'],'status':'pending'}
                if report.get('evidence_domain')=='fixture':row['status']='software_fixture'
                elif (path/'native-receipt.yaml').is_file() or (path/'execution.yaml').is_file():
                    if (path/'native-receipt.yaml').is_file():
                        receipt=yaml_io.read_yaml(path/'native-receipt.yaml',max_bytes=DOCUMENT_LIMIT)
                        pid=receipt.get('native_pid');location=receipt.get('run_directory')
                        expected_family='array_amplifier' if relative.endswith('/amplifier') else 'array_switch'
                        # Completion-based component jobs use channel_rf;
                        # retained jobs used the per-component family.
                        if (receipt.get('schema')!='metahz.ado-native-execution/1'
                                or receipt.get('family') not in {expected_family,'channel_rf'}):
                            raise ValueError('Native receipt schema or component family differs')
                        if location is None:
                            # Historical phase receipts did not persist a working
                            # directory. Retain the attempt without inventing it
                            # from where the receipt happens to be stored now.
                            unknown+=1;row.update(status='dispatch_not_verified',
                                reason='LEGACY_RECEIPT_DIRECTORY_NOT_RECORDED')
                            rows.append(row);continue
                    else:
                        outer=yaml_io.read_yaml(path/'execution.yaml',max_bytes=DOCUMENT_LIMIT)
                        if outer.get('family')!='channel_rf':raise ValueError('Non-RF receipt in candidate native attempt')
                        receipt=outer.get('ledger_receipt',{});pid=outer.get('pid');location=outer.get('cwd')
                    identity=receipt.get('id')
                    if location!=str(path):raise ValueError('Native receipt belongs to another candidate directory')
                    if pid is None:
                        unknown+=1;row['status']='dispatch_not_verified';rows.append(row);continue
                    if (not isinstance(identity,str) or identity in executions or type(pid) is not int or pid<=0):
                        raise ValueError('Actual native receipt does not uniquely bind this candidate attempt')
                    validation=path/'native-analysis-validation.yaml'
                    if validation.is_file():
                        parsed=yaml_io.read_yaml(validation,max_bytes=DOCUMENT_LIMIT)
                        if parsed.get('request')!=attempt.get('request') or parsed.get('execution_id')!=identity:
                            raise ValueError('Native attempt validation differs from frozen request')
                    executions.add(identity);count+=1;seconds=receipt.get('elapsed_seconds')
                    if type(seconds) in (int,float) and math.isfinite(seconds) and seconds>=0:elapsed+=seconds
                    else:seconds=None
                    row.update(status='observed_native_dispatch',execution_id=identity,elapsed_seconds=seconds)
                elif attempt.get('status')!='pending':unknown+=1;row['status']='dispatch_not_verified'
                rows.append(row)
        return {'scope':'this_component_campaign','native_attempts':count,'unverified_attempts':unknown,
                'measured_native_seconds':elapsed,'attempts':rows,
                'shared_ledger_counts_used':False}

    def process_geometries(self,design_id,owner):
        self.design(design_id,owner)
        return {'geometries':[{'job':self._public(r.job),'report':self.result(r.job['id'],owner) if r.job['status']=='success' else None}
            for r in self.store.recover() if r.owner_id==owner and r.job.get('design_id')==design_id and r.job.get('job_kind')=='process_geometry'],
            'repair_sources':self._repair_sources(design_id,owner)}

    def _process_geometry_root(self,run_id):
        """Resolve only this completed campaign worker's retained source bytes."""
        root=self.root/run_id;request=yaml_io.read_yaml(root/'request.yaml',max_bytes=DOCUMENT_LIMIT)
        if 'repair' not in request.get('geometry',{}):return root/'geometry'
        import zipfile,stat
        from metaclaw_core.ado.campaign import CampaignLedger
        pointer=yaml_io.read_yaml(root/'geometry-pointer.yaml',max_bytes=8192)
        _closed(pointer,{'schema','geometry_root','campaign_attempt','job_id','artifact_id','source_id'})
        config=yaml_io.read_yaml(root/'geometry-execution.yaml',max_bytes=8192)
        current=self._process_extraction_engine()
        if config!={k:current[k] for k in ('campaign_ledger','authority_ref')}:
            raise ValueError('Original repair campaign configuration changed or is unavailable')
        ledger=CampaignLedger(config['campaign_ledger']);authority=ledger.store.get(config['authority_ref'])
        captured=yaml_io.read_yaml(root/'geometry-authority.yaml',max_bytes=DOCUMENT_LIMIT)
        amendment=ledger.store.get('received_codesign_authority')
        if captured!={'authority':authority,'scope_amendment':amendment,
            'authority_events':ledger.store.events(config['authority_ref']),
            'scope_events':ledger.store.events('received_codesign_authority')}:raise ValueError('Repair authority changed')
        attempt=Path(authority['execution_root']).resolve(strict=True)/'runtime-geometry'/run_id
        geometry=attempt/'repair/geometry'
        if (pointer['schema']!='metahz.runtime-campaign-geometry-pointer/1' or pointer['job_id']!=run_id
                or pointer['artifact_id']!='process_'+run_id or pointer['source_id']!=request['geometry']['repair']['source_id']
                or pointer['campaign_attempt']!=str(attempt) or pointer['geometry_root']!=str(geometry)):
            raise ValueError('Repair geometry pointer differs from original campaign job')
        for path in [geometry,*geometry.parents]:
            if path==attempt.parent:break
            info=path.lstat()
            if path.is_symlink() or getattr(info,'st_file_attributes',0)&getattr(stat,'FILE_ATTRIBUTE_REPARSE_POINT',0x400):
                raise ValueError('Campaign geometry cannot use links or reparse points')
        receipt=yaml_io.read_yaml(root/'geometry-campaign-execution.yaml',max_bytes=DOCUMENT_LIMIT)
        row=receipt.get('ledger_receipt',{});matches=[r for r in ledger.snapshot()['executions'] if r['id']==row.get('id')]
        tree=receipt.get('process_tree',{})
        if (matches!=[row] or row.get('status')!='process_completed' or row.get('worker_completion_status')!='stopped'
                or row.get('resources',{}).get('job_dir')!=str(attempt)
                or tree.get('scope')!='windows_job_including_descendants'
                or any(type(tree.get(k)) is not int or tree[k]!=0 for k in ('active_processes','root_exit_code','terminated_by_limit'))
                or type(receipt.get('exit_code')) is not int or receipt['exit_code']!=0):
            raise ValueError('Repair source requires the exact stopped campaign receipt')
        stop=yaml_io.read_yaml(attempt/'owned-process-stop.yaml',max_bytes=8192)
        if (stop!=receipt.get('stop_observation') or stop.get('execution_id')!=row['id']
                or stop.get('job_dir')!=str(attempt) or stop.get('command')!=row['resources'].get('command')
                or stop.get('process_tree')!=tree or type(stop.get('root_pid')) is not int or stop['root_pid']<=0
                or type(stop.get('root_exit_code')) is not int or stop['root_exit_code']!=0):
            raise ValueError('Repair owned stop observation differs')
        if yaml_io.read_yaml(attempt/'source-request.yaml',max_bytes=DOCUMENT_LIMIT)!=request:
            raise ValueError('Campaign source request changed')
        with zipfile.ZipFile(root/'geometry-witness.zip') as archive:
            entries=archive.infolist();names=[e.filename for e in entries]
            if len(names)!=len(set(names)) or len(names)>4096 or sum(e.file_size for e in entries)>64*1024**2:
                raise ValueError('Bounded immutable repair geometry witness required')
            paths=list(geometry.rglob('*'))
            if any(p.is_symlink() or getattr(p.lstat(),'st_file_attributes',0)&getattr(stat,'FILE_ATTRIBUTE_REPARSE_POINT',0x400) for p in paths):
                raise ValueError('Repair geometry contains a link or reparse point')
            actual={p.relative_to(geometry).as_posix() for p in paths if p.is_file()}
            if actual!=set(names):raise ValueError('Repair geometry file inventory changed')
            for name in names:
                path=geometry/name
                if path.is_symlink() or not path.resolve().is_relative_to(geometry) or path.read_bytes()!=archive.read(name):
                    raise ValueError('Retained campaign geometry bytes changed')
        return geometry

    def learning_physical_jobs(self, design_id, owner):
        self.design(design_id, owner)
        return {'jobs': [{'job': self._public(row.job),
            'report': self.result(row.job['id'], owner) if row.job['status'] == 'success' else None}
            for row in self.store.recover() if row.owner_id == owner
            and row.job.get('design_id') == design_id and row.job.get('job_kind') == 'learning_physical']}

    def learning_filter_jobs(self, design_id, owner):
        self.design(design_id, owner)
        return {'jobs': [{'job': self._public(row.job),
            'report': self.result(row.job['id'], owner) if row.job['status'] == 'success' else None}
            for row in self.store.recover() if row.owner_id == owner
            and row.job.get('design_id') == design_id and row.job.get('job_kind') == 'learning_filter']}

    def learning_evaluations(self,design_id,geometry_job_id,owner):
        source=self._owned(geometry_job_id,owner).job
        if source.get('job_kind')!='learning_physical' or source['design_id']!=design_id:
            raise RficNotFoundError('Unknown owned Learning geometry')
        return {'evaluations':[{'job':self._public(row.job),
            'report':self.result(row.job['id'],owner) if row.job['status']=='success' else None}
            for row in self.store.recover() if row.owner_id==owner and row.job.get('job_kind')=='learning_evaluation'
            and row.job['submission']['source_geometry_job_id']==geometry_job_id]}

    def process_geometry(self,run_id,owner):
        job=self._owned(run_id,owner).job
        if job.get('job_kind')!='process_geometry' or job['status']!='success':
            raise RuntimeError('No completed process geometry is available for this job')
        report=self.result(run_id,owner)
        path=self._process_geometry_root(run_id)/'geometry-projection.json'
        if path.stat().st_size>DOCUMENT_LIMIT:
            raise ValueError('Process projection exceeds the transport ceiling')
        projection=yaml_io.read_yaml(path, max_bytes=DOCUMENT_LIMIT, max_nodes=2_000_000)
        process_geometry.validate_projection(projection)
        if (projection['artifact_id']!=report['artifact_id'] or projection['source_revision_id']!=job['design_revision_id']
                or set(i['component_id'] for i in projection['instances'])!=set(job['submission']['component_ids'])):
            raise ValueError('Process geometry does not match its frozen job')
        if 'whitebox' in projection:
            captured = yaml_io.read_yaml(self.root/run_id/'request.yaml', max_bytes=DOCUMENT_LIMIT)['project']
            whitebox.validate_whitebox(captured, projection['whitebox'], layout_projection=projection)
        return projection

    def process_routing_audit(self,run_id,owner):
        """Read the owned topology audit; audit completion is not EM admission."""
        record=self._owned(run_id,owner)
        if record.job.get('job_kind')!='process_geometry' or record.job['status']!='success':
            raise RficNotFoundError('Unknown completed process geometry')
        report=self.result(run_id,owner)
        if report.get('routing_audit')!='geometry/routing-audit.json':
            raise RficNotFoundError('This historical geometry has no routing audit')
        path=self._process_geometry_root(run_id)/'routing-audit.json'
        if path.stat().st_size>DOCUMENT_LIMIT:
            raise ValueError('Routing audit exceeds the transport ceiling')
        audit=yaml_io.read_yaml(path, max_bytes=DOCUMENT_LIMIT, max_nodes=2_000_000)
        if (audit.get('schema')!='metahz.rfic-process-routing-audit/1'
                or audit.get('artifact_id')!=report['artifact_id']
                or audit.get('design_id')!=record.job['design_id']
                or audit.get('design_revision_id')!=record.job['design_revision_id']
                or audit.get('summary')!=report.get('summary',{}).get('routing')
                or audit.get('summary',{}).get('solver_dispatch_permitted') is not False
                or audit.get('summary',{}).get('physical_qualified') is not False
                or audit.get('fabrication_ready') is not False or audit.get('native_rf_launches')!=0):
            raise ValueError('Routing audit differs from its owned job result')
        projection=self.process_geometry(run_id,owner)
        if (audit.get('architecture')!=projection['architecture']
                or {i['component_id'] for i in audit.get('instances',[])}!=set(report['component_ids'])):
            raise ValueError('Routing audit component or architecture binding differs')
        # Separate evidence namespace: do not reinterpret BEOL counts or infer
        # recognition from the source-authored white-box terminal inventory.
        audit['device_extraction_evidence']=self.process_extraction_evidence(run_id,owner)
        return audit

    def process_extraction_evidence(self,run_id,owner):
        """Inspect append-only extraction attempts attached to an owned geometry.

        This query never dispatches an extractor, adopts geometry, or authenticates
        a physical run merely because a matching sidecar exists.
        """
        job=self._owned(run_id,owner).job
        if job.get('job_kind')!='process_geometry' or job['status']!='success':
            raise RficNotFoundError('Unknown completed process geometry')
        report=self.result(run_id,owner)
        captured=yaml_io.read_yaml(self.root/run_id/'request.yaml',max_bytes=DOCUMENT_LIMIT)['project']
        current=self.design(job['design_id'],owner)['project']
        binding={'project_id':captured['project_id'],'design_id':captured['design_id'],
            'design_revision_id':captured['revision']['design_revision_id'],'architecture':captured['architecture']}
        fresh=process_geometry.source_input(captured)==process_geometry.source_input(current)
        envelope={'schema':'metahz.rfic-device-extraction-evidence-set/1','geometry_artifact_id':report['artifact_id'],
            'source_binding':binding,'current':fresh,'current_design_revision_id':current['revision']['design_revision_id'],
            'availability':'unavailable','reason_code':'DEVICE_EXTRACTION_NOT_RECORDED','attempts':[],
            'physical_qualified':False,'rf_qualified':False}
        geometry_root=self._process_geometry_root(run_id)
        # New extraction jobs own separate native directories. Resolve them
        # through the same strict result consumer instead of appending files to
        # the original geometry or pretending a campaign job is a geometry job.
        for stored in self.store.recover():
            other=stored.job
            if (stored.owner_id!=owner or other.get('job_kind')!='process_extraction'
                    or other.get('submission',{}).get('source_geometry_job_id')!=run_id
                    or other['status']!='success'):continue
            retained=self.result(other['id'],owner);native=Path(retained['execution_pointer']['native_job'])
            frozen=yaml_io.read_yaml(native/'request.yaml',max_bytes=DOCUMENT_LIMIT)
            checked=extraction_evidence.inspect_result(retained['record'],request=frozen,artifact_root=native)
            envelope['attempts'].append(dict(checked,attempt_id=frozen['attempt_id'],job_id=other['id'],
                availability='recorded',current=retained['source_currency']['current'],
                local_observation=retained['local_observation'],reason_code='RETAINED_OWNED_EXTRACTION_JOB'))
        if envelope['attempts']:
            envelope.update(availability='recorded',reason_code='RETAINED_EXTRACTION_RECORDS')
        root=self._process_extraction_root(run_id,geometry_root=geometry_root)
        if not root.exists():return envelope
        import stat
        for ancestor in (self.root/run_id,geometry_root,root):
            info=ancestor.lstat()
            if ancestor.is_symlink() or getattr(info,'st_file_attributes',0)&getattr(stat,'FILE_ATTRIBUTE_REPARSE_POINT',0x400):
                raise ValueError('Extraction evidence root cannot be a link/reparse point')
        if not root.is_dir():raise ValueError('Extraction evidence root must be a directory')
        attempts=list(root.iterdir())
        if not attempts:return envelope
        if len(attempts)+len(envelope['attempts'])>32:raise ValueError('Extraction attempt inventory exceeds32')
        total=0
        for directory in sorted(attempts,key=lambda p:p.name):
            entry={'attempt_id':directory.name,'availability':'invalid','current':fresh}
            try:
                request_path=extraction_evidence.contained_member(root,directory.name+'/request.yaml',max_bytes=DOCUMENT_LIMIT)
                result_path=extraction_evidence.contained_member(root,directory.name+'/result.yaml',max_bytes=extraction_evidence.MAX_DOCUMENT_BYTES)
                total+=request_path.stat().st_size+result_path.stat().st_size
                if total>DOCUMENT_LIMIT:raise ValueError('Extraction attempt documents exceed aggregate byte ceiling')
                frozen=yaml_io.read_yaml(request_path,max_bytes=DOCUMENT_LIMIT)
                result=yaml_io.read_yaml(result_path,max_bytes=extraction_evidence.MAX_DOCUMENT_BYTES)
                if (not isinstance(frozen,dict) or frozen.get('source_binding')!=binding or frozen.get('geometry_artifact_id')!=report['artifact_id']
                        or frozen.get('attempt_id')!=directory.name or frozen.get('component_id') not in report['component_ids']):
                    raise ValueError('Extraction attempt differs from the captured geometry job')
                checked=extraction_evidence.inspect_result(result,request=frozen,artifact_root=directory)
                entry.update(checked,availability='recorded',reason_code='RETAINED_EXTRACTION_RECORD')
            except (ValueError,OSError,KeyError,TypeError) as exc:
                entry['reason_code']='EXTRACTION_EVIDENCE_INVALID';entry['message']=str(exc)[:1000]
            envelope['attempts'].append(entry)
        envelope['availability']='recorded' if any(a['availability']=='recorded' for a in envelope['attempts']) else 'invalid'
        envelope['reason_code']='RETAINED_EXTRACTION_RECORDS' if envelope['availability']=='recorded' else 'EXTRACTION_EVIDENCE_INVALID'
        return envelope

    def _process_extraction_root(self,run_id,*,geometry_root=None):
        """Derived evidence stays outside an immutable campaign geometry witness.

        This is a read/staging namespace, not an HTTP extractor producer. Legacy
        ordinary jobs retain their geometry/extractions location.
        """
        geometry_root=self._process_geometry_root(run_id) if geometry_root is None else geometry_root
        request=yaml_io.read_yaml(self.root/run_id/'request.yaml',max_bytes=DOCUMENT_LIMIT)
        return (self.root/run_id if 'repair' in request.get('geometry',{}) else geometry_root)/'extractions'

    def _geometry_by_artifact(self,artifact_id,owner):
        for row in self.store.recover():
            if row.owner_id==owner and row.job.get('job_kind')=='process_geometry' and 'process_'+row.job['id']==artifact_id:
                return self.process_geometry(row.job['id'],owner)
        raise RficNotFoundError('Unknown owned process geometry')

    def bind_process_geometry(self,run_id,request,owner):
        _closed(request,{'expected_revision_id','idempotency_key'})
        with self.admission_guard(),self.lock:
            job=self._owned(run_id,owner).job
            projection=self.process_geometry(run_id,owner)
            project=yaml_io.read_yaml(self.root/run_id/'request.yaml',max_bytes=DOCUMENT_LIMIT)['project']
            binding=process_geometry.make_binding(project,projection['artifact_id'],[i['component_id'] for i in projection['instances']])
            process_geometry.validate_projection(projection,binding=binding)
            return self.transact(job['design_id'],dict(request,operations=[{'op':'bind_process_geometry','binding':binding}]),owner)

    def adopt_component_candidate(self, run_id, request, owner):
        """Apply retained component values through the sole canonical revision store.

        Adoption never promotes the candidate's circuit evidence to a physical
        result, and never copies a private campaign revision over the live one.
        """
        _closed(request, {'expected_revision_id', 'candidate_id', 'idempotency_key'})
        with self.admission_guard(), self.lock:
            job = self._owned(run_id, owner).job
            if job.get('job_kind') != 'component_campaign' or job['status'] not in TERMINAL:
                raise RuntimeError('Wait for this component campaign to stop before adopting a candidate')
            root = self._campaign_directory(job)
            if any(r.job['id'] in self.active and r.job.get('job_kind') == 'component_campaign'
                   and self._campaign_directory(r.job) == root for r in self.store.recover()):
                raise RuntimeError('Wait for the active continuation to stop before adopting a candidate')
            report = yaml_io.read_yaml(root / 'campaign.yaml', max_bytes=DOCUMENT_LIMIT)
            if (report.get('request') != job['submission']['campaign']
                    or report.get('evidence_domain') != 'device_circuit'
                    or report.get('physical_qualified') is not False):
                raise ValueError('No matching native circuit campaign is available')
            captured = yaml_io.read_yaml(self.root / run_id / 'request.yaml', max_bytes=DOCUMENT_LIMIT)['project']
            if yaml_io.read_yaml(root / 'base-project.yaml', max_bytes=DOCUMENT_LIMIT) != captured:
                raise ValueError('Campaign base project differs from the captured job input')
            candidate = next((c for c in report['candidates'] if c['candidate_id'] == request['candidate_id']), None)
            if candidate is None or candidate.get('status') != 'completed' or candidate['assessment']['rank'] is None:
                raise ValueError('Choose a completed candidate with valid circuit metrics')
            kind = report['component_kind']
            selected = report['request']['variable_steps']
            operations = []
            for row in catalog(kind)['parameters']:
                name = row['worker_parameter']
                if name in selected:
                    operations.append({'op': 'set_parameter', 'scope': 'instance',
                        'entity_id': report['request']['component_id'], 'parameter': row['parameter'],
                        'value': {'value': candidate['parameters'][name] / row['worker_per_canonical_scale'],
                                  'unit': row['unit']}})
            # transact handles current-revision conflicts and immutable idempotency.
            return self.transact(job['design_id'], {'expected_revision_id': request['expected_revision_id'],
                'idempotency_key': request['idempotency_key'], 'operations': operations}, owner)

    def export(self, design_id, request, owner):
        _closed(request, {'revision_id', 'recipe', 'result_ids', 'idempotency_key'})
        if request['recipe'] not in {'results_and_physical_design', 'reproduction_bundle'}:
            raise ValueError('Fabrication export is not qualified')
        with self._document_lock():
            project = self.design(design_id, owner, request['revision_id'])['project']
            all_results = self.results(design_id, owner)['results']
            if not isinstance(request['result_ids'], list) or len(set(request['result_ids'])) != len(request['result_ids']):
                raise ValueError('Result selection must be a unique list')
            selected = [r for r in all_results if r['result_id'] in request['result_ids']]
            if len(selected) != len(request['result_ids']):
                raise ValueError('Unknown selected result')
            binding=project.get('process_geometry_binding')
            assets={binding['artifact_id']:self._geometry_by_artifact(binding['artifact_id'],owner)} if binding else None
            bundle = rfdesign.export_bundle(project, selected,process_geometry_artifacts=assets)
            data = self._data()
            key = request['idempotency_key']
            if not isinstance(key, str) or not KEY.fullmatch(key):
                raise ValueError('Invalid export idempotency key')
            exports = data['owners'][owner]['exports']
            for export in exports.values():
                if export['idempotency_key'] == key:
                    if export['request'] != request or export['design_id'] != design_id:
                        raise ValueError('Export idempotency key reused')
                    return self.exported(export['response']['export_id'],owner)
            export_id = 'export_' + uuid.uuid4().hex[:12]
            response = {'export_id': export_id, 'state': 'succeeded', 'bundle': bundle}
            export_root=self.root/'exports';export_root.mkdir(exist_ok=True)
            yaml_io.write_yaml(export_root/(export_id+'.yaml'),response,max_bytes=DOCUMENT_LIMIT)
            exports[export_id] = {'design_id': design_id, 'idempotency_key': key, 'request': request,
                'response':{'export_id':export_id,'state':'succeeded'},'storage':'owned_export_file'}
            self._save(data)
            return deepcopy(response)

    def exported(self, export_id, owner):
        try:
            record=self._data()['owners'][owner]['exports'][export_id]
        except KeyError:
            raise RficNotFoundError('Unknown array export') from None
        if record.get('storage')=='owned_export_file':
            if not re.fullmatch(r'export_[0-9a-f]{12}',export_id):
                raise ValueError('Invalid stored export identity')
            return yaml_io.read_yaml(self.root/'exports'/(export_id+'.yaml'),max_bytes=DOCUMENT_LIMIT)
        return deepcopy(record['response'])
