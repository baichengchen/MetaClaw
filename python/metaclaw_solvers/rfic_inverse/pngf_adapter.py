"""Actual finite-material PNGF evaluator for the declared physical child.

The native/operator capability and the complete amplifier's physical partition
are independent gates. A diagnostic result never becomes an eligible ADO result
while the source-defined shared substrate boundary remains unresolved.
"""
from copy import deepcopy
from pathlib import Path
import time
import uuid
import numpy as np
import torch
from metaclaw_core import yaml_io
from metaclaw_solvers.pngf_gpu.material import solve_material_sources,EPSILON_0
from .constitutive import lower_geometry
from .native_bank import OwnedNativeBank
from .fields import coherent_fields
from .projections import full_material_scene,port_projections,reduced_candidate

CONVENTION='RMS_exp_positive_j_omega_t'


def _full_material_scene(lowered):
    return full_material_scene(lowered)


class RFICEvaluator:
    def __init__(self,geometry,frequencies_Hz,out,ledger):
        self.geometry=deepcopy(geometry);self.frequencies=list(frequencies_Hz)
        if not self.frequencies or any(type(f) not in (int,float) or not np.isfinite(f) or not 1e6<=f<=100e9 for f in self.frequencies):
            raise ValueError('Explicit native engine frequencies required; physical model validity is separately qualified')
        if len(set(self.frequencies))!=len(self.frequencies):raise ValueError('Duplicate extraction frequency')
        self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True);self.ledger=ledger
        self._basis=None;self._result=None;self.cancel_path=None

    def _cancelled(self):
        return self.cancel_path is not None and Path(self.cancel_path).exists()

    def _bank(self,scene,projections,*,fresh,family,fidelity):
        cache=self.ledger.store.root/'pngf-banks'
        cache.mkdir(exist_ok=True)
        identity=dict(scene=scene,projections=projections,frequencies_Hz=self.frequencies,
                      fidelity=fidelity,full_material=fresh,coherent_csr_recovery_required=True,
                      preparation_basis='same-factor-streamed-zero-boundary-v1')
        if not fresh:
            for entry in cache.iterdir():
                manifest=entry/'identity.yaml';result=entry/'native-result.yaml'
                if manifest.is_file() and result.is_file():
                    saved=yaml_io.read_yaml(manifest,max_bytes=32*2**20)
                    if saved==identity and yaml_io.read_yaml(result,max_bytes=32*2**20).get('solver_completed') is True:
                        return entry,True
        target=cache/('bank_'+uuid.uuid4().hex[:12])
        OwnedNativeBank(self.ledger).prepare(scene,self.frequencies,target,family=family,cancel_check=self._cancelled,
                                           projections=projections,recover_coherent=True)
        yaml_io.write_yaml(target/'identity.yaml',identity,max_bytes=32*2**20)
        return target,False

    def evaluate(self,geometry,*,fresh=False,family='search',fidelity='search'):
        if geometry!=self.geometry:raise ValueError('Evaluator geometry differs from its bound canonical candidate')
        if self._cancelled():raise InterruptedError('Cancelled before physical lowering')
        if fidelity=='refined':
            raise NotImplementedError('A physically qualified metal/interface refinement compiler is not implemented; a fresh solve on the same mesh is not refinement')
        if fidelity not in ('search','final','qualification','diagnostic'):
            raise ValueError('Unknown physical extraction fidelity')
        if fresh:
            lowered=lower_geometry(geometry,field_samples=1)
            scene=full_material_scene(lowered);projections=port_projections(lowered);n=0
            contrast_sigma=np.empty(0);contrast_epsilon=np.empty(0)
            background_parameters=geometry['parameters']
        else:
            reduced=reduced_candidate(geometry,field_samples=1)
            lowered=reduced['lowered'];scene=reduced['scene'];projections=reduced['projections']
            n=len(reduced['update_indices']);contrast_sigma=reduced['contrast_sigma_S_m'];contrast_epsilon=reduced['contrast_epsilon_r']
            background_parameters=reduced['background_parameters']
        if self._cancelled():raise InterruptedError('Cancelled after physical lowering')
        bank,cache_hit=self._bank(scene,projections,fresh=fresh,family=family,fidelity=fidelity)
        o=len(scene['field_observations']);p=len(scene['ports']);dimension=n+p+o
        native_checks=[r['detail'] for r in yaml_io.load_all((bank/'matrices/stages.yaml').read_text())
                       if r.get('detail',{}).get('stage')=='coherent_maxwell_residual']
        if len(native_checks)!=len(self.frequencies) or any(
                c.get('state')!='passed' or not np.isfinite(c.get('maxwell_relative_residual',np.inf))
                or c.get('maxwell_relative_residual',np.inf)>1e-10 for c in native_checks):
            raise ValueError('Current native bank lacks complete coherent original-CSR residual evidence')
        if n:
            stream_checks=[r['detail'] for r in yaml_io.load_all((bank/'matrices/stages.yaml').read_text())
                           if r.get('detail',{}).get('stage')=='streamed_bank' and r['detail'].get('state')=='completed']
            if len(stream_checks)!=len(self.frequencies) or any(
                    c.get('source_rhs')!=n+p or c.get('factorizations')!=1
                    or c.get('maximum_resident_rhs')!=1
                    or not np.isfinite(c.get('maximum_column_residual',np.inf))
                    or c.get('maximum_column_residual',np.inf)>1e-10 for c in stream_checks):
                raise ValueError('Streamed bank lacks complete per-column CSR/factor-reuse evidence')
        basis=[];port_v=[];S=[];currents=[];residuals=[]
        device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        start=time.monotonic()
        with self.ledger.run(family=family,case='RFIC actual finite-material PNGF candidate',
                engine='native projected-response reduction' if fresh else 'PngfEngine.solve_sources',
                timeout_seconds=1200,heavy=True,resources=dict(native_bank=str(bank),cache_hit=cache_hit,
                frequencies_Hz=self.frequencies,source_rhs=len(self.frequencies)*p,factorizations=0 if fresh else len(self.frequencies),
                device=str(device),frequency_processing='serial',geometry_revision=geometry['revision'],parameters=geometry['parameters'])) as receipt:
            for frequency in self.frequencies:
                if self._cancelled():raise InterruptedError('Cancelled before PNGF frequency update')
                if time.monotonic()-start>1150:raise TimeoutError('Candidate update exceeded finite execution budget')
                path=bank/'matrices'/f'G-{round(frequency/1e6)}MHz.bin'
                if path.stat().st_size!=dimension**2*16:raise ValueError('Native bank shape does not match canonical projections')
                matrix=np.memmap(path,dtype='<c16',mode='r',shape=(dimension,dimension),order='F')
                direct=torch.tensor(np.array(matrix[n:,n:n+p]),dtype=torch.complex128,device=device)[None]
                if fresh:
                    total_observations=direct
                    current=np.empty((0,p),complex)
                    residual=dict(equation=None,constitutive=None,source='fresh native original-CSR check')
                else:
                    green=torch.tensor(np.array(matrix[:n,:n]),dtype=torch.complex128,device=device)[None]
                    observation=torch.tensor(np.array(matrix[n:,:n]),dtype=torch.complex128,device=device)[None]
                    incident=torch.tensor(np.array(matrix[:n,n:n+p]),dtype=torch.complex128,device=device)[None]
                    contrast=torch.tensor(contrast_sigma+1j*2*np.pi*frequency*EPSILON_0*contrast_epsilon,
                                          dtype=torch.complex128,device=device)[None]
                    answer=solve_material_sources(green,incident,observation,contrast,
                        memory_budget_bytes=min(8*2**30,self.ledger.allocation['vram_bytes']),residual_tolerance=1e-10)
                    total_observations=direct+answer['scattered_observations']
                    current=answer['equivalent_current_density_A_m2'][0].cpu().numpy()
                    residual=dict(equation=max(answer['equation_residual']),constitutive=max(answer['constitutive_residual']))
                    del green,observation,incident,contrast,answer
                z=total_observations[0,:p,:];total_fields=total_observations[:,p:,:]
                eye=torch.eye(p,dtype=torch.complex128,device=device)
                scattering=torch.linalg.solve(z+50*eye,z-50*eye)
                if not bool(torch.isfinite(scattering).all()):raise ValueError('Nonfinite physical port response')
                basis.append(total_fields[0].cpu().numpy());port_v.append(z.cpu().numpy());S.append(scattering.cpu().numpy())
                currents.append(current);residuals.append(residual)
                del matrix,direct,total_observations,total_fields,z,scattering
                if device.type=='cuda':torch.cuda.empty_cache()
                if self._cancelled():raise InterruptedError('Cancelled after PNGF frequency update')
            receipt['resources']['field_observation_rows']=o
        self._basis=np.array(basis);scattering=np.array(S);voltage=np.array(port_v)
        # Torch keeps the numerical backend consistent on hosts with competing
        # NumPy/BLAS runtimes. These are necessary, not sufficient, RF gates.
        tensor=torch.tensor(scattering,dtype=torch.complex128)
        reciprocity=float(torch.max(torch.abs(tensor-tensor.transpose(-1,-2))))
        passive=float(torch.linalg.svdvals(tensor).max())
        physical_ready=geometry['qualification'].get('ready') is True
        numerical=reciprocity<=1e-3 and passive<=1.001
        np.savez(self.out/'passive-basis.npz',frequencies_Hz=self.frequencies,S=scattering,
            port_voltage_V=voltage,impressed_port_current_A=np.broadcast_to(np.eye(p),(len(S),p,p)),
            equivalent_current_density_A_m2=np.array(currents),EH_current_basis=self._basis,
            field_points_m=lowered['field_points_m'],parameters_values=list(geometry['parameters'].values()))
        independent_columns_checked=bool(n and not fresh)
        admitted=(physical_ready and numerical and independent_columns_checked and lowered['coverage']['port_qualification']
                  and lowered['coverage']['substrate_partition_qualification']
                  and lowered['coverage']['source_power_qualification'] and lowered['coverage']['reference_plane_qualification'])
        metadata=dict(schema='metahz.rfic-pngf-evaluation/1',geometry_revision=geometry['revision'],
            search_revision=geometry.get('search_revision'),parameters=geometry['parameters'],frequencies_Hz=self.frequencies,
            port_nodes=[port['id'] for port in scene['ports']],phase_convention=CONVENTION,current_direction='into_network',
            reference_impedances_ohm=[50.]*p,
            source_normalization='Each impressed source has1A total current; independent terminal-flux qualification pending',
            engine='existing PNGF finite-material multi-source update / native FDFD-cuDSS',native_bank=str(bank),cache_hit=cache_hit,
            retained_update_dofs=n,projected_port_channels=p,bank_matrix_dimension=dimension,
            background_parameters=background_parameters,bank_basis='seed-background actual operator difference plus fixed port projections',
            native_original_csr_checks=native_checks,
            independent_port_column_residuals_checked=independent_columns_checked,
            grid_axes_m=deepcopy(scene['axes_m']),
            finite_volume_grid=dict(schema='metahz.rfic-native-grid/1',units='m',axes_m=deepcopy(scene['axes_m']),
                pml_cells=scene['pml_cells'],material_method='exact rectangle/dual-volume overlap',
                selected_edges=deepcopy(scene['selected_edges']),refinement_qualified=False),
            fresh_full_material_native=fresh,equation_checks=residuals,reciprocity_error=reciprocity,passivity_sigma_max=passive,
            numerical_checks_pass=numerical,qualified=bool(admitted),terminal_flux_qualified=lowered['coverage']['port_qualification'],
            source_power_qualified=lowered['coverage']['source_power_qualification'],reference_planes_qualified=lowered['coverage']['reference_plane_qualification'],
            physical_partition_qualified=physical_ready,coverage=geometry['numerical_geometry']['coverage'],
            blocker=None if physical_ready else geometry['qualification']['reason'],
            field_shape=lowered['field_shape'],field_points_m=lowered['field_points_m'],field_interpolation=lowered['field_interpolation'])
        yaml_io.write_yaml(self.out/'evaluation.yaml',metadata,overwrite=False,max_bytes=32*2**20)
        self._result={**metadata,'S':scattering,'port_voltage_V':voltage,
            'artifacts':{'basis':str(self.out/'passive-basis.npz'),'manifest':str(self.out/'evaluation.yaml')},
            'field_recovery':self.recover_fields}
        return self._result

    def recover_fields(self,incident_waves,*,geometry=None):
        if self._basis is None or self._result is None:raise ValueError('Actual native/current basis has not been evaluated')
        if geometry is not None and geometry!=self.geometry:raise ValueError('Field geometry binding mismatch')
        incident=np.asarray(incident_waves,dtype=complex)
        f,p=self._result['S'].shape[:2]
        if incident.shape!=(f,p) or not np.isfinite(incident).all():raise ValueError('Complete finite coherent port incident vector required')
        values=coherent_fields(self._basis,self._result['S'],incident,self._result['field_interpolation'])
        return dict(**values,points_m=self._result['field_points_m'],incident_sqrt_W=incident,
            qualified=self._result['qualified'],geometry_revision=self.geometry['revision'],parameters=self.geometry['parameters'])


def qualify_rfic(seed,campaign,out,ledger):
    """Fail closed at the source-defined shared-substrate boundary."""
    if seed['qualification'].get('ready') is not True:
        return dict(passed=False,fields_qualified=False,geometry_revision=seed['revision'],
            partition_revision=seed['partition']['revision'],blocking_gate='P2_source_defined_shared_substrate_boundary',
            reason=seed['qualification']['reason'],native_diagnostics_are_not_amplifier_qualification=True)
    raise RuntimeError('Full RFIC qualification requires independent terminal-flux, substrate, refinement and coherent native-field receipts')


def recover_candidate_fields(evaluator,candidate,out,ledger):
    """Current final-field gate reports the precise missing physical evidence."""
    return dict(passed=False,candidate_id=candidate.get('candidate_id',candidate.get('id')),
        blocking_gate='P7_physical_current_basis_and_fresh_coherent_native_field',
        reason='No qualified source-defined shared-substrate/terminal reference planes, total terminal-flux and source-power normalization, or independent fresh same-child coherent E/H receipt exists; diagnostic calibration fields cannot substitute for candidate fields')
