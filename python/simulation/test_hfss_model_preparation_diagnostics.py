"""No-launch native-call controls for reversible Floquet normalization probes."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import model_preparation_diagnostics as diag


def canonical():
    modes=[{"m":0,"n":0,"polarization":p,"cutoff_ghz":0.} for p in ("TE","TM")]
    return {"model_id":"CTRL_PERIODIC_EMPTY","control":{"kind":"periodic_empty"},"geometry_assets":[],"control_geometry":[],
            "authorizations":{"fabricate":False,"mount":False,"powered_spin":False,"fly":False,"rf_effectiveness_claim":False},
            "original_spec":{"model_id":"UC_BASELINE","model_kind":"two_sided_unbacked_periodic_screen",
                             "target":{"analyze_calls_required":0},"modes_per_port":modes,"retained_mode_count_per_port":2,
                             "geometry":{"lx_mm":4.,"ly_mm":6.},
                             "ports":{"P1_z_mm":2.35,"P2_z_mm":-2.35,"renormalize_to_50ohm":False,"deembed_distance_mm":1.85}}}


def _vector_block(name,start,end):
    result=[f"$begin '{name}'"]
    for point in (start,end):
        result.append("$begin 'GeometryPosition'")
        result.extend(f"{axis}Position='{value}'" for axis,value in zip("XYZ",point))
        result.append("$end 'GeometryPosition'")
    return result+[f"$end '{name}'"]


class NativeFixture:
    def __init__(self,root,*,effect=True,fail_true=False,fail_true_save=False,fail_restore=False):
        self.project_file=str(root/'canonical.aedt')
        self.states={"P1":False,"P2":False}
        self.effect,self.fail_true,self.fail_true_save,self.fail_restore=effect,fail_true,fail_true_save,fail_restore
        self.true_seen=False;self.save_calls=0;self.edits=[]
        bounds=[-2.,-3.,-2.35,2.,3.,2.35]
        faces=[]
        for axis in range(3):
            for side in (0,3):
                center=[(bounds[i]+bounds[i+3])/2 for i in range(3)];center[axis]=bounds[axis+side]
                area=1.
                for other in range(3):
                    if other!=axis:area*=bounds[other+3]-bounds[other]
                faces.append(SimpleNamespace(center=center,area=area,id=len(faces)+1))
        self.region=SimpleNamespace(faces=faces)
        class Modeler:
            model_units='mm'
            def __getitem__(modeler,name):
                assert name=='PreparationAir'
                return self.region
        self.modeler=Modeler()
        self.oboundary=SimpleNamespace(EditFloquetPort=self.edit)
        self.write_project()
    def edit(self,name,args):
        flag=args[args.index('RenormalizeAllTerminals:=')+1]
        self.edits.append((name,flag))
        assert args[0]=='NAME:'+name and 'Faces:=' not in args
        if flag:
            self.true_seen=True
            if self.fail_true:raise RuntimeError('synthetic true setter refusal')
        elif self.true_seen and self.fail_restore and name=='P1':
            raise RuntimeError('synthetic False restoration refusal')
        self.states[name]=flag
    def write_project(self):
        lines=["$begin 'AnsoftProject'","$begin 'HFSSModel'","$begin 'BoundarySetup'","$begin 'GlobalBoundData'",
               "PortImpedance='1'","$end 'GlobalBoundData'","$begin 'Boundaries'"]
        for name,id_,face,z in (('P1',1,6,2.35),('P2',2,5,-2.35)):
            lines.extend([f"$begin '{name}'",f'ID={id_}',"BoundType='Floquet Port'",f'Faces({face})','NumModes=2','DoDeembed=true',
                          "DeembedDist='1.85mm'","PhaseDelay='UseScanAngle'","Phi='0deg'","Theta='0deg'"])
            if self.effect and self.states[name]:lines.append('RenormalizeAllTerminals=true')
            lines.append("$begin 'Modes'")
            for index in (1,2):
                lines.extend([f"$begin 'Mode{index}'",f'ModeNum={index}','UseIntLine=false',"CharImp='Zpi'"])
                if self.effect and self.states[name]:lines.append("RenormImp='50ohm'")
                lines.append(f"$end 'Mode{index}'")
            lines.append("$end 'Modes'")
            lines.append("$begin 'ModesList'")
            for index,polarization in ((1,'TE'),(2,'TM')):
                lines.extend(["$begin 'Mode'",f'ModeNumber={index}','IndexM=0','IndexN=0',f"PolarizationState='{polarization}'",
                              'AffectsRefinement=true',"$end 'Mode'"])
            lines.append("$end 'ModesList'")
            lines.extend(_vector_block('LatticeAVector',[-2,-3,z],[2,-3,z]))
            lines.extend(_vector_block('LatticeBVector',[-2,-3,z],[-2,3,z]))
            lines.append(f"$end '{name}'")
        lines.extend(["$end 'Boundaries'","$end 'BoundarySetup'","$end 'HFSSModel'","$end 'AnsoftProject'"])
        Path(self.project_file).write_text('\n'.join(lines)+'\n')
    def save_project(self):
        self.save_calls+=1
        if self.fail_true_save and self.save_calls==2:raise RuntimeError('synthetic True save refusal')
        self.write_project()
        return True


@pytest.mark.parametrize('effect',[True,False])
def test_saved_false_true_false_probe_restores_canonical_identity_and_records_observability(tmp_path,effect):
    native=NativeFixture(tmp_path,effect=effect)
    project=native.project_file
    result=diag.probe_floquet_normalization(native,canonical(),tmp_path/'diagnostics')
    assert native.project_file==project and native.states=={'P1':False,'P2':False}
    assert native.save_calls==3 and native.edits==[('P1',False),('P2',False),('P1',True),('P2',True),('P1',False),('P2',False)]
    assert result['diagnostic_completed'] and result['canonical_false_restored']
    assert result['comparison']['normalization_serialization_effect_observed'] is effect
    assert result['comparison']['omitted_fields_interpreted_as_false'] is False
    assert result['comparison']['physical_normalization_qualified'] is False
    assert result['excluded_from_campaign_project_index'] and result['analyze_calls']==0
    assert all((tmp_path/'diagnostics'/name).is_file() for name in ('initial-false.aedt','enabled-true.aedt','restored-false.aedt','normalization-diagnostic.yaml'))


@pytest.mark.parametrize('failure',['setter','save'])
def test_true_stage_failure_still_restores_and_independently_verifies_false(tmp_path,failure):
    native=NativeFixture(tmp_path,fail_true=failure=='setter',fail_true_save=failure=='save')
    result=diag.probe_floquet_normalization(native,canonical(),tmp_path/'diagnostics')
    assert not result['diagnostic_completed'] and 'diagnostic_error' in result
    assert result['canonical_false_restored'] and result['restoration_saved_readback_matches_initial_false']
    assert native.states=={'P1':False,'P2':False}
    assert (tmp_path/'diagnostics/restored-false.aedt').is_file()


def test_restoration_failure_is_retained_and_never_claimed_ready(tmp_path):
    native=NativeFixture(tmp_path,fail_restore=True)
    result=diag.probe_floquet_normalization(native,canonical(),tmp_path/'diagnostics')
    assert not result['canonical_false_restored'] and result['restoration_errors']
    assert result['native_preparation_ready_from_diagnostic'] is False
    assert native.states['P1'] is True
    assert (tmp_path/'diagnostics/initial-false.aedt').is_file()


@pytest.mark.parametrize('mutation',['noncontrol','assets','nonempty_geometry','solve_request','wrong_units','occupied_output'])
def test_probe_admission_refuses_before_native_edits(tmp_path,mutation):
    value=canonical();native=NativeFixture(tmp_path);output=tmp_path/'diagnostics'
    if mutation=='noncontrol':value['control']['kind']='periodic_lossy_slab'
    elif mutation=='assets':value['geometry_assets']=[{'path':'screen.step'}]
    elif mutation=='nonempty_geometry':value['control_geometry']=[{'kind':'box'}]
    elif mutation=='solve_request':value['original_spec']['target']['analyze_calls_required']=1
    elif mutation=='wrong_units':native.modeler.model_units='meter'
    elif mutation=='occupied_output':output.mkdir();(output/'old.aedt').write_text('preserve')
    with pytest.raises(ValueError):diag.probe_floquet_normalization(native,value,output)
    assert not native.edits and native.save_calls==0


def test_normalization_comparison_rejects_mode_lattice_face_or_id_drift(tmp_path):
    native=NativeFixture(tmp_path)
    baseline=diag._project_ports(Path(native.project_file),canonical())
    for key in ('ID','faces','ordered_modes','ordered_lattice_vectors_mm'):
        bad=deepcopy(baseline);bad['ports']['P1']['invariant'][key]='wrong'
        with pytest.raises(ValueError):diag.compare_normalization_controls(baseline,bad,baseline)


def test_probe_source_has_no_launch_analysis_mesh_or_export_calls():
    import ast,inspect
    tree=ast.parse(inspect.getsource(diag))
    methods={node.func.attr.casefold() for node in ast.walk(tree) if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute)}
    assert not any(method.startswith(('analyze','solve','generate_mesh','generatemesh','export')) for method in methods)
