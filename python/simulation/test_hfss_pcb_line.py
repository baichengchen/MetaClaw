"""No-launch source/consumer/native-literal fixtures; never physical evidence."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from contextlib import nullcontext
import pytest
from simulation.adapters.hfss_construction import pcb_line_contract as pcb
from simulation.adapters.hfss_construction import pcb_line_readback as readback
from simulation.adapters.hfss_construction import pcb_line_lowering as lowering
NATIVE_MATERIALS={key:key for key in pcb.MATERIALS}


@pytest.fixture
def scratch():
    import tempfile
    with tempfile.TemporaryDirectory(prefix='pcb-line-',dir=Path(__file__).parents[2]/'tmp')as p:
        yield Path(p)


@pytest.mark.parametrize('case',pcb.CASES)
def test_closed_source_reaches_real_generic_schema_and_port_specs_without_launch(case):
    from simulation.simir import validate_simir
    from simulation.adapters.hfss_construction.backend import load_backend
    from simulation.adapters.hfss_construction import materials,setups
    s=pcb.source(case);assert pcb.plan(s)['accepted']
    assert not validate_simir(s)
    h=load_backend();frames={f['id']:f for f in s['frames']}
    assert materials.plan(s)['definition_count']==3
    assert setups.plan(s)['study_count']==1
    assert not h.material_definition_errors(s)
    assert not h.frequency_sweep_errors(s)
    for e in s['excitations']:
        p=h.wave_port_spec(e,s,frames,'mm')
        assert p and p['modes']==s['metadata']['pcb_line']['modes']
        assert p['signal_node']=='signal' and p['reference_node']=='ground'
        assert p['renormalize'] and p['deembed']==0 and not p['create_pec_cap']
    assert not pcb.plan(s)['physical_qualified']
    assert not pcb.plan(s)['canonical_dispatch_registered']


@pytest.mark.parametrize('path,value',[
    (('metadata','pcb_line','copper_thickness_mm'),0),
    (('metadata','pcb_line','copper_sigma_s_m'),0),
    (('metadata','pcb_line','epsilon_r'),3.48),
    (('metadata','pcb_line','material_scope'),'measured Rogers'),
    (('metadata','pcb_line','dut','source_positive_fourier_a'),.0004),
    (('metadata','pcb_line','dut','input_output_dc_block_f'),0),
    (('metadata','pcb_line','native_execution_authorized'),True),
    (('metadata','pcb_line','gates','mesh_complex_s'),.002),
    (('metadata','pcb_line','length_mm'),True),
    (('metadata','pcb_line','length_mm'),float('nan')),
    (('metadata','pcb_line','length_mm'),float('inf')),
    (('units','length'),'m'),
])
def test_source_mutations_and_coercions_refuse(path,value):
    s=pcb.source();t=s
    for k in path[:-1]:t=t[k]
    t[path[-1]]=value
    assert not pcb.plan(s)['accepted']


def test_air_control_changes_only_air_radiation_and_case_not_board_ports_or_device():
    a=pcb.source('mesh2');b=pcb.source('air_control')
    for key in ('materials','excitations'):assert a[key]==b[key]
    assert b['relations'][:3]==a['relations']
    assert [(r['source'],r['target'])for r in b['relations'][3:]]==[('port_in','radiation_xneg'),('port_out','radiation_xpos')]
    for name in ('signal','ground','substrate','port_in','port_out'):
        assert next(n for n in a['nodes']if n['id']==name)==next(n for n in b['nodes']if n['id']==name)
    assert a['metadata']['pcb_line']['dut']==b['metadata']['pcb_line']['dut']
    assert a['metadata']['pcb_line']['mesh_length_mm']==b['metadata']['pcb_line']['mesh_length_mm']==.025
    assert pcb.body_bounds(a['metadata']['pcb_line'])['air']!=pcb.body_bounds(b['metadata']['pcb_line'])['air']
    assert len(b['boundaries'])==len(a['boundaries'])+3
    s=pcb.source();s['excitations'][0]['waveform']['reference_node']='substrate'
    assert not pcb.plan(s)['accepted']
    s=pcb.source();s['nodes'].append(deepcopy(s['nodes'][0]))
    assert not pcb.plan(s)['accepted']


class NativeFixture:
    """Explicit API observations. This object never imports AEDT or PyAEDT."""
    def __init__(self,case='mesh0'):
        self.source=pcb.source(case);self.d=self.source['metadata']['pcb_line']
        self.ids={n['id']:i+10 for i,n in enumerate(self.source['nodes'])}
        self.faces={name:[100+i]for i,name in enumerate(self.ids)}
        self.vertices={};self.vertices_by_face={}
        for port,x in [('port_in',-1.524),('port_out',1.524)]:
            ids=[]
            for y in (-3.048,3.048):
                for z in (-.035,3.048):
                    k=len(self.vertices)+1000;self.vertices[k]=[x,y,z];ids.append(k)
            self.vertices_by_face[self.faces[port][0]]=ids
        self.areas={self.faces[p][0]:6.096*3.083 for p in('port_in','port_out')}
        frames={f['id']:f for f in self.source['frames']}
        for node in self.source['nodes']:
            if not node['id'].startswith('radiation_'):continue
            name=node['id'];g=node['geometry']['parameters'];c=frames[node['frame']]['transform']['translation']
            axes={'x':(1,2),'y':(2,0),'z':(0,1)}[g['normal']];size=g['size'];points=[]
            for a in(-1,1):
                for b in(-1,1):
                    p=list(c);p[axes[0]]+=a*size[0]/2;p[axes[1]]+=b*size[1]/2;points.append(p)
            area=size[0]*size[1]
            if name in('radiation_xneg','radiation_xpos'):
                points +=[[c[0],y,z]for y in(-3.048,3.048)for z in(-.035,3.048)];area-=6.096*3.083
            ids=[]
            for point in points:
                k=len(self.vertices)+1000;self.vertices[k]=point;ids.append(k)
            face=self.faces[name][0];self.vertices_by_face[face]=ids;self.areas[face]=area
        self.bounds=pcb.body_bounds(self.d)
        self.volumes={n:(b[3]-b[0])*(b[4]-b[1])*(b[5]-b[2])for n,b in self.bounds.items()}
        self.volumes['air']-=sum(v for n,v in self.volumes.items()if n!='air')
        self.mat={n:NATIVE_MATERIALS['copper'if n in('signal','ground')else n]for n in self.bounds}
        self.inside={n:'false'if n in('signal','ground')else'true'for n in self.bounds}
        self.material_data={}
        for name,er,sigma in [('copper',1.,58e6),('substrate',3.66,.02),('air',1.,0.)]:
            self.material_data[NATIVE_MATERIALS[name]]=['NAME:'+NATIVE_MATERIALS[name],
                'permittivity:=',str(er),'permeability:=','1','conductivity:=',str(sigma),'dielectric_loss_tangent:=','0']
        self.names=['P1','P2'];self.powers=['1W','0W'];self.phases=['0deg','0deg']
        self.registry=[x for p in self.names for i in range(1,self.d['modes']+1)for x in [f'{p}:{i}','Wave Port']]
        self.rad={b['id']:b['target']for b in self.source['boundaries']}
        self.assignments={
            **{p:list(self.faces[n])for p,n in [('P1','port_in'),('P2','port_out')]},
            **{p:list(self.faces[n])for p,n in self.rad.items()}}
        self.oeditor=self
        self.modeler=SimpleNamespace(oeditor=self,object_names=list(self.ids))
        self.oproject=SimpleNamespace(GetDefinitionManager=lambda:SimpleNamespace(GetManager=lambda _:SimpleNamespace(GetData=lambda n:self.material_data[n]),GetProjectMaterialNames=lambda:list(self.material_data)))
        self.port_oo={p:{'Renorm All Modes':True,'Renorm Imped':'50ohm'}for p in ('P1','P2')}
        self.port_oo_reads=[]
        def child(name):
            assert name=='Excitations'
            def port(p):
                assert p in self.port_oo
                def names(all_properties):
                    assert all_properties is True;self.port_oo_reads.append((p,'GetPropNames'));return list(self.port_oo[p])
                def value(key):self.port_oo_reads.append((p,key));return self.port_oo[p][key]
                return SimpleNamespace(GetPropNames=names,GetPropValue=value)
            return SimpleNamespace(GetChildObject=port)
        self.odesign=SimpleNamespace(GetModule=lambda name:self,GetChildObject=child)
        self.osolution=self
    def material_context(self):
        from simulation.adapters.hfss_construction import material_protocol
        from simulation.adapters.hfss_construction.material_identity import SCHEMA
        records={};registry={}
        for material in self.source['materials']:
            identity=material['id']
            binding=dict(schema=SCHEMA,verified=True,requested_name=identity,resolved_name=identity,
                wrapper_name=identity,project_material_names=list(NATIVE_MATERIALS.values()),
                native_definition_header='NAME:'+identity)
            records[identity]=dict(verified=True,native_name=identity,requested_native_name=identity,native_name_binding=binding)
            registry[identity]=dict(schema=material_protocol.REGISTRY_SCHEMA,encoding=material_protocol.ENCODING,
                verified=True,native_name=identity,requested_native_name=identity,native_name_binding=binding,
                definition_sha256=material_protocol.fingerprint(material))
        return dict(_material_definition_scope=dict(complete=True,encoding=material_protocol.ENCODING),
            material_readbacks=records,native_material_registry=registry)
    def material_bindings(self):
        from simulation.adapters.hfss_construction.backend import load_backend
        return readback.construction_material_bindings(self.source,load_backend(),self.material_context())
    def GetModelUnits(self):return 'mm'
    def GetObjectsInGroup(self,kind):return [n for n in self.ids if(n in self.bounds)==(kind=='Solids')]
    def GetObjectBoundingBox(self,name):return self.bounds[name]
    def GetObjectVolume(self,name):return str(self.volumes[name])
    def GetObjectIDByName(self,name):return self.ids[name]
    def GetPropertyValue(self,tab,name,key):return self.mat[name]if key=='Material'else self.inside[name]
    def GetFaceIDs(self,name):return self.faces[name]
    def GetFaceArea(self,face):return str(self.areas[face])
    def GetVertexIDsFromFace(self,face):return self.vertices_by_face[face]
    def GetVertexPosition(self,i):return self.vertices[i]
    def GetExcitations(self):return self.registry
    def GetBoundaryAssignment(self,name):return self.assignments[name]
    def GetBoundaries(self):return [v for name in self.rad for v in(name,'Radiation')]
    def GetAllSources(self):return self.names
    def GetAllSourceModes(self):return ['1','1']
    def GetAllSourceMagnitudes(self):return self.powers
    def GetAllSourcePhases(self):return self.phases
    def GetIncludePortPostProcessing(self):return True
    def GetOperationNames(self,kind):return ['mesh_'+n for n in('signal','ground','substrate')]if self.d['modes']==1 else []
    def GetMeshOpAssignment(self,name):return [self.ids[name[5:]]]


@pytest.mark.parametrize('case',pcb.CASES)
def test_complete_native_getter_consumer_accepts_exact_fixture_without_cached_props(case):
    n=NativeFixture(case);r=readback.observe(n,n.source,material_bindings=n.material_bindings())
    assert r['verified'] and r['cached_properties_used']is False and r['physical_qualified']is False
    assert len(r['port_assignments'])==2


@pytest.mark.parametrize('mutation',[
    lambda n:n.bounds['signal'].__setitem__(5,.762),
    lambda n:n.volumes.__setitem__('ground',0.),
    lambda n:n.mat.__setitem__('signal','pec'),
    lambda n:n.inside.__setitem__('signal','true'),
    lambda n:n.material_data[NATIVE_MATERIALS['substrate']].__setitem__(6,'0'),
    lambda n:n.powers.__setitem__(0,'1.0000000000000002W'),
    lambda n:n.powers.__setitem__(0,'nanW'),
    lambda n:n.powers.__setitem__(0,'1e-999W'),
    lambda n:n.powers.__setitem__(0,'1e999W'),
    lambda n:n.phases.__setitem__(0,'1deg'),
    lambda n:n.registry.extend(['foreign:1','Wave Port']),
    lambda n:n.assignments.__setitem__('P1',n.faces['port_out']),
    lambda n:n.vertices[1000].__setitem__(0,0.),
    lambda n:n.vertices[1000].__setitem__(1,float('nan')),
    lambda n:n.assignments.__setitem__(next(iter(n.rad)),n.faces['port_in']),
])
def test_native_counterfactuals_refuse(mutation):
    n=NativeFixture();mutation(n)
    with pytest.raises((ValueError,RuntimeError)):readback.observe(n,n.source,material_bindings=n.material_bindings())


def test_equivalent_native_unit_storage_is_not_a_changed_material_or_RF_source():
    n=NativeFixture();n.powers=['1000mW','0W'];n.phases=['0rad','0deg']
    n.material_data[NATIVE_MATERIALS['substrate']][6]='0.02S/m'
    assert readback.observe(n,n.source,material_bindings=n.material_bindings())['verified']
    for value in ['nan','1e-999','0.02W','0.020001S/m']:
        n.material_data[NATIVE_MATERIALS['substrate']][6]=value
        with pytest.raises(ValueError):readback.observe(n,n.source,material_bindings=n.material_bindings())


def test_air_control_cannot_fill_the_port_hole_or_omit_exterior_radiation():
    n=NativeFixture('air_control');face=n.faces['radiation_xneg'][0]
    n.areas[face]+=6.096*3.083
    with pytest.raises(ValueError):readback.observe(n,n.source,material_bindings=n.material_bindings())
    n=NativeFixture('air_control');n.rad.pop('open_radiation_xneg')
    with pytest.raises(ValueError):readback.observe(n,n.source,material_bindings=n.material_bindings())


def native_text(n):
    d=n.d
    setup=["$begin 'AnalysisSetup'","$begin 'SolveSetups'","$begin 'pcb_line'",
        "SolveType='PortsOnly'"if d['modes']==3 else"SolveType='Single'","Frequency='14010MHz'",
        'BasisOrder=1','PortAccuracy=0.025']
    setup+=['SetPortMinMaxTri=true',f"PortMinTri={d['port_min_triangles']}",f"PortMaxTri={d['port_max_triangles']}"]if d['modes']==3 else[
        'MaximumPasses=12','MinimumPasses=2','MinimumConvergedPasses=2','PercentRefinement=20','MaxDeltaS=0.0001',
        'SaveAnyFields=true','SaveRadFieldsOnly=false']
    if d['modes']==1:
        setup +=["$begin 'Sweeps'","$begin 'ObservationFields'","Type='Discrete'",'IsEnabled=true','SaveFields=true','SaveRadFields=false',
            "RangeType='SinglePoints'","RangeStart='100000000Hz'","RangeEnd='100000000Hz'",'SaveSingleField=false',"$begin 'SweepRanges'"]
        for f in pcb.DIRECT_HZ[1:]:
            setup +=["$begin 'Subrange'","RangeType='SinglePoints'",f"RangeStart='{f}Hz'",f"RangeEnd='{f}Hz'",'SaveSingleField=false',"$end 'Subrange'"]
        setup +=["$end 'SweepRanges'","$end 'ObservationFields'","$end 'Sweeps'"]
    setup +=["$end 'pcb_line'","$end 'SolveSetups'","$end 'AnalysisSetup'"]
    # Actual native07 v242 framework bytes, not an invented flat inventory.
    from metaclaw_core.aedt_edit.document import AedtDocument
    observed=(Path(__file__).parent/'tests/fixtures/pcb-v242-native07-boundary-setup.aedt.txt').read_bytes()
    wrapper=b"$begin 'AnsoftProject'\n$begin 'HFSSModel'\n"+observed+b"$end 'HFSSModel'\n$end 'AnsoftProject'\n"
    document=AedtDocument(wrapper);scope=('AnsoftProject','HFSSModel','BoundarySetup')
    boundary=["$begin 'BoundarySetup'",document.block_bytes(scope+('GlobalBoundData',)).decode(),"$begin 'Boundaries'"]
    for e in n.source['excitations']:
        p=e['id'];boundary +=[f"$begin '{p}'",f"Objects({n.ids[e['target_node']]})","BoundType='Wave Port'","WavePortType='Modal'",'PECCapPartID=-1',f"NumModes={d['modes']}",
            'DoDeembed=false',"DeembedDist='0mm'",'RenormalizeAllTerminals=true',"$begin 'Modes'"]
        for i in range(1,d['modes']+1):
            boundary +=[f"$begin 'Mode{i}'",f'ModeNum={i}',"CharImp='Zpi'","RenormImp='50ohm'",'UseIntLine='+('true'if i==1 else'false')]
            if i==1:
                boundary.append("$begin 'IntLine'")
                for key in ('start','end'):
                    boundary.append("$begin 'GeometryPosition'")
                    boundary.extend(f"{axis}Position='{v}'"for axis,v in zip('XYZ',e['waveform']['integration_line'][key]))
                    boundary.append("$end 'GeometryPosition'")
                boundary.append("$end 'IntLine'")
            boundary.append(f"$end 'Mode{i}'")
        boundary +=["$end 'Modes'",f"$end '{p}'"]
    for name,target in n.rad.items():
        boundary +=[f"$begin '{name}'","BoundType='Radiation'",f'Objects({n.ids[target]})',f"$end '{name}'"]
    boundary +=["$end 'Boundaries'",document.block_bytes(scope+('ProductSpecificData',)).decode(),"$end 'BoundarySetup'"]
    mesh=["$begin 'MeshSetup'","$begin 'MeshOperations'"]
    for name in('signal','ground','substrate')if d['modes']==1 else ():
        mesh +=[f"$begin 'mesh_{name}'",f'Objects({n.ids[name]})',"Type='LengthBased'",'Enabled=true','RestrictElem=false','RefineInside=false','RestrictLength=true',f"MaxLength='{d['mesh_length_mm']*1000}um'",f"$end 'mesh_{name}'"]
    mesh +=["$end 'MeshOperations'","$end 'MeshSetup'"]
    definitions=["$begin 'Definitions'","$begin 'Materials'"]
    for identity,er,sigma in [('copper',1,58e6),('substrate',3.66,.02),('air',1,0)]:
        definitions += [f"$begin '{identity}'",f"permittivity='{er}'","permeability='1'",
            f"conductivity='{sigma}'","dielectric_loss_tangent='0'",f"$end '{identity}'"]
    definitions += ["$end 'Materials'","$end 'Definitions'"]
    attributes=["$begin 'ModelSetup'","$begin 'GeometryCore'"]
    for body in n.bounds:
        material='copper'if body in('signal','ground')else body
        inside='false'if material=='copper'else'true'
        attributes += ["$begin 'GeometryPart'","$begin 'Attributes'",f"Name='{body}'",
            "MaterialValue='\""+material+"\"'",'SolveInside='+inside,"$end 'Attributes'","$end 'GeometryPart'"]
    attributes += ["$end 'GeometryCore'","$end 'ModelSetup'"]
    return '\n'.join(["$begin 'AnsoftProject'",*definitions,"$begin 'HFSSModel'",*attributes,*setup,*boundary,*mesh,"$end 'HFSSModel'","$end 'AnsoftProject'"]).encode()


@pytest.mark.parametrize('case',pcb.CASES)
def test_saved_actual_literal_consumer_preserves_units_modes_and_air_case(case):
    n=NativeFixture(case);r=readback.verify_saved(native_text(n),n.source,readback.observe(n,n.source,material_bindings=n.material_bindings()),phase='fresh_reopen_before_analyze')
    assert r['verified'] and not r['native_solve_verified'] and not r['independent_dc_reference_verified']


@pytest.mark.parametrize('old,new',[
    (b"Frequency='14010MHz'",b"Frequency='14011MHz'"),
    (b'MaxDeltaS=0.0001',b'MaxDeltaS=0.001'),
    (b'BasisOrder=1',b'BasisOrder=2'),
    (b'PortAccuracy=0.025',b'PortAccuracy=nan'),
    (b'PortAccuracy=0.025',b'PortAccuracy=1e-999'),
    (b"RenormImp='50ohm'",b"RenormImp='75ohm'"),
    (b'RenormalizeAllTerminals=true',b'RenormalizeAllTerminals=false'),
    (b'PECCapPartID=-1',b'PECCapPartID=10'),
    (b"WavePortType='Modal'",b"WavePortType='Terminal'"),
    (b'UseIntLine=true',b'UseIntLine=false'),
    (b"XPosition='-1.524'",b"XPosition='0'"),
    (b"MaxLength='100.0um'",b"MaxLength='200um'"),
    (b'RefineInside=false',b'RefineInside=true'),
    (b'RestrictElem=false',b'RestrictElem=true'),
    (b'SaveAnyFields=true',b'SaveAnyFields=false'),
    (b"RangeEnd='14010000000.0Hz'",b"RangeEnd='14020000000Hz'"),
])
def test_saved_genuine_changes_nonfinite_and_underflow_refuse(old,new):
    n=NativeFixture();raw=native_text(n);assert old in raw
    with pytest.raises((ValueError,RuntimeError)):readback.verify_saved(raw.replace(old,new),n.source,readback.observe(n,n.source,material_bindings=n.material_bindings()),phase='saved_before_reopen')


def test_saved_extra_modes_setup_or_wrong_mesh_assignment_do_not_hide():
    n=NativeFixture();raw=native_text(n);native=readback.observe(n,n.source,material_bindings=n.material_bindings())
    changes=[raw.replace(b"$end 'Modes'",b"$begin 'Mode2'\n$end 'Mode2'\n$end 'Modes'",1),
        raw.replace(b"$end 'SolveSetups'",b"$begin 'foreign_setup'\n$end 'foreign_setup'\n$end 'SolveSetups'"),
        raw.replace(b'Objects(12)',b'Objects(11)')]
    for value in changes:
        with pytest.raises((ValueError,RuntimeError)):readback.verify_saved(value,n.source,native,phase='saved_before_reopen')


def test_lowering_delegates_generic_construction_in_order_and_never_solves(monkeypatch):
    from simulation.adapters.hfss_construction import materials,geometry,boundaries,ports,setups
    calls=[]
    for name,module in [('materials',materials),('geometry',geometry),('boundaries',boundaries),('ports',ports),('setups',setups)]:
        monkeypatch.setattr(module,'apply',lambda *a,_name=name,**k:calls.append(_name)or{'phase':_name})
    monkeypatch.setattr(readback,'construction_material_bindings',lambda *a:{'explicit_order_only_fixture':True})
    monkeypatch.setattr(readback,'observe',lambda *a,**k:{'verified':True,'physical_qualified':False})
    objs={name:SimpleNamespace(solve_inside=True)for name in('signal','ground')}
    setup=SimpleNamespace(props={},update=lambda:True)
    source_calls=[]
    app=SimpleNamespace(modeler=objs,get_setup=lambda n:setup,
        edit_sources=lambda *a,**k:source_calls.append((a,k))or True)
    context=dict(length_unit='mm',objects={},phase=lambda p:nullcontext())
    r=lowering.apply(app,pcb.source(),object(),context)
    assert calls==['materials','geometry','boundaries','ports','setups']
    assert source_calls==[(({'P1:1':('1W','0deg'),'P2:1':('0W','0deg')},),
        dict(include_port_post_processing=True,max_available_power=None,use_incident_voltage=False))]
    assert not objs['signal'].solve_inside and not objs['ground'].solve_inside
    assert r['save_reopen_required'] and not r['solve_performed'] and not r['physical_qualified']
    with pytest.raises(ValueError):lowering.apply(app,pcb.source(),object(),context)


@pytest.mark.parametrize('case,minimum,maximum',[('ports_coarse',1000,4000),('ports_fine',4000,16000)])
def test_actual_ports_only_lowering_uses_retained_enum_and_no_3D_source_or_sweep(monkeypatch,case,minimum,maximum):
    from simulation.adapters.hfss_construction import materials,geometry,boundaries,setups
    for module in(geometry,boundaries):
        monkeypatch.setattr(module,'apply',lambda *a,**k:{'source_fixture_only':True})
    def material_apply(app,source,backend,context):context.update(app.material_context());return {'source_fixture_only':True}
    monkeypatch.setattr(materials,'apply',material_apply)
    monkeypatch.setattr(setups,'apply',lambda *a,**k:pytest.fail('3D setup construction entered PortsOnly'))
    n=NativeFixture(case)
    class Modeler(dict):pass
    n.modeler=Modeler({x:SimpleNamespace(solve_inside=True)for x in('signal','ground')})
    n.modeler.object_names=list(n.ids);n.modeler.oeditor=n
    setup=SimpleNamespace(name='pcb_line',auto_update=True,props={'PortsOnly':True,'Sweeps':{'old':{}}},update=lambda:True)
    n.create_setup=lambda **kw:setup
    calls=[]
    n.wave_port=lambda **kw:calls.append(kw)or SimpleNamespace(name=kw['name'])
    n.edit_sources=lambda *a,**k:pytest.fail('PortsOnly applied physical RF source weights')
    from simulation.adapters.hfss_construction.backend import load_backend
    result=lowering.apply(n,n.source,load_backend(),dict(length_unit='mm',objects={},phase=lambda p:nullcontext()))
    assert len(calls)==2 and all(c['modes']==3 and not c['create_port_sheet']and not c['create_pec_cap']for c in calls)
    assert 'PortsOnly'not in setup.props and 'Sweeps'not in setup.props
    assert setup.props['SolveType']=='PortsOnly'and setup.props['BasisOrder']==1
    assert setup.props['SetPortMinMaxTri']and setup.props['PortMinTri']==minimum and setup.props['PortMaxTri']==maximum
    assert result['native_source_geometry']['verified']and not result['solve_performed']


def test_save_and_fresh_readback_bridge_is_create_only_and_never_analyzes(scratch):
    n=NativeFixture();destination=scratch/'closed.aedt'
    def save(path):
        Path(path).write_bytes(native_text(n));return True
    n.save_project=save
    before=lowering.save_and_verify(n,n.source,destination,phase='saved_before_reopen',material_bindings=n.material_bindings())
    assert before['verified']and not before['native_solve_verified']
    with pytest.raises(ValueError):lowering.save_and_verify(n,n.source,destination,phase='saved_before_reopen',material_bindings=n.material_bindings())
    # A caller-owned reopened project supplies the same uncached getter surface.
    fresh=NativeFixture()
    after=lowering.save_and_verify(fresh,fresh.source,destination,phase='fresh_reopen_before_analyze',material_bindings=n.material_bindings())
    assert after['verified']and after['phase']=='fresh_reopen_before_analyze'
    with pytest.raises(ValueError):lowering.save_and_verify(fresh,fresh.source,destination,phase='after_unknown_phase',material_bindings=n.material_bindings())
