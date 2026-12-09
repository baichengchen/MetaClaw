"""Closed preparation and CAD adapter for a fresh distributed-access candidate.

The coordinator never substitutes a historical mesh, static reduction or bias.
Preparation has no native imports. Execution adapters require an externally
owned process and mandatory deadline/output callbacks. Later stages admit only
their own separately closed producer evidence; this module grants no RF result.
"""
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path

from . import conditional_cad60 as cad
from . import conditional_material_contacts60 as contacts
from . import routing60
from .conditional_interface60 import _exact, validate_conditional_interface

SCHEMA='metahz.rfic60-candidate-stage-preparation/1'
CAD_ALLOCATION=dict(stage='cad',wall_seconds=1200,cleanup_seconds=30,
    committed_memory_bytes=8*2**30,output_bytes=256*2**20,
    receipt_reserve_bytes=2*2**20,required_free_disk_bytes=2**30,
    cpu_threads=4,native_fragment_calls=1,mesh_calls=0,static_assemblies=0,
    factorizations=0,native_dc_calls=0,native_ac_calls=0,gpu_calls=0)


def gmsh_identity(directory):
    """Pin the explicitly selected retained Windows4.15.2 installation."""
    root=Path(directory).resolve()
    return dict(version='4.15.2',module_path=str(root/'gmsh.py'),
        library_path=str(root/'lib/gmsh-4.15.dll'))


def admit_gmsh_identity(module,expected):
    if type(expected) is not dict or set(expected)!={'version','module_path','library_path'}:
        raise ValueError('Exact explicit Gmsh executable identity required')
    module_path=Path(expected['module_path']);library_path=Path(expected['library_path'])
    if (not module_path.is_absolute() or not library_path.is_absolute() or
            expected!=gmsh_identity(module_path.parent)):
        raise ValueError('Closed Gmsh4.15.2 module/library layout required')
    for path,ceiling in ((module_path,2**21),(library_path,256*2**20)):
        if not path.is_file() or not 0<path.stat().st_size<=ceiling:
            raise ValueError('Pinned native Gmsh module/library absent or outside file bound')
    if (module.__version__!=expected['version'] or
            Path(module.__file__).resolve()!=module_path.resolve() or
            Path(module.libpath).resolve()!=library_path.resolve() or
            Path(module.lib._name).resolve()!=library_path.resolve()):
        raise ValueError('Loaded Gmsh module/library/version differs from selected executable identity')
    if module.isInitialized():
        raise ValueError('CAD adapter requires an uninitialized fresh native process')
    return deepcopy(expected)


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


def validate_cad_allocation(allocation):
    if not _exact(allocation,CAD_ALLOCATION):
        raise ValueError('Exact fresh CAD allocation required; no inherited or enlarged operation')
    return deepcopy(CAD_ALLOCATION)


def census_fragment_inputs(inputs):
    """Census the actual reconstructed input; OCC fragments remain unknown."""
    if (inputs.get('conditional_member') not in contacts.ROUTING_MEMBERS or
            inputs.get('limits',{}).get('profile')!=cad.ROUTING_PROFILE):
        raise ValueError('Explicit routing-family CAD inputs required')
    entries=inputs['ordered_inputs'];keys=[(p['kind'],p['id']) for p in entries]
    if len(set(keys))!=len(keys):
        raise ValueError('Every original CAD input must have one distinct kind/identity')
    counts={kind:sum(p['kind']==kind for p in entries)
            for kind in ('domain','conductor','background','cap','source')}
    if counts!=dict(domain=1,conductor=878,background=17,cap=26,source=16):
        raise ValueError('Exact reconstructed routing input census required')
    if any(p['dimension']!=(2 if p['kind'] in ('cap','source') else 3) for p in entries):
        raise ValueError('Original CAD primitive dimensions changed')
    volumes=sum(p['dimension']==3 for p in entries);sheets=len(entries)-volumes
    return dict(input_counts=counts,ordered_inputs=len(entries),volume_inputs=volumes,
        finite_sheet_inputs=sheets,unfragmented_entity_upper_bound=27*volumes+9*sheets,
        unfragmented_bound_basis='Per independent box:8vertices+12edges+6faces+1volume; per sheet:4vertices+4edges+1face',
        post_fragment_entity_count=None,post_fragment_counts_predicted=False,
        post_fragment_count_ceiling=inputs['limits']['max_entities'],
        polygon_admission=deepcopy(inputs['polygon_admission']),
        actual_native_census_required=True,physical_interface_qualified=False)


def prepare_cad(scene,parent,protocol,descriptor,*,pdk_root,engine_identity,checkpoint=None):
    """Prepare from the actual constructor and newly rebound source descriptor."""
    if checkpoint:checkpoint()
    root=Path(pdk_root)
    if not root.is_absolute():
        raise ValueError('Explicit original absolute PDK root required')
    if (type(engine_identity) is not dict or 'module_path' not in engine_identity or
            engine_identity!=gmsh_identity(Path(engine_identity['module_path']).parent)):
        raise ValueError('Pinned Gmsh4.15.2 preparation identity required')
    routing60.validate_routing_candidate(scene,parent,protocol,pdk_root=root)
    if descriptor.get('member') not in contacts.ROUTING_MEMBERS:
        raise ValueError('Fresh routing descriptor required; original S1 descriptors cannot be reused')
    validate_conditional_interface(descriptor,scene,memory_budget_bytes=2**30,pdk_root=root)
    contract=contacts.compile_contact_contract(descriptor,scene,frequency_hz=60e9,
        memory_budget_bytes=2**30,checkpoint=checkpoint,pdk_root=root)
    inputs=cad.compile_fragment_inputs(contract,descriptor,scene,checkpoint=checkpoint,pdk_root=root)
    census=census_fragment_inputs(inputs)
    if checkpoint:checkpoint()
    return dict(schema=SCHEMA,stage='cad',candidate_id=scene['candidate_id'],
        family=scene['family_id'],member=descriptor['member'],prepared_at=utc_now(),
        pdk_root=str(root.resolve()),engine_identity=deepcopy(engine_identity),
        allocation=deepcopy(CAD_ALLOCATION),census=census,
        scene=deepcopy(scene),parent=deepcopy(parent),protocol=deepcopy(protocol),
        descriptor=deepcopy(descriptor),contact_contract=contract,cad_inputs=inputs,
        prepared_only=True,native_execution=False,physical_interface_qualified=False,
        historical_evidence_inherited=False,downstream_dependencies=dict(
            mesh='Fresh closed CAD with actual native entity census',
            static='Fresh closed conforming mesh with this candidate source/material/cap binding',
            reduction='Fresh original static equations, all terminal pairs and cell residuals',
            dc='Fresh coupled native operating point within the frozen12-evaluation ledger',
            ac='Fresh accepted native point; five frozen58–62GHz samples; no rebias'))


def validate_cad_packet(packet,*,checkpoint=None):
    if (type(packet) is not dict or packet.get('schema')!=SCHEMA or
            packet.get('stage')!='cad' or packet.get('prepared_only') is not True or
            packet.get('native_execution') is not False or
            packet.get('historical_evidence_inherited') is not False):
        raise ValueError('Original unissued CAD preparation packet required')
    validate_cad_allocation(packet.get('allocation'))
    rebuilt=prepare_cad(packet['scene'],packet['parent'],packet['protocol'],packet['descriptor'],
        pdk_root=packet['pdk_root'],engine_identity=packet['engine_identity'],checkpoint=checkpoint)
    expected=deepcopy(rebuilt);expected['prepared_at']=packet['prepared_at']
    stamp=datetime.fromisoformat(packet['prepared_at'])
    if stamp.tzinfo is None or not _exact(expected,packet):
        raise ValueError('Prepared candidate/CAD binding changed')
    return rebuilt


def retain_preparation(packet,directory,*,checkpoint,admit):
    """Create a reviewable packet; no dispatch occurs, including on success."""
    if not callable(checkpoint) or not callable(admit):
        raise ValueError('Owned preparation containment callbacks required')
    validate_cad_packet(packet,checkpoint=checkpoint)
    data=json.dumps(packet,allow_nan=False,separators=(',',':')).encode('utf-8')
    admit(len(data));directory=Path(directory)
    if not directory.is_absolute() or not directory.parent.is_dir():
        raise ValueError('New absolute preparation directory under an existing owner required')
    directory.mkdir(exist_ok=False)
    with (directory/'prepared-cad.json').open('xb') as stream:
        stream.write(data)
    checkpoint()
    return dict(status='prepared_only',candidate_id=packet['candidate_id'],
        census=packet['census'],allocation=packet['allocation'],native_execution=False)


def execute_cad(packet,*,checkpoint,admit,write_json,event=None):
    """One native CAD fragmentation inside a caller-owned bounded process.

    The adapter does not start a process or allocate itself. Call only from a
    fresh worker whose external owner enforces the packet's complete envelope.
    Original native readback is retained before physical-geometry admission.
    """
    if not all(callable(x) for x in (checkpoint,admit,write_json)):
        raise ValueError('Externally owned checkpoint, reservation and create-only writer required')
    validate_cad_packet(packet,checkpoint=checkpoint)
    import gmsh
    identity=admit_gmsh_identity(gmsh,packet['engine_identity'])
    initialized=False
    try:
        checkpoint();gmsh.initialize(['candidate-cad','-nopopup'],readConfigFiles=False);initialized=True
        options={'General.NumThreads':packet['allocation']['cpu_threads'],'General.Terminal':1,
            'Geometry.OCCParallel':0,'Geometry.Tolerance':1e-8,'Geometry.ToleranceBoolean':0}
        for key,value in options.items():
            gmsh.option.setNumber(key,value)
            if gmsh.option.getNumber(key)!=value:
                raise ValueError('Pinned native CAD option readback changed: '+key)
        gmsh.model.add(packet['candidate_id'])
        write_json('native-engine.json',dict(identity,name='gmsh',options=options,
            identity_admitted_before_initialize=True,initialized_in_fresh_worker=True))
        result=cad.build_fragments(gmsh.model,packet['contact_contract'],packet['descriptor'],
            packet['scene'],limits=packet['cad_inputs']['limits'],checkpoint=checkpoint,
            event=event,retain_raw=lambda value:write_json('native-cad-readback.json',value),
            pdk_root=packet['pdk_root'])
        checkpoint();entities=gmsh.model.getEntities()
        census={str(d):sum(int(dim)==d for dim,tag in entities) for d in range(4)}
        if sum(census.values())!=result['raw']['entity_count']:
            raise ValueError('Post-fragment native entity census changed during readback')
        from .conditional_mesh60 import ROUTING_PROFILE, capture_policy_for_profile
        capture=capture_policy_for_profile(ROUTING_PROFILE,cad_entity_counts=census)
        write_json('cad-result.json',result)
        receipt=dict(status='native_cad_geometry_passed',candidate_id=packet['candidate_id'],
            entity_counts=census,entity_count=sum(census.values()),
            ordered_input_count=len(packet['cad_inputs']['ordered_inputs']),
            input_map_count=len(result['raw']['input_maps']),mesh_capture_policy=capture,
            native_fragment_calls=1,mesh_calls=0,native_dc_calls=0,native_ac_calls=0,
            physical_interface_qualified=False,mesh_refinement_verified=False)
        write_json('cad-census.json',receipt);checkpoint()
        return receipt
    finally:
        if initialized:
            gmsh.finalize()
