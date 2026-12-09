"""Caller-owned preparation only, reusing the generic construction primitives.

No Desktop, licensing, meshing, analysis, export or resource owner is created.
The shared canonical dispatcher intentionally does not select this module yet.
"""
from copy import deepcopy
from . import pcb_line_contract as contract


def apply(hfss, simir, backend, context, *, source_contract=None):
    """Retain bounded partial source/setter evidence without masking failure."""
    from . import pcb_line_readback as readback
    report={'diagnostic_steps':[]}
    try:
        return _apply_steps(hfss,simir,backend,context,report,source_contract=source_contract)
    except Exception as error:
        try:
            partial={'schema':'metaclaw.pcb-line-construction-partial/1','accepted':False,
                'physical_qualified':False,'component_records':report,
                'material_readbacks':context.get('material_readbacks',{}),
                'native_material_registry':context.get('native_material_registry',{}),
                'source_context_object_ids':list(context.get('objects',{})),
                'evidence_scope':'Completed setters/earlier getters only; not saved/reopened/solved verification'}
            existing=getattr(error,'native_material_diagnostic',None)
            diagnostic=dict(existing)if type(existing)is dict else {'schema':readback.DIAGNOSTIC_SCHEMA,
                'accepted':False,'physical_qualified':False}
            diagnostic['pcb_line_construction_partial']=readback.capture_plain(partial,max_bytes=262144)
            # One unavailable geometry/component tree must not erase other
            # already completed, independently bounded setter/binding records.
            diagnostic['pcb_line_partial_fields']={
                'material_readbacks':readback.capture_plain(context.get('material_readbacks',{})),
                'native_material_registry':readback.capture_plain(context.get('native_material_registry',{})),
                'ports':readback.capture_plain(report.get('ports',{})),
                'setup':readback.capture_plain({'setups':report.get('setups',{}),
                    'setter_steps':report.get('setup_setter_steps',[]),
                    'steps':report.get('diagnostic_steps',[])})}
            readback.attach_material_diagnostic(error,diagnostic)
        except Exception:pass
        raise


def _apply_steps(hfss, simir, backend, context, report, *, source_contract=None):
    """Construct the closed direct pilot in an already owned generic context."""
    from . import materials, geometry, boundaries, ports, setups
    from . import pcb_line_readback as readback
    contract=source_contract or globals()['contract']
    d=contract.validate(simir)
    contract.require(not context.get('_pcb_line_started'), 'construction already started')
    contract.require(context.get('length_unit')=='mm' and context.get('objects')=={},
        'fresh mm construction context required')
    contract.require(callable(context.get('phase')), 'caller-owned phase recorder required')
    context['_pcb_line_started']=True
    def begin(name):
        report['diagnostic_steps'].append({'step':name,'state':'started',
            'scope':'source-order/setter return; independent native verification is separate'})
    def complete():report['diagnostic_steps'][-1]['state']='returned'
    begin('materials')
    report['materials']=materials.apply(hfss,simir,backend,context);complete()
    begin('geometry')
    report['geometry']=geometry.apply(hfss,simir,backend,context)
    # Copper is an explicit 35um solid with finite conductivity and a surface
    # treatment. Never substitute a PEC boundary or a zero-thickness sheet.
    for name in ('signal','ground'):
        hfss.modeler[name].solve_inside=False
    complete();begin('boundaries')
    report['boundaries']=boundaries.apply(hfss,simir,backend,context);complete()
    begin('ports')
    if d['modes']==1:
        report['ports']=ports.apply(hfss,simir,backend,context)
        contract.require(hfss.edit_sources({'P1:1':('1W','0deg'),'P2:1':('0W','0deg')},
            include_port_post_processing=True,max_available_power=None,use_incident_voltage=False) is True,
            'explicit real-reference source setter refused')
    else:
        records=[]
        report['ports']={'port_excitations':records,'modal_source_state':{'requested':False,'reason':'PortsOnly modal discrimination has no RF source drive'}}
        for e in simir['excitations']:
            w=e['waveform'];before=list(hfss.modeler.object_names)
            p=hfss.wave_port(assignment=e['target_node'],create_port_sheet=False,create_pec_cap=False,
                integration_line=[[str(v)+'mm' for v in w['integration_line'][key]] for key in ('start','end')],
                modes=3,impedance=50.,name=e['id'],renormalize=True,deembed=0.,characteristic_impedance=['Zpi']*3)
            contract.require(p is not None and p.name==e['id'] and list(hfss.modeler.object_names)==before,
                'wave-port setter changed object/source identities')
            records.append(dict(excitation_id=e['id'],boundary_name=e['id'],target_node=e['target_node']))
    complete();begin('setup')
    if d['modes']==1:
        report['setups']=setups.apply(hfss,simir,backend,context)
        setup=hfss.get_setup('pcb_line')
        report['setup_setter_steps']=[{'step':'get_setup','requested_name':'pcb_line','state':'returned'}]
        setup.props.update(PortAccuracy=d['port_accuracy_percent'],SaveAnyFields=True,SaveRadFieldsOnly=False)
        contract.require(setup.update() is True,'explicit port accuracy setter refused')
    else:
        from metaclaw_core.native_ports_only import properties,drop_cached_legacy_controls
        setup=hfss.create_setup(name='pcb_line',setup_type='HFSSDriven')
        contract.require(setup is not None and setup.name=='pcb_line','named ports-only setup missing')
        report['setup_setter_steps']=[{'step':'create_setup','requested_name':'pcb_line',
            'returned_name':setup.name,'state':'returned','independent_native_readback':False}]
        drop_cached_legacy_controls(setup,sweeps=True)
        setup.props.update(properties());setup.props.update(Frequency='14.01GHz',BasisOrder=1,
            PortAccuracy=.025,SetPortMinMaxTri=True,PortMinTri=d['port_min_triangles'],PortMaxTri=d['port_max_triangles'])
        contract.require(setup.update() is True,'ports-only setup setter refused')
        report['setup_setter_steps'].append({'step':'ports_only_update','state':'returned_true',
            'independent_native_readback':False})
        report['setups']={'ports_only':True,'solve_requested':False,'sweeps':[]}
    if source_contract is not None:
        setup.props['UseABCOnPort']=True
        contract.require(setup.update() is True,'PCB v2 explicit ABC-on-port setter refused')
        report['setup_setter_steps'].append({'step':'ABC_on_port_update','state':'returned_true',
            'independent_native_readback':False})
    complete();begin('native_source_observation')
    bindings=readback.construction_material_bindings(simir,backend,context)
    report['native_source_geometry']=readback.observe(hfss,simir,material_bindings=bindings,**({'source_contract':contract} if source_contract else {}))
    complete()
    report.update(schema='metaclaw.pcb-line-construction/1',source=deepcopy(d),
        physical_qualified=False,solve_performed=False,save_reopen_required=True)
    return report


def save_and_verify(hfss, simir, path, *, phase, material_bindings, source_contract=None):
    """Checkpoint only. Fresh reopen is performed and owned by the caller."""
    from pathlib import Path
    from . import pcb_line_readback as readback
    contract=source_contract or globals()['contract']
    contract.validate(simir)
    path=Path(path)
    contract.require(phase in ('saved_before_reopen','fresh_reopen_before_analyze','fresh_reopen_after_analyze'), 'explicit readback phase required')
    if phase=='saved_before_reopen':
        contract.require(not path.exists(),'new saved project path required')
        contract.require(hfss.save_project(str(path)) is True,'native save refused')
    contract.require(path.is_file() and 0<path.stat().st_size<=64*1024**2,'bounded saved project required')
    kwargs={'source_contract':contract}if source_contract else {}
    native=readback.observe(hfss,simir,material_bindings=material_bindings,**kwargs)
    return readback.verify_saved(path.read_bytes(),simir,native,phase=phase,**kwargs)
