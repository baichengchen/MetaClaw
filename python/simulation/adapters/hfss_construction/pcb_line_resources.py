"""Distinct source-bound PCB PortsOnly2D resource contract; no3D substitution."""
from . import pcb_line_contract as source, pcb_line_canonical as canonical
from . import quantities

SCHEMA = 'metaclaw.pcb-line-ports-only-resource-contract/1'
SCHEMA_LONG='metaclaw.pcb-line-ports-only-long-resource-contract/2'


def contract(case,*,long=False):
    source.require(type(long)is bool,'explicit closed resource variant required')
    if long or case in ('a2_e8_ports_refine_4k8k','a2_e8_ports_refine_8k16k','a2_e8_ports_refine_16k32k'):
        module=canonical.source_for({'metadata':{'pcb_line':{'schema':canonical.PORT_REFINEMENT_SCHEMA}}})
    else:
        module=canonical.source_for({'metadata':{'pcb_line':{'profile':'finite_copper_pcb_line_v2'}}}) if case.startswith('a') else source
    d=module.long_source(case)['metadata']['pcb_line']if long else module.declaration(case)
    source.require(d['modes'] == 3, 'PCB resource contract requires a ports-only source')
    return dict(schema=SCHEMA_LONG if long else SCHEMA,case=case,policy=module.PROFILE,frequency_hz=14.01e9,
        mode_roster=[f'Gamma({p}:{i})' for p in ('P1','P2') for i in (1,2,3)],
        tasks=1,allocated_cores=4,gpus=0,port_accuracy_percent=.025,
        triangle_refinement=dict(minimum=d['port_min_triangles'],maximum=d['port_max_triangles']),
        native_2d_convergence_required_separately=True,
        **(dict(port_operational_profile=d['port_operational_profile'])if long else{}))


def setup_policy(simir):
    plain = canonical.require_ports_only(simir)
    return canonical.setup_policy_for_study(plain['studies'][0])


def admitted_resource_setup(value, props):
    try:
        long=value.get('schema')==SCHEMA_LONG
        expected = contract(value['case'],long=long)
        from .quantities import source_values_equal
        bound=_bound(value['case'],long=long)
        return source_values_equal(expected,value) and source_values_equal(setup_policy(bound)['props'],props)
    except (ValueError,KeyError,TypeError):
        return False


def from_source(simir, *, excitation_count):
    plain = canonical.require_ports_only(simir)
    source.require(type(excitation_count) is int and excitation_count == 6, 'exact six PCB mode identities required')
    return contract(plain['metadata']['pcb_line']['case'],long=plain['metadata']['pcb_line'].get('schema')==canonical.PORT_REFINEMENT_SCHEMA_V3)


def assess(raw, *, expected_project, expected_design, expected_setup, expected_frequency, contract):
    from .port_only_resources import assess as parse_profile
    try:
        source.require(expected_setup == 'pcb_line' and quantities.quantities_equal('14.01GHz',expected_frequency,
            dimension='frequency',allow_unit_conversion=True), 'PCB setup/frequency differs')
        bound=_bound(contract['case'],long=contract.get('schema')==SCHEMA_LONG)
        source.require(admitted_resource_setup(contract,setup_policy(bound)['props']),
            'exact typed PCB2D resource contract required')
    except (ValueError,KeyError,TypeError) as error:
        return dict(accepted=False,observed={},errors=[str(error)],scientific_validation_verified=False)
    return parse_profile(raw,expected_project=expected_project,expected_design=expected_design,
        expected_setup=expected_setup,expected_frequency=expected_frequency,contract=contract)


def _bound(case,*,long=False):
    source.require(type(long)is bool,'explicit closed resource variant required')
    if long:return canonical.bind_port_refinement_long(case)
    if case in ('a2_e8_ports_refine_4k8k','a2_e8_ports_refine_8k16k','a2_e8_ports_refine_16k32k'):
        return canonical.bind_port_refinement(case)
    return canonical.bind_v2(case)if case.startswith('a')else canonical.bind(case)


def convergence(resource_solve, fresh_errors):
    profile = resource_solve.get('profile',{})
    return dict(accepted=False,native_2d_convergence_verified=False,
        native_port_adaptation_completed=profile.get('observed',{}).get('native_2d_process_completion_verified') is True,
        fresh_errors=list(fresh_errors),required_remaining_gate='Actual native per-port achieved DeltaZo/adaptation stopping evidence',
        no_3d_MaxDeltaS_substitution=True)
