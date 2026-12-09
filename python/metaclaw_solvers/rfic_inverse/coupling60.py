"""Candidate-bound physical60 EM/native-compact composition and frozen objectives.

This adapter dispatches no solver. It consumes complete already-extracted passive
EM and unchanged native compact terminal networks at the *same physical DC point*.
The existing augmented port/MNA implementation owns numerical composition. All
results remain ineligible for physical search/delivery until an independent raw
native-receipt importer is integrated. Explicit synthetic_test provenance makes
algebra fixtures usable without conflating them with physical evidence.
"""
from __future__ import annotations

from copy import deepcopy
import math
import numpy as np

from .contract60 import SPEC_SCHEMA, STUDY_ID, frozen_specification, validate_native_inputs, validate_scene, validate_specification
from .coupling import (CONVENTION, NetworkBlock, compose_networks, compose_local_networks,
    local_terminal_block, finite_array, frequencies, measured_network, validate_ports)
from .objectives import amplifier_metrics
from .technology60 import PDK_REVISION, model_limits, validate_operating_point

SCHEMA = "metahz.rfic60-coupled-result/1"
EM_SCHEMA = "metahz.rfic60-passive-network/1"
DEVICE_SCHEMA = "metahz.rfic60-native-device-network/1"
DC_SCHEMA = "metahz.rfic60-physical-dc/1"


def candidate_binding(scene):
    """Exact source-data binding without deriving identity from a mutable label."""
    checked = validate_scene(scene)
    keys = ("study_id", "candidate_id", "family_id", "revision", "parameters", "bias",
            "technology", "partition", "ports", "numerical_geometry", "domain")
    return {key: deepcopy(checked[key]) for key in keys}


def conditional_terminal_basis(scene, descriptor, *, pdk_root=None):
    """Reconcile physical contacts, complete native terminals and local sources.

    These are signed coordinate maps, not an interface calibration. Each compact
    has one redundant common potential; its reference current remains in the
    original native equations. Four external differential fixtures complete the
    sixteen independent sources. No physical return nodes are identified.
    """
    from .conditional_interface60 import validate_conditional_interface
    validate_conditional_interface(descriptor, scene, pdk_root=pdk_root)
    return _conditional_terminal_basis(scene, descriptor)


def _conditional_terminal_basis(scene, descriptor):
    """Internal algebra after exact descriptor validation by the public caller."""
    from .native60 import ORDERS
    names = tuple(descriptor['unique_caps'])
    ports = descriptor['ports']
    index = {name: i for i, name in enumerate(names)}
    incidence = np.zeros((len(names), len(ports)), dtype=np.int64)
    for col, port in enumerate(ports):
        incidence[index[port['positive_node']], col] = 1
        incidence[index[port['negative_node']], col] = -1
    if (incidence.shape != (26, 16) or np.linalg.matrix_rank(incidence) != 16
            or not np.array_equal(incidence, descriptor['source_incidence'])):
        raise ValueError('Complete signed rank-sixteen physical source incidence required')
    references = {'npn13G2': 'E', 'cap_rfcmim': 'TIE', 'rhigh': 'MINUS0', 'ptap1': 'TIE'}
    terminals, local, records = [], [], []
    for device in scene['partition']['devices']:
        order = ORDERS[device['model']]
        reference = references[device['model']]
        offset = len(terminals)
        terminals.extend((device['id'], t, device['terminals'][t]) for t in order)
        columns = []
        for terminal in order:
            if terminal == reference:
                continue
            columns.append(len(local))
            local.append((offset + order.index(terminal), offset + order.index(reference)))
        records.append(dict(device_id=device['id'], terminal_order=list(order),
            reference_terminal=reference, terminal_offset=offset, local_columns=columns))
    contact_native = np.zeros((26, len(terminals)), dtype=np.int64)
    for col, (_, _, node) in enumerate(terminals):
        contact_native[index[node], col] = 1
    native_local = np.zeros((len(terminals), len(local)), dtype=np.int64)
    for col, (positive, negative) in enumerate(local):
        native_local[positive, col] = 1
        native_local[negative, col] = -1
    if (len(terminals) != 18 or len(local) != 12 or np.linalg.matrix_rank(contact_native) != 18
            or np.linalg.matrix_rank(native_local) != 12):
        raise ValueError('All eighteen distinct compact terminals and twelve local coordinates required')
    desired = contact_native @ native_local
    # The declared source graph is a forest. Recover its exact integer map and
    # prove equality, rather than silently using an approximate pseudoinverse.
    mapped = np.linalg.lstsq(incidence.astype(float), desired, rcond=None)[0]
    projection = np.rint(mapped).astype(np.int64)
    if not np.array_equal(incidence @ projection, desired):
        raise ValueError('Native differential terminal space is not covered by physical sources')
    external_ids = ('RF_IN', 'RF_OUT', 'VBIAS', 'VCC')
    source_ids = [p['id'] for p in ports]
    external = np.eye(16, dtype=np.int64)[:, [source_ids.index(name) for name in external_ids]]
    complete = np.column_stack((projection, external))
    if np.linalg.matrix_rank(complete) != 16:
        raise ValueError('Compact and external coordinates do not span all physical sources')
    return dict(contact_ids=list(names), source_ids=source_ids,
        native_terminal_order=[dict(device_id=d, terminal=t, contact=n) for d,t,n in terminals],
        contact_source_incidence=incidence, contact_native_selection=contact_native,
        native_local_incidence=native_local, source_native_projection=projection,
        source_external_projection=external, external_coordinate_order=list(external_ids),
        devices=records, contact_count=26, native_terminal_count=18,
        native_local_rank=12, source_rank=16, coordinate_gauge_count=10,
        physical_returns_shortened=False, physical_interface_qualified=False)


def conditional_binding(scene, descriptor, *, pdk_root=None):
    """Bind the original scene and the separate conditional material/interface."""
    from .conditional_interface60 import validate_conditional_interface
    validate_conditional_interface(descriptor, scene, pdk_root=pdk_root)
    return dict(candidate=candidate_binding(scene), conditional_interface=deepcopy(descriptor))


def select_native_samples(device_networks, frequencies_hz):
    """Select exact retained native samples, never interpolate or extrapolate.

    This is an array selection, not a raw-receipt importer. The composer still
    validates every selected device against its unchanged native equations/DC.
    """
    wanted = _frequency_grid(frequencies_hz)
    if not isinstance(device_networks, list) or not device_networks:
        raise ValueError('Complete native device network list required')
    selected = []
    for network in device_networks:
        available = _frequency_grid(network.get('frequencies_hz'))
        if not set(wanted).issubset(set(available)):
            raise ValueError('Requested frequency has no exact retained native sample')
        indices = np.searchsorted(available, wanted)
        item = deepcopy(network)
        for key in ('voltage_basis_rms_V', 'current_basis_into_rms_A', 'Y_S'):
            values = finite_array(network.get(key), ndim=3)
            if values.shape[0] != len(available):
                raise ValueError('Native source frequency/array roster differs')
            item[key] = values[indices].copy()
        item['frequencies_hz'] = wanted.copy()
        item['frequency_selection'] = dict(method='exact_direct_samples',
            original_frequencies_hz=available.tolist(), indices=indices.tolist(),
            interpolation=False, raw_evidence_reopened_by_selection=False)
        selected.append(item)
    return selected


def _conditional_diagnostic(value, shape, bound, name, policy):
    """Record absent/failed evidence without turning it into a passing gate."""
    if policy == 'strict':
        array = _bounded_real(value, shape, 0., bound, name)
    elif value is None:
        return dict(status='unavailable', values=None, bound=bound,
                    passed=False, per_source_passed=None)
    else:
        # A missing observation is explicit None. NaNs, negative errors, wrong
        # shapes and infinities remain invalid input in diagnostic mode.
        array = _bounded_real(value, shape, 0., np.inf, name)
    passed = array <= bound
    return dict(status='passed' if passed.all() else 'failed', values=array,
                bound=bound, passed=bool(passed.all()), per_source_passed=passed)


def _conditional_substrate_mapping(scene, convention):
    """Declared AC terminal brackets on the same retained EM geometry.

    The two extra names in A are circuit coordinates, never electrodes. Ideal
    zero-AC branches preserve every original compact terminal/current equation
    even where BN and E share a potential. No DC re-biasing is implied.
    """
    if convention not in ('A', 'B', 'C'):
        raise ValueError('Conditional substrate convention must be A, B or C')
    devices = {d['id']: d for d in scene['partition']['devices']}
    connections = {d['id']: deepcopy(d['terminals']) for d in devices.values()}
    targets = {'Q1': devices['Q1']['terminals']['E'],
               'RSTAB': devices['TAP']['terminals']['TIE']}
    constraints, mappings = [], []
    for name, target in targets.items():
        electrode = devices[name]['terminals']['BN']
        terminal = 'CONDITIONAL_A_'+name+'_BN' if convention == 'A' else electrode
        connections[name]['BN'] = terminal
        if convention != 'B':
            constraints.append(dict(id='substrate_'+convention+'_'+name,
                kind='V', value=0., p=terminal, n=target))
        mappings.append(dict(device_id=name, terminal='BN', compact_node=terminal,
            existing_em_electrode=electrode, ac_short_to=target if convention != 'B' else None,
            em_electrode_state={'A': 'floating_unloaded', 'B': 'compact_connected',
                                'C': 'clamped_to_local_E' if name == 'Q1' else 'compact_connected'}[convention],
            constraint_scope=('relative_gauge_only_between_independent_source_trees' if name == 'RSTAB' and convention != 'B'
                              else 'local_Q1_terminal_constraint' if convention != 'B' else 'no_added_constraint'),
            effective_compact_BN_condition=('open' if name == 'RSTAB' and convention == 'A'
                else 'conditional_electrode_connected_as_B' if name == 'RSTAB' and convention == 'C'
                else 'local_E_clamp' if name == 'Q1' and convention != 'B' else 'conditional_electrode_connected')))
    assumptions = {
        'A': 'Q1 BN clamped to E; RSTAB compact BN open; existing BN electrodes float.',
        'B': 'Compact BN connects to the retained conditional EPI/substrate electrodes.',
        'C': 'Q1 electrode and BN clamped to E; RSTAB connection physics is unchanged from B.'}
    limitations = {
        'A': 'The RSTAB-to-TAP equation selects a relative gauge and carries zero current; it does not ground RSTAB. Retained floating metal still perturbs EPI.',
        'B': 'Engineering electrode geometry may double-count silicon impedance already inside the compact model.',
        'C': 'Only Q1 has the artificial local-E clamp. The RSTAB-to-TAP link is gauge-only; this is not a physical grounded-substrate extreme.'}
    return dict(member=convention, assumption=assumptions[convention],
        limitation=limitations[convention], mappings=mappings,
        native_terminal_connections=connections, ac_constraints=constraints,
        label_revision='source_tree_semantics_v2',
        cross_tree_RSTAB_TAP_link='Relative gauge only; a single link between independent terminal-incidence trees carries zero current.',
        dc_policy='Unchanged retained native DC point; this is an AC terminal-mapping bracket only.',
        physical_electrodes_added=False, physical_interface_qualified=False)


def _source_voltage_gauges(descriptor):
    """Original EM source components, before any gauge-only bracket links."""
    pairs = [(p['positive_node'], p['negative_node']) for p in descriptor['ports']]
    adjacent = {}
    for a,b in pairs:
        adjacent.setdefault(a,set()).add(b); adjacent.setdefault(b,set()).add(a)
    unseen = set(adjacent); groups = []
    while unseen:
        pending = [min(unseen)]; nodes = set()
        while pending:
            node = pending.pop()
            if node not in nodes:
                nodes.add(node); pending.extend(adjacent[node]-nodes)
        unseen -= nodes
        groups.append(dict(datum=next(b for a,b in pairs if b in nodes), nodes=sorted(nodes)))
    return groups


def evaluate_conditional(scene, specification, descriptor, passive, device_networks,
                         reduction, dc, *, incident_waves=None, gate_policy='strict',
                         substrate_convention='B', pdk_root=None):
    """Execute the existing MNA on the explicit conditional sixteen-port domain.

    No legacy calibrated-interface flags are fabricated. This result remains
    conditional even when the original numerical equations and RF targets pass.
    Raw native DC is reopened; native AC and EM process provenance, spatial
    convergence and physical reference calibration remain separate obligations.
    ``record`` permits partial frequency coverage and explicitly absent/failed
    current/power diagnostics; it never relaxes residual, coherence, passivity,
    original native terminal equations or any qualification threshold.
    """
    from .conditional_native_bias60 import validate_native_point
    from .native60 import ORDERS, verify_basis, _frequencies
    from .fem_apf60 import S1_PROFILE, coherent_weights
    if gate_policy not in ('strict', 'record'):
        raise ValueError('Conditional gate policy must be strict or record')
    spec = _specification(specification)
    binding = conditional_binding(scene, descriptor, pdk_root=pdk_root)
    basis = _conditional_terminal_basis(scene, descriptor)
    substrate = _conditional_substrate_mapping(scene, substrate_convention)
    if (passive.get('binding') != binding or passive.get('source_profile') != S1_PROFILE
            or passive.get('convention') != CONVENTION
            or passive.get('current_direction') != 'into_passive'
            or passive.get('port_ids') != basis['source_ids']):
        raise ValueError('Passive extraction differs from exact conditional geometry/source binding')
    f = _frequency_grid(passive.get('frequencies_hz'))
    _frequencies(f)
    voltage = finite_array(passive.get('voltage_basis_rms_V'), ndim=3)
    current = finite_array(passive.get('current_basis_into_rms_A'), ndim=3)
    if voltage.shape != (len(f),16,17) or current.shape != voltage.shape:
        raise ValueError('All sixteen basis columns and the separately solved coherent column required')
    residual = _bounded_real(passive.get('original_equation_residual'),(len(f),17),0.,1e-10,'Original EM residual')
    current_gate = _conditional_diagnostic(passive.get('source_current_relative_error'),
        (len(f),17), .01, 'Independent source current', gate_policy)
    power_gate = _conditional_diagnostic(passive.get('power_balance_relative_error'),
        (len(f),17), spec['tolerances']['passive_power_relative_max'], 'Conditional passive power diagnostic', gate_policy)
    power_scope = passive.get('power_evidence_scope', 'supplied_conditional_power_diagnostic_without_field_integral_qualification')
    power_gate.update(evidence_scope=power_scope, power_field_integral_crosscheck_verified=False,
                      qualifies_RF60_PASSIVE_POWER=False)
    weights = coherent_weights(profile=S1_PROFILE)
    for array in (voltage, current):
        expected = array[:,:,:16] @ weights
        scale = np.maximum(np.linalg.norm(array[:,:,:16],axis=(1,2))*np.linalg.norm(weights),np.finfo(float).tiny)
        error = np.linalg.norm(array[:,:,16]-expected,axis=1)/scale
        if (not np.isfinite(expected).all() or not np.isfinite(scale).all()
                or not np.isfinite(error).all() or np.any(error > 1e-10)):
            raise ValueError('Separately solved coherent terminal response disagrees with its fixed source basis')
    measured = measured_network(voltage[:,:,:16],current[:,:,:16],50.)
    sigma = np.linalg.svd(measured['S'],compute_uv=False).max(axis=1)
    if np.any(sigma > 1+1e-8):
        raise ValueError('Original conditional passive extraction violates passivity')
    validate_native_point(scene, reduction, dc, pdk_root=pdk_root)
    ports = descriptor['ports']
    pairs = [(p['positive_node'],p['negative_node']) for p in ports]
    blocks = [NetworkBlock('physical_em',pairs,'S',measured['S'])]
    devices = scene['partition']['devices']
    if (not isinstance(device_networks,list) or len(device_networks) != len(devices)
            or [r.get('device_id') for r in device_networks] != [d['id'] for d in devices]):
        raise ValueError('All six original native compact blocks required in original order')
    mappings = []
    for device, response, mapping in zip(devices,device_networks,basis['devices']):
        order = ORDERS[device['model']]
        if (response.get('model') != device['model'] or response.get('parameters') != device['parameters']
                or response.get('terminal_order') != [t.lower() for t in order]
                or response.get('pdk_revision') != PDK_REVISION
                or response.get('native_model_statements_unchanged') is not True
                or response.get('convention') != CONVENTION or response.get('current_direction') != 'into_block'
                or response.get('operating_point') != dc['devices'][device['id']]
                or not np.array_equal(_frequency_grid(response.get('frequencies_hz')),f)):
            raise ValueError('Native compact/DC/model/terminal/frequency binding differs')
        v = finite_array(response.get('voltage_basis_rms_V'),ndim=3)
        y = finite_array(response.get('Y_S'),ndim=3)
        i = finite_array(response.get('current_basis_into_rms_A'),ndim=3)
        if v.shape != (len(f),len(order),len(order)) or y.shape != v.shape or i.shape != v.shape:
            raise ValueError('Complete original native independent terminal observations required')
        verify_basis(v,i)
        if not np.array_equal(y,i):
            raise ValueError('Native Y differs from the original unit-voltage current measurements')
        connected = substrate['native_terminal_connections'][device['id']]
        names = [connected[t] for t in order]
        reference = mapping['reference_terminal']
        block = local_terminal_block('compact_'+device['id'],names,y,reference_terminal=connected[reference])
        blocks.append(block)
        mappings.append((block.id,order,order.index(reference),y))
    by_id = {p['id']:p for p in ports}
    fixtures = [dict(id='supply_'+name,kind='V',value=0.,p=by_id[name]['positive_node'],n=by_id[name]['negative_node']) for name in ('VCC','VBIAS')]
    fixtures.extend(substrate['ac_constraints'])
    external = [(by_id[name]['positive_node'],by_id[name]['negative_node']) for name in ('RF_IN','RF_OUT')]
    if incident_waves is None:
        incident_waves = np.zeros((len(f),2),complex);incident_waves[:,0]=np.sqrt(1e-6)
    composed = compose_local_networks(f,blocks,fixtures,external,reference_ohm=spec['reference_ohm'],incident_waves=incident_waves)
    native_observations = {}
    for name,order,reference,y in mappings:
        kept = [i for i in range(len(order)) if i != reference]
        v = np.zeros((len(f),len(order),2),complex);i = np.zeros_like(v)
        v[:,kept] = composed['interfaces'][name]['voltage_rms_V']
        i[:,kept] = composed['interfaces'][name]['current_into_rms_A']
        i[:,reference] = -i[:,kept].sum(axis=1)
        observed = y @ v
        scale = np.maximum(np.linalg.norm(y,axis=(1,2))[:,None]*np.linalg.norm(v,axis=1)+np.linalg.norm(observed,axis=1),np.finfo(float).tiny)
        error = np.linalg.norm(i-observed,axis=1)/scale
        if (not np.isfinite(observed).all() or not np.isfinite(scale).all()
                or not np.isfinite(error).all() or np.any(error > 1e-10)):
            raise ValueError('Original full native terminal equations fail after local composition')
        native_observations[name] = dict(terminal_order=order,voltage_relative_rms_V=v,
            current_into_rms_A=i,original_current_into_rms_A=observed,relative_residual=error)
    required = np.asarray(spec['optimization_frequencies_hz'], float)
    coverage_complete = set(required).issubset(set(f))
    metrics = (objective_metrics(spec,f,composed['S'],dc['total_supply_power_W'])
               if gate_policy == 'strict' or coverage_complete else None)
    numerical_spec = {**spec['targets'], 'normalization': {
        'gain_dB': 1., 'reflection_dB': 1., 'mu': .05, 'DC_power_W': .04}}
    sampled = amplifier_metrics(f,composed['S'],dc['total_supply_power_W'],numerical_spec)
    return dict(schema=SCHEMA,binding=binding,status='conditional_composition_complete_physical_admission_pending',
        specification=deepcopy(spec),terminal_basis=basis,frequencies_hz=f,S=composed['S'],metrics=metrics,
        sampled_metrics=sampled, metrics_status='computed' if metrics is not None else 'deferred_incomplete_frozen_frequency_coverage',
        missing_optimization_frequencies_hz=[float(x) for x in required if x not in set(f)],
        gate_policy=gate_policy, substrate_mapping=substrate,
        local_voltage_gauges=deepcopy(composed['local_voltage_gauges']),
        original_source_voltage_gauges=_source_voltage_gauges(descriptor),
        gauge_scope='local_voltage_gauges lists the actual composed coordinate origins. original_source_voltage_gauges lists the unlinked EM source components and their original datums; these datums need not remain zero after an A/C gauge-only link. Physical differential voltages are defined only within each original source component; cross-component differences and gauge-only RSTAB-to-TAP links are not physical impedances or grounded returns.',
        power_evidence_scope=power_scope, power_field_integral_crosscheck_verified=False,
        qualifies_RF60_PASSIVE_POWER=False,
        qualification_diagnostics=dict(source_current=current_gate, passive_power=power_gate),
        composed=composed,native_terminal_observations=native_observations,dc_power_W=dc['total_supply_power_W'],
        original_equation_residual=residual,source_current_relative_error=current_gate['values'],
        passive_power_balance_relative_error=power_gate['values'],passive_sigma_max=sigma,
        internal_reference_resistances_are_wave_coordinates_only=True,
        eligible=False,qualification_passed=False,native_evidence_verified=False,physical_interface_qualified=False,
        independent_hfss_verification=False,physical_field_qualification=False,
        admission_pending=['Independent native EM/AC receipt import','Spatial convergence','Field-integral power at a converged level','Calibrated compact/substrate reference planes','Same-candidate HFSS','Installed reproduction'])


def evaluate_conditional_bracket(scene, specification, descriptor, passive,
                                 device_networks, reduction, dc, *,
                                 incident_waves=None, gate_policy='strict', pdk_root=None):
    """Evaluate all three declared AC substrate maps on one passive network.

    Report sensitivity only: no available BN spread can replace numerical
    uncertainty, identifying substrate data or the original physical gates.
    """
    members = {member: evaluate_conditional(scene, specification, descriptor,
        passive, device_networks, reduction, dc, incident_waves=incident_waves,
        gate_policy=gate_policy, substrate_convention=member, pdk_root=pdk_root) for member in ('A', 'B', 'C')}
    scattering = np.stack([result['S'] for result in members.values()])
    gain = 20*np.log10(np.maximum(abs(scattering[:, :, 1, 0]), 1e-15))
    return dict(schema='metahz.rfic60-conditional-substrate-bracket/1',
        members=members, frequencies_hz=members['B']['frequencies_hz'],
        maximum_pairwise_absolute_S_difference=np.max(abs(scattering[:, None]-scattering[None, :]), axis=(0, 1)),
        gain_spread_dB=np.ptp(gain, axis=0),
        numerical_uncertainty_available=False, robust_to_bn=None,
        robustness_rule='Every member must meet a target with margin exceeding numerical uncertainty; unavailable uncertainty cannot establish robustness.',
        eligible=False, qualification_passed=False, physical_interface_qualified=False)


def _bound(value, binding, schema):
    if not isinstance(value, dict) or value.get("schema") != schema or value.get("binding") != binding:
        raise ValueError("Response is not bound to the exact candidate, bias, physical ports and ownership")


def _positive_real(value, shape, name):
    if np.iscomplexobj(value):
        raise ValueError(name + " must be real")
    array = np.asarray(value, float)
    if array.shape != shape or not np.isfinite(array).all() or np.any(array <= 0):
        raise ValueError(name + " requires complete positive finite values")
    return array


def _frequency_grid(value):
    if np.iscomplexobj(value):
        raise ValueError("Physical frequencies must be real")
    return frequencies(value)


def _bounded_real(value, shape, lower, upper, name):
    if np.iscomplexobj(value):
        raise ValueError(name + " must be real")
    array = np.asarray(value, float)
    if (array.shape != shape or not np.isfinite(array).all()
            or np.any(array < lower) or np.any(array > upper)):
        raise ValueError(name + " is incomplete, nonfinite or exceeds the fixed bound")
    return array


def _provenance(value, *, engine=None):
    p = value.get("provenance", {})
    if not isinstance(p, dict):
        raise ValueError("Explicit physics provenance mapping required")
    if p.get("kind") == "synthetic_test":
        if not isinstance(p.get("description"), str) or not p["description"].strip():
            raise ValueError("Synthetic fixtures require an explicit description")
        return "synthetic_test"
    if (p.get("kind") != "native" or p.get("completed") is not True or p.get("exit_code") != 0
            or not isinstance(p.get("execution_id"), str) or not p["execution_id"]
            or not isinstance(p.get("artifacts"), list) or not p["artifacts"]
            or any(not isinstance(x, str) or not x.strip() for x in p["artifacts"])):
        raise ValueError("Complete native execution identity and retained artifacts are required")
    if engine is not None and p.get("engine") not in engine:
        raise ValueError("Unexpected native physics engine")
    return "native"


def _checks(value, names, candidate_id):
    checks = value.get("checks", {})
    if not isinstance(checks, dict):
        raise ValueError("Explicit physics checks mapping required")
    for name in names:
        item = checks.get(name, {})
        if (not isinstance(item, dict) or item.get("status") != "passed" or item.get("candidate_id") != candidate_id
                or not isinstance(item.get("evidence"), list) or not item["evidence"]
                or any(not isinstance(x, str) or not x.strip() for x in item["evidence"])):
            raise ValueError("Missing candidate-bound physics evidence: " + name)


def _specification(spec):
    return validate_specification(spec)


def objective_metrics(specification, frequency_hz, scattering, dc_power_W):
    """Frozen feasibility-first metrics; calculation alone is not qualification."""
    spec = _specification(specification)
    f = _frequency_grid(frequency_hz)
    s = finite_array(scattering, ndim=3)
    if s.shape != (len(f), 2, 2):
        raise ValueError("Full complex external two-port required")
    required = np.asarray(spec["optimization_frequencies_hz"], float)
    if not set(required).issubset(set(f)):
        raise ValueError("All five frozen 58-62 GHz evaluation frequencies are required")
    if isinstance(dc_power_W, (bool, np.bool_)) or not isinstance(dc_power_W, (float, int, np.floating)) or not math.isfinite(dc_power_W) or dc_power_W < 0:
        raise ValueError("Actual nonnegative total quiescent supply power required")
    numerical_spec = {**spec["targets"], "normalization": {
        "gain_dB": 1., "reflection_dB": 1., "mu": .05, "DC_power_W": .04}}
    band = (f >= spec["operating_band_hz"][0]) & (f <= spec["operating_band_hz"][1])
    operating = amplifier_metrics(f[band], s[band], dc_power_W, numerical_spec)
    stability_spec = spec.get("stability", {})
    admitted = stability_spec.get("admitted_evaluation_frequencies_hz", [])
    evidence = stability_spec.get("evidence")
    covered = bool(stability_spec.get("status") == "admitted" and admitted
                   and isinstance(evidence, list) and evidence
                   and all(isinstance(x, str) and x.strip() for x in evidence)
                   and set(admitted).issubset(set(f)))
    if admitted:
        declared = _frequency_grid(admitted)
        if not set(required).issubset(set(declared)):
            raise ValueError("Admitted stability coverage must include the entire operating set")
    # Always compute sampled stability for feedback, even while broader joint
    # EM/device coverage remains pending. This never admits extrapolation.
    full = amplifier_metrics(f, s, dc_power_W, numerical_spec)
    defined = full["stability_defined"]
    stable = bool(defined and full["minimum_mu"] >= 1 and full["minimum_mu_prime"] >= 1)
    margin_pass = bool(defined and full["minimum_mu"] >= spec["targets"]["mu_min"]
                       and full["minimum_mu_prime"] >= spec["targets"]["mu_prime_min"])
    violations = [v for row in operating["frequencies"] for v in row["violations"].values() if v is not None]
    if defined:
        violations.extend([max(0., (spec["targets"]["mu_min"] - full["minimum_mu"]) / .05),
                           max(0., (spec["targets"]["mu_prime_min"] - full["minimum_mu_prime"]) / .05)])
    return dict(operating=operating, stability_samples=full["frequencies"],
        sampled_stability_defined=defined, sampled_stable=stable,
        stability_margin_pass=margin_pass, admitted_stability_covered=covered,
        feasible=bool(operating["feasible"] and margin_pass and covered),
        worst_normalized_violation=max(violations),
        mean_squared_normalized_violation=float(np.mean(np.square(violations))),
        coverage="Directly evaluated frequency samples; no global or nonlinear oscillation proof")


def feasibility_rank(metrics):
    """Valid constraint failures can guide search, without gain compensation.

    Defined unstable samples are a measured constraint violation, not missing
    physics. Rejecting them here prevents the controller from improving an
    unstable seed. Undefined or unadmitted coverage still cannot be ranked.
    """
    if (not metrics.get("sampled_stability_defined")
            or not metrics.get("admitted_stability_covered")):
        raise ValueError("Undefined or unadmitted stability cannot enter ranking")
    operating = metrics["operating"]
    if metrics["feasible"]:
        if not metrics.get('sampled_stable') or not metrics.get('stability_margin_pass'):
            raise ValueError('Feasible ranking requires the unchanged stability margin')
        return (0, 0., 0., -operating["minimum_gain_dB"], operating["dc_power_W"])
    # Gain is not a tie-breaker while constraints remain violated.
    return (1, metrics["worst_normalized_violation"], metrics["mean_squared_normalized_violation"],
            0., operating["dc_power_W"])


def rank_candidate(result):
    if (result.get("schema") != SCHEMA or result.get("eligible") is not True
            or result.get("native_evidence_verified") is not True or result.get("evidence_scope") != "native"):
        raise ValueError("Only admitted same-candidate physical results may be ranked")
    return feasibility_rank(result["metrics"])


def _dc_admission(scene, dc, binding, scope):
    _bound(dc, binding, DC_SCHEMA)
    if _provenance(dc, engine={"ngspice47"}) != scope:
        raise ValueError("Mixed synthetic/native physics provenance")
    if (dc.get("network_scope") != "candidate_physical_dc_connections_and_resistance"
            or dc.get("bias") != scene["bias"] or not isinstance(dc.get("id"), str) or not dc["id"]
            or dc.get("ambient_temperature_C") != scene["bias"].get("temperature_C")):
        raise ValueError("Candidate-specific physical DC operating point required; a device screen cannot transfer")
    supplies = dc.get("supplies")
    if not isinstance(supplies, list) or not supplies:
        raise ValueError("All quiescent supplies must be retained")
    expected = {"VCC": "collector_supply_V", "VBIAS": "base_bias_supply_V"}
    ports = {p["id"]: p for p in scene["ports"]}
    potentials = dc.get("node_voltages_V", {})
    scene_nodes = {p[k] for p in scene["ports"] for k in ("positive_node", "negative_node")}
    if (not isinstance(potentials, dict) or set(potentials) != scene_nodes
            or any(type(x) not in (int, float) or not math.isfinite(x) for x in potentials.values())):
        raise ValueError("Physical DC receipt requires finite potentials at every canonical port node")
    names = set()
    power = 0.
    for supply in supplies:
        if not isinstance(supply, dict) or not isinstance(supply.get("id"), str) or supply["id"] in names:
            raise ValueError("Unique supply identities required")
        names.add(supply["id"])
        if supply["id"] not in expected or supply["id"] not in ports:
            raise ValueError("Only the complete declared VCC and VBIAS supplies are admitted")
        port = ports[supply["id"]]
        if any(supply.get(k) != port[k] for k in ("positive_node", "negative_node")):
            raise ValueError("DC supply terminals differ from the physical supply port")
        validate_ports([(supply.get("positive_node"), supply.get("negative_node"))])
        v, i = supply.get("voltage_V"), supply.get("current_into_source_A")
        if any(type(x) not in (int, float) or not math.isfinite(x) for x in (v, i)):
            raise ValueError("Actual finite voltage/current of every DC supply required")
        target = scene["bias"].get(expected[supply["id"]])
        if type(target) not in (int, float) or not math.isfinite(target) or v != target:
            raise ValueError("DC supply voltage differs from the candidate bias")
        if not math.isclose(v, potentials[supply["positive_node"]] - potentials[supply["negative_node"]], abs_tol=1e-10, rel_tol=1e-10):
            raise ValueError("Supply voltage differs from the physical DC node potentials")
        power += -v * i
    if names != set(expected):
        raise ValueError("All VCC and VBIAS quiescent supply currents must be retained")
    if power < 0 or not math.isfinite(power):
        raise ValueError("Net quiescent supplied power must be nonnegative")
    if scope == "native":
        _checks(dc, ("physical_dc_network", "native_operating_point"), scene["candidate_id"])
    return power, supplies


def _composition_basis(scene, manifest):
    """Select coordinates without rewriting a checked canonical layout."""
    from .design60 import LOCAL_ACCESS_REVISION
    if manifest is not None:
        from .interface60 import validate_composition_manifest
        checked = validate_composition_manifest(manifest,scene)
        return checked['port_basis'], {row['device_id']:row['reference_terminal']
            for row in checked['devices']}, checked
    if scene.get('revision') == LOCAL_ACCESS_REVISION:
        raise ValueError('Checked local-access layout requires its explicit composition manifest')
    return scene['partition'].get('port_basis','global_terminal_voltages'), {
        d['id']:d.get('reference_terminal') for d in scene['partition'].get('devices',[])}, None


def evaluate_coupled(scene, specification, passive, device_networks, dc, *,
                     external_port_ids=("RF_IN", "RF_OUT"), incident_waves=None,
                     composition_manifest=None):
    """Compose full physical multiports without silently grounding shared returns.

    Each device_network envelope includes the unchanged native Y and complete
    independent voltage/current measurements, exact PDK terminal order, source
    model revision/parameters, and a reference to this candidate's actual DC id.
    Explicit DC supply AC terminations live at external scene ports. There is no
    arbitrary ideal matching-element argument or alternate active model.
    """
    spec = _specification(specification)
    binding = candidate_binding(scene)
    basis_kind, local_references, checked_composition = _composition_basis(scene,composition_manifest)
    if checked_composition is not None and list(external_port_ids)!=checked_composition['external_port_ids']:
        raise ValueError('External ports differ from the checked local composition manifest')
    if scene["bias"].get("temperature_C") != spec["temperature_C"]:
        raise ValueError("Candidate ambient temperature differs from the frozen specification")
    _bound(passive, binding, EM_SCHEMA)
    scope = _provenance(passive, engine={"PNGF", "HFSS"})
    if scope == "native":
        validate_native_inputs(scene, purpose="verification")
        _checks(passive, ("complete_passive_layout", "finite_material_loss", "terminal_normalization",
                         "compact_ownership", "reference_planes", "passive_power"), scene["candidate_id"])
    if passive.get("convention") != CONVENTION or passive.get("current_direction") != "into_passive":
        raise ValueError("Passive EM phase/current convention differs")
    f = _frequency_grid(passive.get("frequencies_hz"))
    ports = scene["ports"]
    ids = [p["id"] for p in ports]
    if passive.get("port_ids") != ids:
        raise ValueError("Complete ordered physical EM port basis required")
    count = len(ports)
    references = _positive_real(passive.get("reference_ohm"), (count,), "EM references")
    if not np.array_equal(references, [p["reference_ohm"] for p in ports]):
        raise ValueError("EM reference resistances differ from physical port definitions")
    s = finite_array(passive.get("S"), ndim=3)
    if s.shape != (len(f), count, count):
        raise ValueError("All independently extracted EM scattering entries required")
    residual = _bounded_real(passive.get("original_equation_residual"), (len(f), count), 0., 1e-10, "EM original equation residual")
    conditions = _bounded_real(passive.get("source_basis_condition"), (len(f),), 1., 1e12, "EM conditioned source basis")
    sigma = np.linalg.svd(s, compute_uv=False).max(axis=1)
    if np.any(sigma > 1 + 1e-8):
        raise ValueError("The extracted passive EM network is active")
    observed = measured_network(passive.get("voltage_basis_rms_V"), passive.get("current_basis_into_rms_A"), references)
    if (observed["S"].shape != s.shape or not np.allclose(observed["S"], s, rtol=1e-10, atol=1e-12)
            or not np.allclose(observed["condition"], conditions, rtol=1e-8, atol=1e-8)):
        raise ValueError("EM S/condition differs from the complete measured voltage/current basis")
    power_error = _bounded_real(passive.get("power_balance_relative_error"), (len(f), count),
                                0., spec["tolerances"]["passive_power_relative_max"], "EM field power balance")
    if len(external_port_ids) != 2 or len(set(external_port_ids)) != 2 or any(p not in ids for p in external_port_ids):
        raise ValueError("Two distinct canonical external physical ports required")
    external = [ports[ids.index(p)] for p in external_port_ids]
    if [p["reference_ohm"] for p in external] != spec["reference_ohm"]:
        raise ValueError("External fixture references differ from the frozen 50-ohm specification")
    # One datum fixes the global voltage gauge. Every other return/BN is kept
    # independent; Y's row/column charge checks make device reference invariant.
    datum = external[0]["negative_node"]
    node = lambda name: "0" if name == datum else name
    scene_nodes = {p[key] for p in ports for key in ("positive_node", "negative_node")}
    if "0" in scene_nodes and datum != "0":
        raise ValueError("Canonical node 0 may only designate the chosen single voltage datum")
    em_pairs = [(node(p["positive_node"]), node(p["negative_node"])) for p in ports]
    blocks = [NetworkBlock("physical_em", em_pairs, "S", s, reference_ohm=references)]
    dc_power, supplies = _dc_admission(scene, dc, binding, scope)
    devices = scene["partition"].get("devices", [])
    if (not isinstance(devices, list) or not devices or any(not isinstance(d, dict) or d.get("ownership") != "unchanged_pdk_compact" or d.get("fields_in_interior") is not False for d in devices)
            or any(not isinstance(d.get("id"), str) or not d["id"] for d in devices)
            or len({d["id"] for d in devices}) != len(devices)):
        raise ValueError("Explicit unchanged compact ownership of every partition device required")
    if not isinstance(device_networks, list) or len(device_networks) != len(devices) or any(not isinstance(d, dict) for d in device_networks):
        raise ValueError("Every compact device, including passive devices, needs its native response")
    supplied = {d.get("device_id"): d for d in device_networks}
    if len(supplied) != len(device_networks) or set(supplied) != {d["id"] for d in devices}:
        raise ValueError("Missing or repeated compact device response")
    dc_devices = dc.get("devices", {})
    if set(dc_devices) != {d["id"] for d in devices}:
        raise ValueError("DC receipt does not cover the complete compact partition")
    if basis_kind not in ('global_terminal_voltages', 'per_device_differential'):
        raise ValueError('Unknown compact voltage-coordinate basis')
    local_basis = basis_kind == 'per_device_differential'
    local_compacts = {}
    for device in devices:
        response = supplied[device["id"]]
        _bound(response, binding, DEVICE_SCHEMA)
        if _provenance(response, engine={"ngspice47"}) != scope:
            raise ValueError("Mixed synthetic/native physics provenance")
        if (response.get("model") != device["model"] or response.get("parameters") != device["parameters"]
                or response.get("pdk_revision") != PDK_REVISION or response.get("model_unchanged") is not True
                or scene["technology"].get("pdk_revision") != PDK_REVISION
                or response.get("dc_id") != dc["id"] or response.get("convention") != CONVENTION
                or response.get("current_direction") != "into_block"):
            raise ValueError("Native model, DC, terminal convention or pinned PDK binding differs")
        order = response.get("terminal_order")
        terminals = device["terminals"]
        if (not isinstance(order, list) or any(not isinstance(t, str) for t in order) or len(order) != len(terminals)
                or {t.upper() for t in order} != set(terminals) or len(set(order)) != len(order)):
            raise ValueError("Complete explicit native-to-PDK terminal order required")
        if device["model"] == "npn13G2" and order != ["c", "b", "e", "bn"]:
            raise ValueError("Unchanged transistor requires native c,b,e,bn terminal order")
        mapped = [terminals[t.upper()] for t in order]
        if any(n not in scene_nodes for n in mapped) or len(set(mapped)) != len(mapped):
            raise ValueError("Every compact terminal, including BN, needs its distinct admitted physical EM node")
        if datum in mapped:
            raise ValueError("Compact terminal must retain its independent physical node instead of the external voltage datum")
        if not np.array_equal(_frequency_grid(response.get("frequencies_hz")), f):
            raise ValueError("Compact and passive frequency sets differ; interpolation is not admitted")
        if not model_limits()["measured_frequency_coverage_Hz"][0] <= f.min() <= f.max() <= model_limits()["measured_frequency_coverage_Hz"][1]:
            raise ValueError("Native model frequency range is outside the reviewed coverage")
        size = len(order)
        y = finite_array(response.get("Y_S"), ndim=3)
        voltage = finite_array(response.get("voltage_basis_rms_V"), ndim=3)
        current = finite_array(response.get("current_basis_into_rms_A"), ndim=3)
        if any(x.shape != (len(f), size, size) for x in (y, voltage, current)):
            raise ValueError("Full independently measured compact terminal matrices required")
        if not np.allclose(voltage, np.eye(size)[None], rtol=0, atol=1e-12):
            raise ValueError("Native independent terminal-voltage excitation basis incomplete")
        scale = np.maximum(np.linalg.norm(y, axis=(1, 2)), np.finfo(float).tiny)
        if (np.any(np.linalg.norm(current - y @ voltage, axis=(1, 2)) / scale > 1e-10)
                or np.any(np.linalg.norm(y.sum(axis=1), axis=1) / scale > 1e-7)
                or np.any(np.linalg.norm(y.sum(axis=2), axis=1) / scale > 1e-7)):
            raise ValueError("Native terminal relation, electrical KCL or gauge invariance failed")
        point = dc_devices[device["id"]]
        if response.get("operating_point") != point:
            raise ValueError("Native linearization does not reproduce this candidate's physical DC point")
        volts = point.get("terminal_voltages_V", {})
        currents = point.get("terminal_currents_into_A", {})
        if set(volts) != set(terminals) or set(currents) != set(terminals):
            raise ValueError("Every compact DC terminal voltage and current is required")
        if not np.isfinite(list(volts.values()) + list(currents.values())).all():
            raise ValueError("Nonfinite compact DC terminal observations")
        if any(not math.isclose(volts[t], dc["node_voltages_V"][n], abs_tol=1e-10, rel_tol=1e-10) for t, n in terminals.items()):
            raise ValueError("Compact terminal DC voltage differs from its shared physical node potential")
        if abs(sum(currents.values())) > 1e-10:
            raise ValueError("Compact DC terminal KCL failed")
        if device["model"] == "npn13G2":
            validate_operating_point(dict(vbe_V=volts["B"]-volts["E"], vce_V=volts["C"]-volts["E"],
                collector_current_A=currents["C"], temperature_C=point.get("temperature_C")), nx=device["parameters"].get("Nx"))
            if device["parameters"].get("selft") != 1 or device["parameters"].get("Ny") != 1:
                raise ValueError("Frozen native self-heating and device multiplicity conventions required")
        if local_basis:
            reference = local_references[device['id']]
            if reference not in terminals:
                raise ValueError('Every local compact block requires its explicit native reference_terminal')
            reference_node = node(terminals[reference])
            block = local_terminal_block('compact_' + device['id'], [node(n) for n in mapped], y,
                                         reference_terminal=reference_node)
            blocks.append(block)
            local_compacts[block.id] = dict(terminal_order=order, nodes=[node(n) for n in mapped],
                                           reference_index=mapped.index(terminals[reference]), native_y=y)
        else:
            blocks.append(NetworkBlock("compact_" + device["id"], [(node(n), "0") for n in mapped], "Y", y))
    fixtures = []
    for supply in supplies:
        p, n = supply["positive_node"], supply["negative_node"]
        if p not in scene_nodes or n not in scene_nodes:
            raise ValueError("Supply must terminate at an admitted physical cell interface")
        termination = supply.get("ac_termination")
        if (not isinstance(termination, dict) or set(termination) != {"kind", "value"}
                or termination["kind"] not in ("V", "R")
                or type(termination["value"]) not in (int, float)
                or not math.isfinite(termination["value"])
                or (termination["kind"] == "V" and termination["value"] != 0)
                or (termination["kind"] == "R" and termination["value"] <= 0)):
            raise ValueError("Explicit external supply AC termination required")
        fixtures.append(dict(id="supply_" + supply["id"], p=node(p), n=node(n), **termination))
    ext_pairs = [(node(p["positive_node"]), node(p["negative_node"])) for p in external]
    if incident_waves is None:
        incident_waves = np.zeros((len(f), 2), complex)
        incident_waves[:, 0] = np.sqrt(1e-6)
    composer = compose_local_networks if local_basis else compose_networks
    composed = composer(f, blocks, fixtures, ext_pairs, reference_ohm=spec["reference_ohm"],
                        incident_waves=incident_waves, condition_limit=1e12)
    # Retain every compact current, including the redundant reference current;
    # local voltages are explicitly relative to that device's selected terminal.
    terminal_observations = {}
    for name, mapping in local_compacts.items():
        reference = mapping['reference_index']; count = len(mapping['nodes'])
        kept = [i for i in range(count) if i != reference]
        source = composed['interfaces'][name]
        v = np.zeros((len(f), count, 2), complex); i = np.zeros_like(v)
        v[:, kept] = source['voltage_rms_V']; i[:, kept] = source['current_into_rms_A']
        i[:, reference] = -i[:, kept].sum(axis=1)
        # Reducing a local basis must not hide the discarded native row. Check
        # every original terminal and independently driven external column.
        native_y = mapping['native_y']
        original_i = native_y @ v
        scale = (np.linalg.norm(native_y, axis=(1, 2))[:, None] * np.linalg.norm(v, axis=1)
                 + np.linalg.norm(original_i, axis=1))
        scale = np.maximum(scale, np.finfo(float).tiny)
        relation_residual = np.linalg.norm(i-original_i, axis=1) / scale
        if (not np.isfinite(original_i).all() or not np.isfinite(scale).all()
                or not np.isfinite(relation_residual).all() or np.any(relation_residual > 1e-10)):
            raise ValueError('Original native terminal relation exceeds 1e-10 after local reference reconstruction: ' + name)
        terminal_observations[name] = dict(terminal_order=mapping['terminal_order'],
            reference_terminal=mapping['terminal_order'][reference],
            voltage_relative_to_local_reference_rms_V=v, current_into_rms_A=i,
            original_native_current_into_rms_A=original_i,
            original_terminal_relation_normalized_residual=relation_residual,
            original_terminal_relation_scale_A=scale,
            original_terminal_relation_limit=1e-10,
            original_terminal_relation_normalization='||I-Y_native V||_2 / max(||Y_native||_F ||V||_2 + ||Y_native V||_2, float64_tiny), per frequency and external drive')
    composed['compact_terminal_observations'] = terminal_observations
    metrics = objective_metrics(spec, f, composed["S"], dc_power)
    # Dictionaries above are a strict interchange contract, not independent
    # retained-artifact readback. Native receipt import is still required. A
    # synthetic fixture relabelled native can never become a search candidate.
    eligible = False
    powers = {name: np.real(np.sum(part["voltage_rms_V"] * part["current_into_rms_A"].conj(), axis=1))
              for name, part in composed["excited_interfaces"].items()}
    return dict(schema=SCHEMA, binding=binding, evidence_scope=scope, eligible=bool(eligible),
        status="composition_complete_evidence_admission_pending",
        specification=deepcopy(spec),
        composition_manifest=checked_composition,
        source_networks=dict(passive=deepcopy(passive), compact=deepcopy(device_networks), dc=deepcopy(dc)),
        frequencies_hz=f, S=composed["S"], metrics=metrics, dc_power_W=dc_power,
        dc_supplies=deepcopy(supplies), composed=composed, gauge_node=datum,
        external_port_ids=list(external_port_ids), physical_port_order=ids,
        passive_sigma_max=sigma, interface_accepted_RF_power_W=powers,
        original_equation_residual=residual.copy(), source_basis_condition=conditions.copy(),
        passive_power_balance_relative_error=power_error.copy(),
        native_evidence_verified=False,
        admission_pending=["Independent import and array/DC binding of retained EM/native execution and qualification records"],
        passive_internal_incident_waves=composed["excited_interfaces"]["physical_em"]["incident_sqrt_W"],
        passive_internal_outgoing_waves=composed["excited_interfaces"]["physical_em"]["outgoing_sqrt_W"],
        physical_field_qualification=False, independent_hfss_verification=False,
        scope="Same-candidate sampled linear EM/unchanged compact composition; no nonlinear, global stability or measurement claim")
