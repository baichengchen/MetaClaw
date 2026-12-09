"""Closed native/EM partition for the distinct SG13G2 access co-design child.

The historical amplifier core and unqualified spiral are not part of this
child. Source-derived 96 pH matching and source/load/bias tees are explicitly
external fixtures. Real PDK device interiors belong to unchanged compact
models, with actual generated contact polygons retained by the geometry lane.
"""
from __future__ import annotations

from copy import deepcopy
import math
import re

from .coupling import CONVENTION, validate_ports

REVISION = 'ihp-sg13g2-access-partition-20260921-v1'
STUDY_SCOPE = 'Reduced physical access co-design with PDK compact devices and external matching fixture'
COMPACT_PORT_NODES = ('RF_IN', 'RF_OUT', 'MATCH_BIAS', 'COLLECTOR_EXT', 'B', 'C', 'E', 'TAP',
                      'CQ_PLUS', 'CQ_MINUS', 'CQ_TIE', 'C13_PLUS', 'C13_MINUS', 'C13_TIE', 'R1_PLUS', 'R1_MINUS')
EM_PORT_NODES = tuple(node for node in COMPACT_PORT_NODES if node != 'RF_OUT')


def compact_devices():
    """Geometry parameters, not nominal capacitance/resistance overrides."""
    return [
        {'id': 'npn13G3', 'model': 'npn13G2', 'terminals': ['C', 'B', 'E', 'BN'], 'parameters': {'Nx': 10}},
        {'id': 'CQ1', 'model': 'cap_rfcmim', 'terminals': ['CQ_PLUS', 'CQ_MINUS', 'CQ_TIE'],
         'parameters': {'w_m': 7e-6, 'l_m': 7e-6, 'wfeed_m': 3e-6}},
        {'id': 'C13', 'model': 'cap_rfcmim', 'terminals': ['C13_PLUS', 'C13_MINUS', 'C13_TIE'],
         'parameters': {'w_m': 8.2e-6, 'l_m': 8.2e-6, 'wfeed_m': 3e-6}},
        {'id': 'R1', 'model': 'rhigh', 'terminals': ['R1_PLUS', 'R1_MINUS', 'BN'],
         'parameters': {'w_m': .5e-6, 'l_m': 1.72e-6, 'b': 0}},
        {'id': 'SUB_TAP', 'model': 'ptap1', 'terminals': ['TAP', 'BN'],
         'parameters': {'w_m': 2e-6, 'l_m': 2e-6, 'R_ohm': 980/12}},
    ]


def external_fixtures():
    """No die/field ownership is claimed for the original ideal matching L."""
    return [
        {'id': 'RLQ1_EXTERNAL', 'kind': 'R', 'p': 'MATCH_BIAS', 'n': 'LIN', 'value': 2*math.pi*50e9*96e-12/13},
        {'id': 'LQ1_EXTERNAL', 'kind': 'L', 'p': 'LIN', 'n': 'VBIAS', 'value': 96e-12},
        {'id': 'L8_EXTERNAL', 'kind': 'L', 'p': 'VCC', 'n': 'COLLECTOR_EXT', 'value': 1e-6},
        {'id': 'C12_EXTERNAL', 'kind': 'C', 'p': 'COLLECTOR_EXT', 'n': 'RF_OUT', 'value': 1e-6},
    ]


def native_spec(dc_branches, *, collector_supply_V=1.5, base_bias_supply_V=1.10):
    """DC branches must be derived from actual candidate conductor geometry.

    Intermediate nodes retain shared return impedance. A 50 GHz impedance or
    arbitrary ideal bypass is not accepted as a DC conductor representation.
    """
    if not 1.2 <= collector_supply_V <= 1.5 or not 1.05 <= base_bias_supply_V <= 1.15:
        raise ValueError('Supply voltage outside the source-admitted envelope')
    branches = []
    for branch in dc_branches:
        if set(branch) != {'id', 'kind', 'p', 'n', 'value', 'object_ids', 'method'}:
            raise ValueError('DC branch requires geometry ownership and method')
        if not isinstance(branch['id'], str) or not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*', branch['id']):
            raise ValueError('Closed native resistor identifier required')
        validate_ports([(branch['p'], branch['n'])])
        if branch['kind'] != 'R' or type(branch['value']) not in (int, float) or not math.isfinite(branch['value']) or branch['value'] <= 0:
            raise ValueError('Finite positive DC conductor resistance required')
        if not branch['object_ids'] or branch['method'] not in ('uniform_prism_sigma_length_area', 'qualified_static_conduction'):
            raise ValueError('DC conductor branch lacks an admitted geometric representation')
        branches.append(deepcopy(branch))
    if not branches or len({b['id'] for b in branches}) != len(branches):
        raise ValueError('Unique actual DC conduction branches required')
    # Required paths are checked independently of numerical convergence.
    adjacency = {}
    for branch in branches:
        for start, stop in ((branch['p'], branch['n']), (branch['n'], branch['p'])):
            adjacency.setdefault(start, set()).add(stop)
    def connected(a, b):
        seen, queue = set(), [a]
        while queue:
            node = queue.pop()
            if node == b:
                return True
            if node not in seen:
                seen.add(node)
                queue.extend(adjacency.get(node, set())-seen)
        return False
    required = [('RF_IN', 'CQ_MINUS'), ('CQ_PLUS', 'MATCH_BIAS'), ('C13_MINUS', 'MATCH_BIAS'),
                ('R1_MINUS', 'MATCH_BIAS'), ('C13_PLUS', 'B'), ('R1_PLUS', 'B'),
                ('COLLECTOR_EXT', 'C'), ('E', '0'), ('TAP', '0'), ('CQ_TIE', '0'), ('C13_TIE', '0')]
    for positive, negative in required:
        if not connected(positive, negative):
            raise ValueError('Missing required candidate DC path: '+positive+' to '+negative)
    if any(connected(a, b) for a, b in [('MATCH_BIAS', 'B'), ('RF_IN', 'MATCH_BIAS'), ('B', 'C'), ('B', 'E'), ('C', 'E')]):
        raise ValueError('Candidate DC network shorts separate signal/return nets')
    return {'partition_revision': REVISION, 'scope': STUDY_SCOPE,
            'compact_port_nodes': list(COMPACT_PORT_NODES), 'em_port_nodes': list(EM_PORT_NODES),
            'devices': compact_devices(), 'fixtures': external_fixtures(), 'dc_branches': branches,
            'supplies': {'VCC': float(collector_supply_V), 'VBIAS': float(base_bias_supply_V)},
            'temperature_C': 27.0, 'phase_convention': CONVENTION,
            'substrate': {'compact_node': 'BN', 'tap_metal_node': 'TAP',
                'electrically_independent_of_emitter': True,
                'local_junction_and_tap': 'Unchanged VBIC local substrate RC plus unchanged PDK ptap1; BN is not independently grounded',
                'external_bulk_field_partition_requires_geometry_qualification': True}}


def validate_object_coverage(object_ids, ownership):
    """Every actual shape has exactly one explicit modeled/excluded outcome."""
    allowed = {'em', 'compact_device', 'external_fixture', 'excluded_non_electrical'}
    if len(object_ids) != len(set(object_ids)):
        raise ValueError('Duplicate canonical physical object identity')
    seen = set()
    for entry in ownership:
        if entry.get('outcome') not in allowed or not entry.get('reason'):
            raise ValueError('Unexplained physical coverage outcome')
        for obj in entry.get('object_ids', []):
            if obj in seen or obj not in object_ids:
                raise ValueError('Duplicate or foreign physical ownership')
            seen.add(obj)
    if seen != set(object_ids):
        raise ValueError('A physical feature has no numerical/compact ownership')
    return True
