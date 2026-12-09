"""No-native-launch YAML interface for declared distribution, rail and thermal models."""
import argparse
import math
from pathlib import Path
import numpy as np
from metaclaw_core import yaml_io
from metaclaw_core.rfdesign.records import ARCHITECTURES, identifier
from . import tree_topology, solve_tree, loaded_tree, solve_rails, solve_thermal


def serial(value):
    if isinstance(value, np.ndarray):
        if np.iscomplexobj(value):
            return {'encoding': 'complex_real_imag', 'shape': list(value.shape),
                    'real': value.real.tolist(), 'imag': value.imag.tolist()}
        return value.tolist()
    if isinstance(value, dict):
        return {k: serial(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [serial(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def evaluate(request):
    if not isinstance(request, dict) or set(request) != {'schema', 'architecture', 'design_revision_id', 'operation', 'inputs'}:
        raise ValueError('Closed distribution request fields required')
    if request['schema'] != 'metahz.rfic-distribution-request/1' or request['architecture'] not in ARCHITECTURES:
        raise ValueError('Unknown schema or architecture')
    identifier(request['design_revision_id'], 'design_revision_id')
    operation, inputs = request['operation'], request['inputs']
    if not isinstance(inputs, dict):
        raise ValueError('inputs must be an object')
    if operation == 'tree':
        if inputs:
            raise ValueError('Topology takes no inputs; physical layout is not implemented here')
        data = tree_topology()
    elif operation == 'network':
        data = solve_tree(**inputs)
    elif operation == 'power':
        data = solve_rails(**inputs)
    elif operation == 'thermal':
        if inputs.get('resistance_k_per_w') is None:
            return {'job_state': 'blocked', 'architecture': request['architecture'],
                    'design_revision_id': request['design_revision_id'],
                    'blockers': [{'code': 'THERMAL_RESISTANCE_MODEL_MISSING',
                                  'repair_action': 'Supply a declared thermal resistance matrix and its source.'}]}
        data = solve_thermal(**inputs)
    else:
        raise ValueError('Unknown distribution operation')
    return {'schema': 'metahz.rfic-distribution-result/1', 'job_state': 'succeeded',
        'architecture': request['architecture'], 'design_revision_id': request['design_revision_id'],
        'operation': operation, 'evidence_domain': 'analytical', 'physical_qualified': False,
        'data': serial(data), 'blockers': []}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    try:
        result = evaluate(yaml_io.read_yaml(args.request))
    except (ValueError, TypeError, KeyError) as error:
        result = {'job_state': 'failed', 'error': str(error)}
    yaml_io.write_yaml(args.output, result, max_bytes=32*1024*1024)
    return {'succeeded': 0, 'failed': 1, 'blocked': 2}[result['job_state']]


if __name__ == '__main__':
    raise SystemExit(main())
