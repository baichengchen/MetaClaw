"""Changed coordinator routes against the already retained original port oracle.

No original solve is repeated. All meshes are coarse source fixtures, not
production qualification. Failure cases inspect the exact owned spool tree.
"""
import argparse
import json
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--driver', required=True)
    parser.add_argument('--reference', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)

    def save(name, value):
        (output / name).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')

    original = json.loads(Path(args.reference).read_text())
    condition, n = original['condition'][0]
    epsilon = 2.220446049250313e-16
    bound = 32 * condition * (32 * n * epsilon / (1 - 32 * n * epsilon))
    base = dict(geometry=dict(curvature_m_inv=0., max_step_m=.02),
                quadrature_order=2, epsilon_r=2.2, solve_method='compressed',
                port_only=True, true_residual_method='spooled_uncompressed',
                preconditioner_policy='equilibrated_full_band_from_blocks_v6')
    cases = [
        ('band-v5', dict(preconditioner_policy='equilibrated_banded_near_lu_v5'), {}),
        ('ilu-v2', dict(preconditioner_policy='geometric_budget_thin_layer_v2'), {}),
        ('ilu-shift', dict(preconditioner_policy='equilibrated_geometric_shift_1e_minus3_v4'), {}),
        ('cached-v6', dict(rigid_pair_reuse=True), {}),
        ('progress-owner-failure', {}, dict(fail_progress_phase='linear_solve')),
        ('cancel-during-assembly', {}, dict(cancel_phase='compressed_assembly')),
        ('cancel-after-factor', {}, dict(cancel_phase='linear_solve')),
        ('cancel-original-residual', {}, dict(cancel_phase='true_residual')),
    ]
    save('PLAN.json', dict(cases=[x[0] for x in cases], original_reference=args.reference,
                          comparison='32*cond2(original matrix)*gamma(32*n)',
                          residual=1e-6, production_mesh=False,
                          qualified=False, fresh_original_solves=0))
    comparisons = []
    for name, settings, controls in cases:
        root = output / (name + '-spool')
        root.mkdir()
        request = dict(config={**base, **settings}, spool_root=str(root.resolve()), **controls)
        save(name + '-request.json', request)
        result = subprocess.run([args.driver], input=json.dumps(request) + '\n',
                                capture_output=True, text=True, timeout=180, check=True)
        (output / (name + '-stderr.log')).write_text(result.stderr)
        reply = json.loads(result.stdout)
        save(name + '-reply.json', reply)
        assert not list(root.iterdir()), (name, 'owned spool not closed', reply)
        root.rmdir()
        if controls:
            assert not reply['ok'], (name, reply)
            expected = 'fixture progress sink closed' if 'fail_progress_phase' in controls else 'cancelled'
            assert expected in reply['error'].lower(), (name, reply)
        else:
            assert reply['ok'], (name, reply)
            diag, solution = reply['diagnostics'], reply['solution']
            assert diag['preconditioner_policy'] == request['config']['preconditioner_policy']
            assert diag['preconditioner_cleanup']['closed']
            assert diag['operator_spool']['closed'] and diag['operator_spool']['complete']
            assert diag['gmres_exit_code'] == 0 and solution['true_scaled_relative_residual'] <= 1e-6
            assert diag['field_and_radiation_s'] == 0
            assert not any(k in reply['postprocessing'] for k in ('fields', 'pattern', 'classification'))
            for key, expected in original['port'].items():
                actual = solution[key] if key == 'input_impedance_ohm' else solution['port'][key]
                if isinstance(expected, list):
                    expected, actual = complex(*expected), complex(*actual)
                error, limit = abs(actual - expected), bound * max(1., abs(expected))
                comparisons.append(dict(case=name, value=key, error=error, bound=limit))
                assert error <= limit, comparisons[-1]
    save('ERRORS.json', comparisons)
    save('RESULT.json', dict(status='passed', cases=[x[0] for x in cases],
                            compared_port_values=len(comparisons), fresh_original_solves=0,
                            production_mesh=False, scientifically_qualified=False))
    print('changed coordinator8 cases passed; original oracle reused')


if __name__ == '__main__':
    main()
