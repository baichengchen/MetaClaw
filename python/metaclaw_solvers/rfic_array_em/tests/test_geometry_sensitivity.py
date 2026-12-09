import numpy as np
import pytest
from metaclaw_core.rfdesign import create_project,generate_physical
from metaclaw_solvers.rfic_array_em.geometry_sensitivity import patch_length_proposal


def test_patch_trial_keeps_actual_ports_upstream_feed_and_shared_die_fixed():
    base=create_project();g=generate_physical(base)
    before={s['id']:s['bbox_m'] for s in g['shapes']}
    for step in (-.005,.005):
        preview=patch_length_proposal(base,channel=5,relative_step=step,created_at='2026-10-02T15:40:00.000Z')
        after={s['id']:s['bbox_m'] for s in generate_physical(preview['preview_project'])['shapes']}
        allowed={'shape.ant_ch_05.patch','shape.feed_ch_05.trace_antenna_side'}
        assert {k for k in before if not np.allclose(before[k],after[k],rtol=0,atol=1e-13)}==allowed
        assert preview['reference_planes_unchanged'] and not preview['solve_performed']
        assert preview['realized_patch_length_step_m']*step>0
    assert base['revision']['design_revision_id']=='rev_0001'


def test_trial_rejects_zero_subgrid_and_unbounded_steps():
    for step in (0,1e-12,.02,float('nan')):
        with pytest.raises(ValueError):
            patch_length_proposal(create_project(),channel=5,relative_step=step,created_at='2026-10-02T15:40:00.000Z')
