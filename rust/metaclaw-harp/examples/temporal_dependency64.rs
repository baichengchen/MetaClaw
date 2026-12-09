//! Bounded exact dependency-graph assessment only; no field evolution or certificate.
use metaclaw_harp::{
    Error,
    tiled_grid::{Field, GlobalYee64, TilePlan64},
};
use std::collections::BTreeSet;
fn check(grid: GlobalYee64, plan: TilePlan64, tile: u64, padding: u64) -> Result<bool, Error> {
    let primary = plan.tile(tile).ok_or(Error::InvalidIndex)?.cells;
    let origin = primary.start.map(|v| v.saturating_sub(padding));
    let end = core::array::from_fn::<_, 3, _>(|a| {
        primary.end[a].saturating_add(padding).min(grid.cells()[a])
    });
    let dims = core::array::from_fn::<_, 3, _>(|a| end[a] - origin[a]);
    if dims.iter().any(|&v| v < 2) {
        return Ok(false);
    }
    let local = GlobalYee64::new(dims)?;
    let mut need = [BTreeSet::new(), BTreeSet::new()];
    for (slot, f) in [Field::Electric, Field::Magnetic].into_iter().enumerate() {
        for c in 0..3 {
            let b = plan.owned(tile, f, c).ok_or(Error::InvalidIndex)?;
            for x in b.start[0]..b.end[0] {
                for y in b.start[1]..b.end[1] {
                    for z in b.start[2]..b.end[2] {
                        need[slot].insert(grid.index(f, c, [x, y, z]).ok_or(Error::InvalidIndex)?);
                    }
                }
            }
        }
    }
    let present = |f, i| -> bool {
        let Some((c, q)) = grid.decode(f, i) else {
            return false;
        };
        let mut p = [0; 3];
        for a in 0..3 {
            let Some(v) = q[a].checked_sub(origin[a]) else {
                return false;
            };
            p[a] = v;
        }
        local.index(f, c, p).is_some()
    };
    // Reverse E2,H2,E1,H1. An updated field and its two CPML history slots
    // depend on the old same-DOF state plus the identical opposite curl reads.
    // Sparse additive source terms add no spatial field dependency.
    for f in [
        Field::Electric,
        Field::Magnetic,
        Field::Electric,
        Field::Magnetic,
    ] {
        let slot = usize::from(f == Field::Magnetic);
        let opposite = 1 - slot;
        let (active, other) = if slot == 0 {
            let (a, b) = need.split_at_mut(1);
            (&a[0], &mut b[0])
        } else {
            let (a, b) = need.split_at_mut(1);
            (&b[0], &mut a[0])
        };
        for &i in active {
            if !present(f, i) {
                return Ok(false);
            }
            for source in grid
                .curl_sources(f, i)
                .ok_or(Error::InvalidIndex)?
                .into_iter()
                .flatten()
            {
                let other_f = if opposite == 0 {
                    Field::Electric
                } else {
                    Field::Magnetic
                };
                if !present(other_f, source.index) {
                    return Ok(false);
                }
                other.insert(source.index);
            }
        }
    }
    Ok(need.iter().enumerate().all(|(slot, set)| {
        set.iter().all(|&i| {
            present(
                if slot == 0 {
                    Field::Electric
                } else {
                    Field::Magnetic
                },
                i,
            )
        })
    }))
}
fn main() -> Result<(), String> {
    let mut records = Vec::new();
    for (cells, extent) in [([8, 7, 6], [3, 3, 2]), ([24, 24, 24], [12, 12, 12])] {
        let grid = GlobalYee64::new(cells).map_err(|e| format!("{e:?}"))?;
        let plan = TilePlan64::new(grid, extent).map_err(|e| format!("{e:?}"))?;
        for padding in [0, 1, 2, 3, 4, 5] {
            let mut accepted = 0;
            for tile in 0..plan.count() {
                if check(grid, plan, tile, padding).map_err(|e| format!("{e:?}"))? {
                    accepted += 1;
                }
            }
            if padding == 5 && accepted != plan.count() {
                return Err("conservative padding proof failed".into());
            }
            records.push(serde_json::json!({"cells":cells,"tile_extent":extent,"padding":padding,"accepted_tiles":accepted,"tiles":plan.count()}));
        }
    }
    println!(
        "{}",
        serde_json::json!({"scope":"exact native stencil dependency walk only; no field evolution, source certificate, physical qualification or GPU execution","half_steps":4,"records":records})
    );
    Ok(())
}
