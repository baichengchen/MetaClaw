#![cfg(feature = "canonical-cuda")]
use metaclaw_cuda_driver::canonical::TileInput;
use metaclaw_harp::Layout;
#[test]
fn checked_leaf_abi_and_simultaneous_costs_match_native_layout() {
    for dims in [[2, 2, 2], [3, 7, 4], [14, 14, 14], [5, 6, 8]] {
        let l = Layout::new(dims).unwrap();
        let ne = l.count(true);
        let nh = l.count(false);
        let widths = vec![0.001; dims.iter().sum()];
        let sh = vec![1.; nh];
        let ie = vec![1.; ne];
        let ca = vec![1.; ne];
        let cb = vec![1.; ne];
        let profiles = vec![0.; 3 * l.profile_rows()];
        let pec = vec![0; ne];
        let e = vec![0.; ne];
        let h = vec![0.; nh];
        let he = vec![0.; 2 * ne];
        let hh = vec![0.; 2 * nh];
        let owned = vec![(0, 0), (1, ne - 1)];
        let mut input = TileInput {
            layout: &l.v,
            electric: true,
            dt: 1e-13,
            widths: &widths,
            sh: &sh,
            ie: &ie,
            ca: &ca,
            cb: &cb,
            profiles: &profiles,
            pec: &pec,
            e: &e,
            h: &h,
            he: &he,
            hh: &hh,
            owned: &owned,
            packet_bytes: 4096,
            host_budget: usize::MAX,
        };
        let cost = input.validate().unwrap();
        assert_eq!(cost.output_count, ne);
        assert_eq!(
            cost.device_bytes,
            124 + 104
                + pec.len()
                + 8 * (widths.len()
                    + sh.len()
                    + ie.len()
                    + ca.len()
                    + cb.len()
                    + profiles.len()
                    + e.len()
                    + h.len()
                    + he.len()
                    + hh.len())
        );
        assert!(cost.host_bytes >= cost.device_bytes + 48 * ne + 32 * owned.len());
        input.electric = false;
        let magnetic = input.validate().unwrap();
        assert_eq!(magnetic.output_count, nh);
        assert_eq!(magnetic.device_bytes, cost.device_bytes);
        assert!(magnetic.host_bytes >= magnetic.device_bytes + 48 * nh + 32 * owned.len());
        input.hh = &hh[..hh.len() - 1];
        assert!(input.validate().is_err());
        input.hh = &hh;
        input.electric = true;
        input.he = &he[..he.len() - 1];
        assert!(input.validate().is_err());
        input.he = &he;
        let mut bad = l.v;
        bad[13] += 1;
        input.layout = &bad;
        assert!(input.validate().is_err());
        input.layout = &l.v;
        input.dt = f64::NAN;
        assert!(input.validate().is_err());
    }
}
