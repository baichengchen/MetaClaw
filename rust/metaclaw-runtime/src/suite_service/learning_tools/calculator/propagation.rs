use super::*;
fn af(elements: usize, spacing: f64, steer: f64, scan: f64) -> f64 {
    let psi = 2. * PI * spacing * (scan.to_radians().sin() - steer.to_radians().sin());
    let (mut re, mut im) = (0., 0.);
    for k in 0..elements {
        let x = k as f64 * psi;
        re += x.cos();
        im += x.sin();
    }
    (re * re + im * im).sqrt()
}
pub(super) fn calculate(id: &str, p: &Value) -> Result<Value> {
    let f = n(p, "freq_ghz");
    let d = n(p, "distance_m");
    let value = match id {
        "free_space_path_loss" => {
            let wl = C0 / (f * 1e9);
            json!({"fspl_db":r(10.*(4.*PI*d/wl).powi(2).log10(),2),"freq_ghz":f,"distance_m":d,"wavelength_mm":r(wl*1000.,3)})
        }
        "link_budget" => {
            let loss = r(10. * (4. * PI * d / (C0 / (f * 1e9))).powi(2).log10(), 2);
            let eirp = n(p, "tx_power_dbm") + n(p, "tx_gain_dbi") - n(p, "cable_loss_db");
            let rx = eirp - loss + n(p, "rx_gain_dbi") - n(p, "misc_loss_db");
            json!({"tx_power_dbm":p["tx_power_dbm"],"eirp_dbm":r(eirp,2),"fspl_db":loss,"rx_power_dbm":r(rx,2),"link_margin_db":r(rx-n(p,"fade_margin_db"),2),"freq_ghz":f,"distance_m":d})
        }
        "wavelength_freq" => {
            let er = n(p, "eps_r");
            let v = C0 / er.sqrt();
            if p.get("freq_ghz").is_some() {
                let wl = v / (f * 1e9);
                json!({"freq_ghz":f,"wavelength_mm":r(wl*1000.,4),"wavelength_m":r(wl,6),"eps_r":er})
            } else {
                let wl = n(p, "wavelength_mm");
                json!({"freq_ghz":r(v/(wl/1000.)/1e9,6),"wavelength_mm":wl,"wavelength_m":r(wl/1000.,6),"eps_r":er})
            }
        }
        "skin_depth" => {
            let metal = s(p, "metal");
            let sigma = match metal {
                "copper" => 5.8e7,
                "aluminum" => 3.77e7,
                "gold" => 4.1e7,
                "silver" => 6.3e7,
                "steel" => 1.45e6,
                "tin" => 8.7e6,
                _ => return Err("Unknown metal".into()),
            };
            let delta = 1. / (PI * f * 1e9 * MU0 * sigma).sqrt();
            json!({"skin_depth_um":r(delta*1e6,3),"skin_depth_mm":r(delta*1e3,6),"freq_ghz":f,"metal":metal,"conductivity_S_m":sigma})
        }
        "radar_range" => {
            let wl = C0 / (f * 1e9);
            let noise = KB * 290. * n(p, "bw_hz") * ten(n(p, "nf_db") / 10.);
            let range = (n(p, "pt_w")
                * ten(n(p, "gt_dbi") / 10.)
                * ten(n(p, "gr_dbi") / 10.)
                * wl.powi(2)
                * n(p, "rcs_m2")
                / ((4. * PI).powi(3)
                    * noise
                    * ten(n(p, "snr_min_db") / 10.)
                    * ten(n(p, "losses_db") / 10.)))
            .powf(0.25);
            json!({"max_range_m":r(range,1),"max_range_km":r(range/1000.,3),"pt_w":p["pt_w"],"freq_ghz":f,"rcs_m2":p["rcs_m2"],"wavelength_m":r(wl,6)})
        }
        "vswr_return_loss" => {
            let g = if p.get("vswr").is_some() {
                (n(p, "vswr") - 1.) / (n(p, "vswr") + 1.)
            } else if p.get("return_loss_db").is_some() {
                ten(-n(p, "return_loss_db") / 20.)
            } else {
                n(p, "gamma").abs()
            };
            json!({"vswr":r(if g<0.999{(1.+g)/(1.-g)}else{999.},3),"return_loss_db":r(-20.*g.max(1e-12).log10(),2),"gamma":r(g,5),"mismatch_loss_db":r(if g<0.999{-10.*(1.-g*g).log10()}else{999.},3),"reflected_power_pct":r(g*g*100.,2)})
        }
        "dbm_watts" => {
            if let Some(dbm) = p["dbm"].as_f64() {
                let w = ten((dbm - 30.) / 10.);
                json!({"dbm":dbm,"watts":w,"milliwatts":w*1000.,"dBW":r(dbm-30.,2)})
            } else {
                let w = n(p, "watts");
                let dbm = 10. * w.log10() + 30.;
                json!({"dbm":r(dbm,2),"watts":w,"milliwatts":w*1000.,"dBW":r(dbm-30.,2)})
            }
        }
        "thermal_noise" => {
            let bw = n(p, "bw_hz");
            let temp = n(p, "temp_k");
            let nf = n(p, "nf_db");
            json!({"noise_power_dbm":r(10.*(KB*temp*bw*ten(nf/10.)).log10()+30.,2),"noise_floor_dbm":r(-174.+10.*bw.log10()+nf,2),"bandwidth_hz":bw,"temperature_K":temp,"nf_db":nf})
        }
        "array_factor" | "beam_pattern_cut" => {
            let count = n(p, "n_elements") as usize;
            let spacing = n(p, "spacing_wl");
            let steer = n(p, "theta_steer_deg");
            let max = r(20. * (count as f64).log10(), 2);
            if id == "array_factor" {
                let scan = n(p, "theta_scan_deg");
                let a = af(count, spacing, steer, scan);
                json!({"n_elements":count,"spacing_wl":spacing,"theta_steer_deg":steer,"theta_scan_deg":scan,"AF_magnitude":r(a,4),"AF_dB":r(20.*a.max(1e-12).log10(),2),"AF_max_linear":count,"AF_max_dB":max})
            } else {
                let angles: Vec<f64> = p["angles_deg"]
                    .as_array()
                    .ok_or("Angles missing")?
                    .iter()
                    .filter_map(Value::as_f64)
                    .collect();
                let a: Vec<_> = angles
                    .iter()
                    .map(|a| af(count, spacing, steer, *a))
                    .collect();
                json!({"n_elements":count,"spacing_wl":spacing,"theta_steer_deg":steer,"angles_deg":angles,"AF_linear":a.iter().map(|v|r(*v,4)).collect::<Vec<_>>(),"AF_dB":a.iter().map(|v|r(20.*v.max(1e-12).log10(),2)).collect::<Vec<_>>(),"AF_max_dB":max})
            }
        }
        "shannon_capacity" => {
            let bw = n(p, "bandwidth_hz");
            let snr = n(p, "snr_db");
            let linear = ten(snr / 10.);
            let eff = (1. + linear).log2();
            let c = bw * eff;
            json!({"capacity_bps":r(c,1),"capacity_mbps":r(c/1e6,4),"capacity_gbps":r(c/1e9,6),"spectral_efficiency_bps_hz":r(eff,4),"bandwidth_hz":bw,"snr_db":snr,"snr_linear":r(linear,4)})
        }
        "doppler_shift" => {
            let velocity = n(p, "velocity_mps");
            let angle = n(p, "angle_deg");
            let shift = f * 1e9 * velocity * angle.to_radians().cos() / C0;
            json!({"doppler_hz":r(shift,4),"doppler_khz":r(shift/1e3,6),"shifted_freq_ghz":r(f+shift/1e9,9),"wavelength_m":r(C0/(f*1e9),6),"freq_ghz":f,"velocity_mps":velocity,"angle_deg":angle})
        }
        "ris_phase_profile" => {
            let rows = n(p, "n_rows") as usize;
            let cols = n(p, "n_cols") as usize;
            let spacing = n(p, "spacing_wl");
            let (ti, pi, to, po) = (
                n(p, "theta_in_deg"),
                n(p, "phi_in_deg"),
                n(p, "theta_out_deg"),
                n(p, "phi_out_deg"),
            );
            let dx = 2.
                * PI
                * spacing
                * (ti.to_radians().sin() * pi.to_radians().cos()
                    - to.to_radians().sin() * po.to_radians().cos());
            let dy = 2.
                * PI
                * spacing
                * (ti.to_radians().sin() * pi.to_radians().sin()
                    - to.to_radians().sin() * po.to_radians().sin());
            let (mut rad, mut deg, mut indices) = (Vec::new(), Vec::new(), Vec::new());
            for m in 0..rows {
                let (mut rr, mut dd) = (Vec::new(), Vec::new());
                for nn in 0..cols {
                    let phase = (dx * m as f64 + dy * nn as f64 + PI).rem_euclid(2. * PI) - PI;
                    let a = r(phase, 5);
                    let b = r(phase.to_degrees(), 3);
                    rr.push(a);
                    dd.push(b);
                    indices.push(json!({"row":m,"col":nn,"phase_rad":a,"phase_deg":b}));
                }
                rad.push(rr);
                deg.push(dd);
            }
            json!({"n_rows":rows,"n_cols":cols,"spacing_wl":spacing,"theta_in_deg":ti,"phi_in_deg":pi,"theta_out_deg":to,"phi_out_deg":po,"phases_rad":rad,"phases_deg":deg,"element_indices":indices})
        }
        "itu_indoor_path_loss" => {
            let model = s(p, "model");
            let (coefficient, base) = if model.to_lowercase().contains("resid") {
                (28., 4.)
            } else if model.to_lowercase().contains("comm") {
                (22., 6.)
            } else {
                (30., 9.)
            };
            let floors = n(p, "n_floors");
            let loss = base * floors;
            json!({"path_loss_db":r(20.*(f*1000.).log10()+coefficient*d.log10()+loss-28.,2),"model":model,"freq_ghz":f,"freq_mhz":f*1000.,"distance_m":d,"N_coefficient":coefficient,"floor_loss_db":r(loss,2),"n_floors":floors})
        }
        "two_ray_path_loss" => {
            let wl = C0 / (f * 1e9);
            let ht = n(p, "ht_m");
            let hr = n(p, "hr_m");
            let bp = 4. * ht * hr / wl;
            let two = d > bp;
            let loss = if two {
                40. * d.max(0.01).log10() - 20. * ht.log10() - 20. * hr.log10()
            } else {
                10. * (4. * PI * d / wl).powi(2).max(1e-30).log10()
            };
            json!({"path_loss_db":r(loss,2),"breakpoint_m":r(bp,2),"uses_two_ray":two,"freq_ghz":f,"distance_m":d,"ht_m":ht,"hr_m":hr,"wavelength_m":r(wl,6)})
        }
        "thermal_noise_sensitivity" => {
            let bw = n(p, "bandwidth_hz");
            let nf = n(p, "nf_db");
            let snr = n(p, "snr_min_db");
            let floor = -174. + 10. * bw.log10() + nf;
            json!({"min_signal_dbm":r(floor+snr,2),"noise_floor_dbm":r(floor,2),"bandwidth_hz":bw,"nf_db":nf,"snr_min_db":snr,"thermal_noise_density_dbm_hz":-174})
        }
        "fmcw_range_resolution" => {
            let bw = n(p, "bandwidth_ghz");
            json!({"range_resolution_m":r(C0/(2.*bw*1e9),6),"bandwidth_ghz":bw,"bandwidth_hz":bw*1e9})
        }
        "fmcw_velocity_resolution" => {
            let f = n(p, "center_freq_ghz");
            let t = n(p, "chirp_duration_us");
            let count = n(p, "n_chirps");
            let wl = C0 / (f * 1e9);
            let total = t * 1e-6 * count;
            let res = wl / (2. * total);
            let max = wl / (4. * t * 1e-6);
            json!({"velocity_resolution_mps":r(res,4),"velocity_resolution_kmph":r(res*3.6,4),"max_unambiguous_velocity_mps":r(max,4),"max_unambiguous_velocity_kmph":r(max*3.6,4),"wavelength_m":r(wl,6),"center_freq_ghz":f,"chirp_duration_us":t,"n_chirps":count,"T_total_us":r(total*1e6,3)})
        }
        "friis_transmission" => {
            let wl = C0 / (f * 1e9);
            let loss = 20. * (4. * PI * d / wl).log10();
            let tx = n(p, "tx_power_dbm");
            let gt = n(p, "gt_dbi");
            let gr = n(p, "gr_dbi");
            let ris = n(p, "ris_gain_db");
            let rx = tx + gt + gr - loss + ris;
            json!({"rx_power_dbm":r(rx,2),"fspl_db":r(loss,2),"tx_power_dbm":tx,"gt_dbi":gt,"gr_dbi":gr,"ris_gain_db":ris,"total_gain_db":r(gt+gr+ris,2),"total_loss_db":r(loss,2),"wavelength_m":r(wl,6),"freq_ghz":f,"distance_m":d,"margin_over_wifi_sensitivity_db":r(rx+70.,2),"margin_over_cellular_sensitivity_db":r(rx+90.,2)})
        }
        "ris_element_gain" => {
            let rows = n(p, "n_rows");
            let cols = n(p, "n_cols");
            let spacing = n(p, "spacing_wl");
            let efficiency = n(p, "element_efficiency");
            let elements = rows * cols;
            let gain = elements * elements * efficiency;
            let aperture = rows * spacing * cols * spacing;
            json!({"gain_db":r(10.*gain.log10(),2),"directivity_db":r(10.*(4.*PI*aperture).log10(),2),"n_elements":elements,"n_rows":rows,"n_cols":cols,"aperture_wl2":r(aperture,2),"element_efficiency":efficiency,"gain_linear":r(gain,1)})
        }
        _ => return Err("Unknown analytical calculator".into()),
    };
    Ok(value)
}
