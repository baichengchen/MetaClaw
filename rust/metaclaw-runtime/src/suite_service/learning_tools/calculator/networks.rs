use super::*;
#[derive(Clone, Copy)]
struct C(f64, f64);
impl C {
    fn add(self, b: C) -> C {
        C(self.0 + b.0, self.1 + b.1)
    }
    fn sub(self, b: C) -> C {
        C(self.0 - b.0, self.1 - b.1)
    }
    fn div(self, b: C) -> C {
        let d = b.0 * b.0 + b.1 * b.1;
        C(
            (self.0 * b.0 + self.1 * b.1) / d,
            (self.1 * b.0 - self.0 * b.1) / d,
        )
    }
    fn abs(self) -> f64 {
        self.0.hypot(self.1)
    }
}
pub(super) fn calculate(id: &str, p: &Value) -> Result<Value> {
    match id {
        "noise_figure_cascade" => {
            let (mut gain, mut nf) = (1., 1.);
            let mut rows = Vec::new();
            for (i, stage) in p["stages"]
                .as_array()
                .ok_or("Stages missing")?
                .iter()
                .enumerate()
            {
                let g = n(stage, "gain_db");
                let f = n(stage, "nf_db");
                let fl = ten(f / 10.);
                if i == 0 {
                    nf = fl;
                } else {
                    nf += (fl - 1.) / gain;
                }
                gain *= ten(g / 10.);
                rows.push(json!({"stage":i+1,"name":stage["name"],"gain_db":g,"nf_db":f,"cumulative_gain_db":r(10.*gain.log10(),2),"cumulative_nf_db":r(10.*nf.log10(),2)}));
            }
            if !gain.is_finite() || !nf.is_finite() {
                return Err("Noise cascade exceeds finite range".into());
            }
            Ok(
                json!({"stages":rows,"total_gain_db":r(10.*gain.log10(),2),"total_nf_db":r(10.*nf.log10(),2),"noise_temperature_K":r(290.*(nf-1.),1)}),
            )
        }
        "impedance_matching" => {
            let load = C(n(&p["z_load"], "real"), n(&p["z_load"], "imag"));
            let z = n(p, "z0");
            if load.0 == z {
                return Err("L seed does not support equal load/reference resistances".into());
            }
            let w = 2. * PI * n(p, "freq_ghz") * 1e9;
            let reference = C(z, 0.);
            let before = load.sub(reference).div(load.add(reference)).abs();
            let q = (load.0.max(z) / load.0.min(z) - 1.).sqrt();
            let (xs, xp) = if load.0 > z {
                (z * q - load.1, -load.0 / q)
            } else {
                (-q * load.0 - load.1, z / q)
            };
            let part = |place: &str, x: f64| {
                if x == 0. {
                    None
                } else if x > 0. {
                    Some(
                        json!({"type":format!("{place}_inductor"),"reactance_ohm":r(x,2),"value_nH":r(x/w*1e9,3)}),
                    )
                } else {
                    Some(
                        json!({"type":format!("{place}_capacitor"),"reactance_ohm":r(x,2),"value_pF":r(-1e12/(w*x),3)}),
                    )
                }
            };
            let series = part("series", xs);
            let shunt = part("shunt", xp);
            let parts: Vec<_> = if load.0 > z {
                [series, shunt]
            } else {
                [shunt, series]
            }
            .into_iter()
            .flatten()
            .collect();
            let mut zin = load;
            for part in parts.iter().rev() {
                let (v, impedance) = if let Some(v) = part["value_nH"].as_f64() {
                    (v, C(0., w * v * 1e-9))
                } else {
                    let v = n(part, "value_pF");
                    (v, C(1., 0.).div(C(0., w * v * 1e-12)))
                };
                if v <= 0. || !v.is_finite() {
                    return Err("Rounded component is outside this calculator's resolution".into());
                }
                zin = if s(part, "type").starts_with("series") {
                    zin.add(impedance)
                } else {
                    C(1., 0.).div(C(1., 0.).div(zin).add(C(1., 0.).div(impedance)))
                };
            }
            let reflection = zin.sub(reference).div(zin.add(reference));
            if ![w, zin.0, zin.1, reflection.0, reflection.1]
                .iter()
                .all(|v| v.is_finite())
            {
                return Err("Nonfinite emitted-network response".into());
            }
            let after = reflection.abs();
            Ok(
                json!({"z_load":{"R":load.0,"X":load.1},"z0":z,"freq_ghz":p["freq_ghz"],"topology":p["topology"],"components":parts,"s11_before_db":if before>0.{Some(20.*before.log10())}else{None},"vswr_before":if before<1.{Some((1.+before)/(1.-before))}else{None},"s11_after_db":if after>0.{Some(20.*after.log10())}else{None},"reflection_after":{"real":reflection.0,"imag":reflection.1},"input_impedance_after_ohm":{"real":zin.0,"imag":zin.1},"zero_reflection_after":after==0.,"Q_factor":q,"response_scope":"generated_rounded_lumped_components_at_requested_frequency","physical_qualified":false,"limitations":["Complex-load seed is not guaranteed to match; inspect actual returned reflection","Ideal lumped components at one frequency; no process, loss or broadband qualification"]}),
            )
        }
        "filter_synthesis" => filter(p),
        _ => Err("Unknown network calculator".into()),
    }
}
fn filter(p: &Value) -> Result<Value> {
    let kind = s(p, "filter_type");
    let response = s(p, "response");
    let order = n(p, "order") as usize;
    let f = n(p, "freq_ghz");
    let z = n(p, "z0");
    let ripple = n(p, "ripple_db");
    let bw = n(p, "bw_ghz");
    let band = matches!(kind, "bandpass" | "bandstop");
    if band && (bw <= 0. || bw >= 2. * f) {
        return Err("Band filters require 0 < bw_ghz < 2 * freq_ghz".into());
    }
    if response == "chebyshev" && ripple <= 0. {
        return Err("Chebyshev ripple must be positive".into());
    }
    let fbw = bw / f;
    let w = 2. * PI * f * 1e9;
    let mut g = vec![1.];
    if response == "butterworth" {
        for k in 1..=order {
            g.push(2. * (((2 * k - 1) as f64 * PI) / (2 * order) as f64).sin());
        }
        g.push(1.);
    } else {
        let beta = (1. / (ripple / (40. * std::f64::consts::E.log10())).tanh()).ln();
        let gamma = (beta / (2 * order) as f64).sinh();
        let (mut ap, mut bp) = (1., 1.);
        for k in 1..=order {
            let a = ((2 * k - 1) as f64 * PI / (2 * order) as f64).sin();
            let b = gamma.powi(2) + (k as f64 * PI / order as f64).sin().powi(2);
            g.push(if k == 1 {
                2. * a / gamma
            } else {
                4. * ap * a / (bp * g[k - 1])
            });
            ap = a;
            bp = b;
        }
        g.push(if order % 2 == 1 {
            1.
        } else {
            (1. / (beta / 4.).tanh()).powi(2)
        });
    }
    let mut parts = Vec::new();
    for (k, gk) in g.iter().enumerate().take(order + 1).skip(1) {
        let odd = k % 2 == 1;
        let mut part = match kind {
            "lowpass" => {
                if odd {
                    json!({"element":format!("C{}",k.div_ceil(2)),"type":"shunt_capacitor","value_pF":r(gk/(z*w)*1e12,4),"g_value":r(*gk,4)})
                } else {
                    json!({"element":format!("L{}",k/2),"type":"series_inductor","value_nH":r(gk*z/w*1e9,4),"g_value":r(*gk,4)})
                }
            }
            "highpass" => {
                if odd {
                    json!({"element":format!("C{}",k.div_ceil(2)),"type":"series_capacitor","value_pF":r(1./(z*w*gk)*1e12,4)})
                } else {
                    json!({"element":format!("L{}",k/2),"type":"shunt_inductor","value_nH":r(z/(w*gk)*1e9,4)})
                }
            }
            "bandpass" => {
                if odd {
                    json!({"type":"shunt_parallel_lc","value_nH":r(fbw*z/(w*gk)*1e9,4),"value_pF":r(gk/(z*w*fbw)*1e12,4)})
                } else {
                    json!({"type":"series_lc","value_nH":r(gk*z/(w*fbw)*1e9,4),"value_pF":r(fbw/(z*w*gk)*1e12,4)})
                }
            }
            "bandstop" => {
                if odd {
                    json!({"type":"shunt_series_lc","value_nH":r(z/(w*fbw*gk)*1e9,4),"value_pF":r(gk*fbw/(w*z)*1e12,4)})
                } else {
                    json!({"type":"series_parallel_lc","value_nH":r(gk*z*fbw/w*1e9,4),"value_pF":r(1./(w*fbw*gk*z)*1e12,4)})
                }
            }
            _ => return Err("Unknown filter type".into()),
        };
        if band {
            part["element"] = json!(format!("LC{k}"));
            part["g_value"] = json!(r(*gk, 4));
        }
        parts.push(part);
    }
    let mut result = json!({"filter_type":kind,"response":response,"order":order,"freq_ghz":f,"z0_ohm":z,"ripple_db":if response=="chebyshev"{Some(ripple)}else{None},"g_values":g.iter().map(|g|r(*g,4)).collect::<Vec<_>>(),"components":parts});
    if band {
        result["bw_ghz"] = json!(bw);
        result["fbw"] = json!(r(fbw, 6));
    }
    Ok(result)
}
