//! Exact supplied-state diagnostic, never a native history/trajectory admission.
use super::*;
use binary::{Mapping, Reader, Row};
use metaclaw_circuit::{derivatives, network::Element};
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Startup {
    pub schema: String,
    pub observed_profile: String,
    pub observation: Contract,
    pub native_deck: PathBuf,
    pub native_owner: PathBuf,
}
fn unit(i: usize) -> (&'static str, &'static str, &'static str) {
    if i == 29 {
        ("K_rise", "W", "J")
    } else if (15..20).contains(&i) || i >= 30 {
        ("A", "V", "V*s")
    } else if (27..29).contains(&i) {
        (
            "A_equivalent_1ohm",
            "A_equivalent_1ohm",
            "A*s_equivalent_1ohm",
        )
    } else {
        ("V", "A", "C")
    }
}
fn source(v: &Bfq790VoltageForm, t: f64) -> Vec<f64> {
    let mut s = v.dc_source.clone();
    s[v.rf_source_equation] = PEAK * (std::f64::consts::TAU * F * t).cos();
    s
}
fn norm(v: &[f64], scales: &[f64]) -> f64 {
    v.iter()
        .zip(scales)
        .map(|(v, s)| (v / s).abs())
        .fold(0., f64::max)
}
fn validate_case(c: &Startup) -> Result<Bound> {
    need(
        c.schema == "metaclaw.bfq790-native-startup-be/1"
            && c.observation.case_id == "format_cost_pilot",
        "closed startup source diagnostic",
    )?;
    let b = bind(&c.observation)?;
    let text = fs::read_to_string(&c.native_deck).map_err(io)?;
    need(
        text.contains("SIN(0 0.001 2000000 0 0 90)")
            && text.contains("gmin=0")
            && text.contains("reltol=1e-10 abstol=1e-14 vntol=1e-12"),
        "exactoriginalphase/tols/source",
    )?;
    match c.observed_profile.as_str() {
        "trap_default" => need(
            text.contains("itl1=500 method=trap maxord=2") && !text.contains("itl4="),
            "actualTRAPcontrol",
        )?,
        "gear2_itl4_500" => need(
            text.contains("itl1=500 itl4=500 method=gear maxord=2"),
            "actualGEARcontrol",
        )?,
        _ => return Err(invalid("closed actualnativefailure roster")),
    };
    let owner = read(&c.native_owner)?;
    let terminal = &owner["terminal"];
    need(
        owner["exit"] == 0 && owner["forced"] == false && terminal["active_processes"] == 0,
        "actual original native owner normalexit; notnumericalsuccess",
    )?;
    Ok(b)
}
fn core(
    v: &Bfq790VoltageForm,
    x: &[f64],
) -> Result<(metaclaw_circuit::devices::vbic::Evaluation, Vec<f64>)> {
    let ix = v.package.device_element;
    let Element::StandardVbic {
        terminals,
        parameters,
        ambient_temperature_k,
    } = &v.network.elements[ix]
    else {
        return Err(Error::Dimension);
    };
    let range = v.network.internal_state_range(ix)?;
    let y = terminals
        .iter()
        .map(|j| j.map_or(0., |j| x[j]))
        .chain(range.clone().map(|i| x[i]))
        .collect::<Vec<_>>();
    Ok((
        parameters.evaluate_slices(
            terminals.map(|j| j.map_or(0., |j| x[j])),
            &x[range],
            *ambient_temperature_k,
        )?,
        y,
    ))
}
fn cap_index(v: &Bfq790VoltageForm, name: &str) -> Result<usize> {
    v.package
        .branch_names
        .iter()
        .position(|x| x == name)
        .ok_or(Error::Dimension)
}
fn sample(row: &Row, map: &Mapping, v: &Bfq790VoltageForm) -> Result<Value> {
    let x = map.x(row);
    let total = observe::native_total(row, map, v)?;
    Ok(
        json!({"time_s":row.values[0],"physical35":x.as_slice(),"raw52":row.values.as_slice(),"native_core_total_into_C_B_E_S_A":total,"native_total_terminal_sum_A":total.iter().sum::<f64>(),"native_cap7_A":map.caps.map(|i|row.values[i]),"native_NQS_aux_A":row.values[map.aux],"native_ambient_C":row.values[map.temp],"package_CBE_currents_into_A":v.package_terminal_currents_a(&x)?}),
    )
}
pub fn run(c: &Startup) -> Result<Value> {
    let b = validate_case(c)?;
    let model = model(&c.observation, &b)?;
    let v = &b.voltage;
    let mut r = Reader::open_startup_pair(&c.observation.native_raw, 1 << 20)?;
    let map = Mapping::new(&r.columns)?;
    let row0 = r.next()?.ok_or(Error::Dimension)?;
    let row1 = r.next()?.ok_or(Error::Dimension)?;
    need(
        r.next()?.is_none() && row0.values[0] == 0. && row1.values[0] > 0.,
        "actualinitialtwoacceptedrowtimes",
    )?;
    let h = row1.values[0] - row0.values[0];
    need(h <= PERIOD / 512., "actualfirststep withinoriginalhmax")?;
    let x0 = map.x(&row0).to_vec();
    let x1 = map.x(&row1).to_vec();
    source_readback(x0[14], 0., row0.values[map.temp])?;
    source_readback(x1[14], h, row1.values[map.temp])?;
    let dx = x1
        .iter()
        .zip(&x0)
        .map(|(a, b)| (a - b) / h)
        .collect::<Vec<_>>();
    let mut q0 = vec![0.; 35];
    let mut q1 = vec![0.; 35];
    let mut dq = vec![0.; 35];
    let mut f0 = vec![0.; 35];
    let mut f1 = vec![0.; 35];
    v.network.charge(&x0, &mut q0)?;
    v.network.charge(&x1, &mut q1)?;
    v.network.charge_increment(&x0, &x1, &mut dq)?;
    v.network.current(&x0, &mut f0)?;
    v.network.current(&x1, &mut f1)?;
    let s0 = source(v, 0.);
    let s1 = source(v, h);
    let j0 = v.network.analytic_jacobian(&x0)?.ok_or(Error::Dimension)?;
    let j1 = v.network.analytic_jacobian(&x1)?.ok_or(Error::Dimension)?;
    let tangent = derivatives::apply_entries(&j1, &dx)?;
    let initial = f0.iter().zip(&s0).map(|(f, s)| f - s).collect::<Vec<_>>();
    let residual = (0..35)
        .map(|i| dq[i] / h + f1[i] - s1[i])
        .collect::<Vec<_>>();
    let mut rows = Vec::new();
    for i in 0..35 {
        let (state_unit, equation_unit, charge_unit) = unit(i);
        rows.push(json!({"row":i,"state_unit":state_unit,"equation_unit":equation_unit,"charge_unit":charge_unit,"state0":x0[i],"state1":x1[i],"delta_state":x1[i]-x0[i],"finite_BE_xdot":dx[i],"Q0":q0[i],"Q1":q1[i],"stable_Qincrement":dq[i],"naive_Qincrement":q1[i]-q0[i],"Qincrement_cancellation_difference":dq[i]-(q1[i]-q0[i]),"finite_BE_Qdot":dq[i]/h,"C_at1_times_finite_xdot":tangent.charge[i],"nonlinear_vs_tangent_Qdot":dq[i]/h-tangent.charge[i],"F0":f0[i],"F1":f1[i],"source0":s0[i],"source1":s1[i],"initial_OP_F_minus_source":initial[i],"BE_residual":residual[i],"equation_scale":v.equation_scales[i],"scaled_initial_OP_residual":initial[i]/v.equation_scales[i],"scaled_BE_residual":residual[i]/v.equation_scales[i]}));
    }
    let (e0, y0) = core(v, &x0)?;
    let (e1, y1) = core(v, &x1)?;
    let Element::StandardVbic {
        parameters,
        ambient_temperature_k,
        ..
    } = &v.network.elements[v.package.device_element]
    else {
        return Err(Error::Dimension);
    };
    let dc = parameters.charge_increment(&y0, &y1, *ambient_temperature_k)?;
    let nd0 = observe::native_total(&row0, &map, v)?;
    let nd1 = observe::native_total(&row1, &map, v)?;
    let mut core_rows = Vec::new();
    for i in 0..14 {
        core_rows.push(json!({"core_row":i,"coordinate":metaclaw_circuit::devices::vbic::standard::CORE_STATE_NAMES[i],"q0":e0.charge[i],"q1":e1.charge[i],"stable_qincrement":dc[i],"f0":e0.current[i],"f1":e1.current[i],"core_BE_current_equivalent":dc[i]/h+e1.current[i],"native_total_at1":if i<4{json!(nd1[i])}else{Value::Null},"native_minus_core_BE":if i<4{json!(nd1[i]-(dc[i]/h+e1.current[i]))}else{Value::Null}}));
    }
    let bp = v.branch_power_readback(&x1, &dx)?;
    let mut caps = Vec::new();
    for (j, name) in ["CCSPAR", "CBEPCK", "CBCPCK", "CCEPCK", "CBL", "Cin", "Cout"]
        .iter()
        .enumerate()
    {
        let _ = cap_index(v, name)?;
        let p = bp
            .iter()
            .find(|p| p.name == *name)
            .ok_or(Error::Dimension)?;
        caps.push(json!({"name":name,"native_current_at0_A":row0.values[map.caps[j]],"native_current_at1_A":row1.values[map.caps[j]],"canonical_linear_BE_current_A":p.current_into_positive_a,"difference_A":row1.values[map.caps[j]]-p.current_into_positive_a,"native_power_at1_W":p.voltage_v*row1.values[map.caps[j]],"canonical_BE_power_at1_W":p.absorbed_power_w}));
    }
    let index = |name: &str| {
        r.columns
            .iter()
            .position(|(n, _)| n == name)
            .ok_or(Error::Dimension)
    };
    let wb = index("v(w_lbiasb)")?;
    let wc = index("v(w_lbiasc)")?;
    let mut windings = Vec::new();
    for (i, e) in v.network.elements.iter().enumerate() {
        if let Element::Inductor {
            positive,
            negative,
            henries,
            series_ohms,
        } = e
        {
            let k = v.network.internal_state_range(i)?.start;
            let vv = positive.map_or(0., |j| x1[j]) - negative.map_or(0., |j| x1[j]);
            windings.push(json!({"name":v.package.branch_names[i],"branch_state":k,"current0_A":x0[k],"current1_A":x1[k],"finite_di_dt_A_s":dx[k],"physical_voltage_V":vv,"series_R_drop_V":series_ohms*x1[k],"finite_BE_L_drop_V":henries*dx[k],"BE_winding_residual_V":vv-series_ohms*x1[k]-henries*dx[k]}));
        }
    }
    let audit = parameters.parameter_audit()?;
    Ok(
        json!({"schema":"metaclaw.bfq790-native-startup-be-result/1","diagnostic_complete":true,"observed_profile":c.observed_profile,"source_binding":{"spec":b.spec,"request":b.request,"binding":b.binding},"native_model108":model,"native_rows":[sample(&row0,&map,v)?,sample(&row1,&map,v)?],"time0_s":0.,"time1_s":h,"all35_rows":rows,"maximum_scaled_initial_OP_residual":norm(&initial,&v.equation_scales),"maximum_scaled_conditional_BE_residual":norm(&residual,&v.equation_scales),"conditional_existing_1e_6_row_context":norm(&residual,&v.equation_scales)<=1e-6,"core14_rows":core_rows,"core_physical_electrical_row_conservation":{"sum_F0_0through10":e0.current[..11].iter().sum::<f64>(),"sum_F1_0through10":e1.current[..11].iter().sum::<f64>(),"sum_Qincrement_0through10":dc[..11].iter().sum::<f64>(),"native_total0_sum":nd0.iter().sum::<f64>(),"native_total1_sum":nd1.iter().sum::<f64>()},"all7_native_cap_vs_canonical_BE":caps,"all_inductor_BE_windings":windings,"native_bias_intermediate_nodes_V":{"base":[row0.values[wb],row1.values[wb]],"collector":[row0.values[wc],row1.values[wc]]},"thermal":{"coordinate":29,"temperature_rise_K":[x0[29],x1[29]],"canonical_dissipated_heat_W":[e0.dissipated_power_w,e1.dissipated_power_w],"Qincrement_J":dq[29],"F1_W":f1[29],"BE_row_W":residual[29],"model_RTH_CTH_audit":audit.iter().filter(|r|r.name=="RTH"||r.name=="CTH").collect::<Vec<_>>()},"NQS":{"xf1_A_equivalent":[x0[27],x1[27]],"xf2_A_equivalent":[x0[28],x1[28]],"native_aux_A":[row0.values[map.aux],row1.values[map.aux]],"aux_minus_xf2_A":[row0.values[map.aux]-x0[28],row1.values[map.aux]-x1[28]],"BE_rows_27_28":[residual[27],residual[28]],"normalization":"explicit original1ohm current-equivalent coordinates; no omitted nativeaux"},"canonical_branch_power_using_BE_derivative":bp,"model_limits_at0_stationary":v.network.operating_limits(&x0,&vec![0.;35])?,"model_limits_at1_BE_derivative":v.network.operating_limits(&x1,&dx)?,"C_G_at0":{"dimension":j0.dimension,"charge":j0.charge,"current":j0.current},"C_G_at1":{"dimension":j1.dimension,"charge":j1.charge,"current":j1.current},"scope":"conditionalmathematicalBEreplay ofacceptedpair only; canonicalQ(x0)assumedhistory isNOTnativeQhistoryreadback. No rootfinding/trajectory/periodic/nativeadmission.","native_Qhistory_exported":false,"native_transient_admitted":false,"native_numerical_success":false,"scientific_qualified":false,"physical_qualified":false}),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn physical_units_do_not_drop_thermal_or_nqs() {
        assert_eq!(unit(29), ("K_rise", "W", "J"));
        assert_eq!(unit(28).0, "A_equivalent_1ohm");
        assert_eq!(unit(30).1, "V");
        assert_eq!((0..35).count(), 35);
    }
    #[test]
    fn linear_be_charge_increment_has_known_independent_identity() {
        use metaclaw_circuit::network::Network;
        let n = Network {
            node_count: 1,
            elements: vec![
                Element::Resistor {
                    positive: Some(0),
                    negative: None,
                    ohms: 2.,
                },
                Element::Capacitor {
                    positive: Some(0),
                    negative: None,
                    farads: 3.,
                },
            ],
        };
        let mut dq = vec![0.];
        n.charge_increment(&[1.], &[2.], &mut dq).unwrap();
        let mut f = vec![0.];
        n.current(&[2.], &mut f).unwrap();
        assert_eq!(dq[0] / 0.5 + f[0], 7.);
    }
}
