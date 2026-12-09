//! Opt-in exact unit-ratio lossless transformers around real grounded R/R||L.
//! No synthetic noise: each original resistor remains a native 300K primitive.
use super::*;
use std::collections::BTreeMap;

pub(super) const PROFILE: &str = "grounded-resistors-unit-transformers/1";
const AC_POLICY: &str = ".OPTIONS LINSOL-AC TYPE=LAPACK\n+ TR_SCALE=0 TR_AMD=0 TR_BTF=0\n+ TR_GLOBAL_AMD=0 TR_GLOBAL_BTF=0\n+ TR_PARTITION=0 TR_SINGLETON_FILTER=0\n";

fn physical_line(part: &Part, positive: &str, negative: &str) -> String {
    format!(
        "{} {positive} {negative} {:.17e}{}\n",
        part.name,
        part.value_si,
        if part.kind == Kind::R {
            " TEMP=26.85"
        } else {
            ""
        }
    )
}

/// Vs(p,x)=0; E(x,n)=V(s,0); F(0,s)=I(Vs). Thus Vp-Vn=Vs and
/// Isecondary=Iprimary. E/F powers cancel; neither adds a noise primitive.
pub(super) fn subcircuit(rlc: &Rlc) -> Result<String> {
    rlc.validate_roster()?;
    let parts = rlc
        .parts
        .iter()
        .map(|p| (p.name.as_str(), p))
        .collect::<BTreeMap<_, _>>();
    let mut emitted = BTreeSet::new();
    let mut text = String::from(
        "* Opt-in grounded real R/R||L, lossless unit-ratio E/F, explicit independent 0V senses.\n.SUBCKT EM_N8_RLC P1 P2\n",
    );
    for part in &rlc.parts {
        if emitted.contains(&part.name) {
            continue;
        }
        if part.kind == Kind::R {
            let label = &part.name;
            let secondary = format!("T_{label}");
            let middle = format!("X_{label}");
            text += &format!(
                "VS_{label} {} {middle} 0\nE_{label} {middle} {} {secondary} 0 1\nF_{label} 0 {secondary} VS_{label} 1\n",
                part.positive, part.negative
            );
            text += &physical_line(part, &secondary, "0");
            let mate_name = format!("L{}", &part.name[1..]);
            if let Some(mate) = parts.get(mate_name.as_str()) {
                require(
                    mate.kind == Kind::L
                        && mate.positive == part.positive
                        && mate.negative == part.negative,
                    "grounded Foster R/L pair identity or orientation changed",
                )?;
                text += &physical_line(mate, &secondary, "0");
                emitted.insert(mate.name.clone());
            } else {
                require(
                    part.name.starts_with("RDI") || part.name.starts_with("RDO"),
                    "only the original sixteen bulk R may have no parallel L",
                )?;
            }
        } else {
            require(
                part.kind == Kind::C || part.name.starts_with("LMAIN"),
                "unpaired skin inductor in grounded realization",
            )?;
            text += &physical_line(part, &part.positive, &part.negative);
        }
        emitted.insert(part.name.clone());
    }
    require(emitted.len() == 417, "every original R/L/C emitted once")?;
    Ok(text + ".ENDS EM_N8_RLC\n")
}

pub(super) fn ac_policy(deck: String) -> Result<String> {
    require(
        deck.ends_with(".END\n") && !deck.contains("LINSOL"),
        "one fixed source deck without an existing solver override required",
    )?;
    Ok(format!("{}{AC_POLICY}.END\n", &deck[..deck.len() - 5]))
}

/// Official Xyce7.10 device-name conversion moves a branch device's type before
/// its hierarchy. N(...) already names an internal solution variable explicitly.
fn native_variable(expression: &str) -> Result<String> {
    let expression = expression.to_ascii_lowercase();
    require(
        expression.is_ascii()
            && expression.ends_with(')')
            && ["i(", "v(", "n("].iter().any(|p| expression.starts_with(p)),
        "fixed physical native expression required",
    )?;
    let mut name = expression[2..expression.len() - 1].to_string();
    if expression.starts_with("i(") {
        if let Some((context, local)) = name.rsplit_once(':') {
            require(!local.is_empty(), "native branch local name required")?;
            name = format!("{}:{context}:{}", &local[..1], &local[1..]);
        }
        name += "_branch";
    }
    Ok(name)
}

fn em_names(rlc: &Rlc, coupled: bool) -> Result<BTreeSet<String>> {
    let mut names = BTreeSet::new();
    let node = |name: &str| match name {
        "0" => None,
        "P1" => Some(if coupled { "ep1" } else { "p1" }.to_string()),
        "P2" => Some(if coupled { "ep2" } else { "p2" }.to_string()),
        _ => Some(format!("xem:{name}").to_ascii_lowercase()),
    };
    for part in &rlc.parts {
        for n in [&part.positive, &part.negative] {
            if let Some(n) = node(n) {
                names.insert(n);
            }
        }
        if part.kind == Kind::L {
            names.insert(native_variable(&format!("i(xem:{})", part.name))?);
        }
        if part.kind == Kind::R {
            names.insert(format!("xem:t_{}", part.name).to_ascii_lowercase());
            names.insert(format!("xem:x_{}", part.name).to_ascii_lowercase());
            for prefix in ["VS_", "E_"] {
                names.insert(native_variable(&format!("i(xem:{prefix}{})", part.name))?);
            }
        }
    }
    Ok(names)
}

pub(super) fn name_roster(rlc: &Rlc, binding: &Value) -> Result<Value> {
    let mut passive = em_names(rlc, false)?;
    passive.extend(["vp1_branch".into(), "vp2_branch".into()]);
    let mut coupled = em_names(rlc, true)?;
    let rows = binding["rows"].as_array().ok_or("full230 binding rows")?;
    require(rows.len() == 230, "exact230 physical binding required")?;
    for row in &rows[..23] {
        coupled.insert(native_variable(
            row["native_column"]
                .as_str()
                .ok_or("core native expression")?,
        )?);
    }
    coupled.extend(
        [
            "vin",
            "cq",
            "cc",
            "bb",
            "ep1",
            "ep2",
            "vsig_branch",
            "vic_branch",
            "vp1_branch",
            "vp2_branch",
        ]
        .map(str::to_string),
    );
    require(
        passive.len() == 1251 && coupled.len() == 1280,
        "grounded profile exact1251/1280 native unknown counts",
    )?;
    for row in rows {
        require(
            coupled.contains(&native_variable(
                row["native_column"]
                    .as_str()
                    .ok_or("physical native expression")?,
            )?),
            "every original230 physical coordinate must remain bound",
        )?;
    }
    Ok(
        json!({"profile":PROFILE,"passive_unknowns":1251,"coupled_unknowns":1280,
        "native_unknowns_ceiling":1280,"physical_states":230,
        "passive_native_names":passive,"coupled_native_names":coupled}),
    )
}

pub(super) fn check_native_names(text: &str, expected: &Value) -> Result<Value> {
    let mut lines = text.lines().filter(|l| !l.trim().is_empty());
    require(
        lines.next() == Some("HEADER"),
        "native solution-name header required",
    )?;
    let mut names = BTreeSet::new();
    let mut indices = BTreeSet::new();
    for line in lines {
        let row = line.split_whitespace().collect::<Vec<_>>();
        require(row.len() == 2, "fixed native index/name record required")?;
        let index = row[0].parse::<usize>()?;
        require(
            index < 1280 && indices.insert(index) && names.insert(row[1].to_ascii_lowercase()),
            "duplicate or out-of-bound native solution index/name",
        )?;
    }
    let target = expected["coupled_native_names"]
        .as_array()
        .ok_or("exact coupled native name roster")?
        .iter()
        .map(|v| v.as_str().map(str::to_string).ok_or("native name"))
        .collect::<std::result::Result<BTreeSet<_>, _>>()?;
    require(
        indices.len() == 1280 && names == target,
        "all1280 grounded-profile native unknowns must match exactly",
    )?;
    Ok(json!({"profile":PROFILE,"native_unknowns":1280,"all230_physical_bound":true}))
}

pub(super) fn metadata() -> Value {
    json!({"profile":PROFILE,"unit_transformers":208,"independent_zero_volt_senses":208,
        "native_control_sources":{"E":208,"F":208},"physical_R_L_C":[208,200,9],
        "physical_noise_resistors":208,"compressed_KYP_noise_rank":200,
        "power_identity":"Vp-Vn=Vsec;Isecondary=Iprimary;pE+pF=0;Psense=0",
        "noise_identity":"all208 real grounded R Norton2kBT/R sources map to original kBT*(-A-A^T); no synthetic source",
        "primary":"https://xyce.sandia.gov/download/2068/?tmstv=1754510749",
        "primary_sections":"Xyce7.10 Referencep232-234: linear E and F; F requires independent V control; explicit0V sense",
        "native_go":false})
}

pub(super) fn noise_accounting() -> Value {
    json!({"native":{"resistors":215,"EM_resistors":208,"external_resistors":["RSOURCE","RLOAD","RE","RCC","RBB"],
        "wrapper_resistors":["XQ:Rsub","XQ:Rt"],"intrinsic_Q_primitives":15,"independent_primitives":230,
        "DNO_device_groups":216,"supplemental_intrinsic_DNO_columns":15,"printed_DNO_columns":231},
        "Rust":{"channels":221,"EM_covariance_channels":200,"external_resistors":5,
            "device_channels":16,"intrinsic_Q_primitives":15,"substrate_wrapper_channels":1,
            "represented_native_primitive_covariance_count":229},
        "Rsub":{"nodes":["XQ:s1","bn"],"resistance_ohms_at_Nx4":700.,
            "role":"electrical substrate wrapper, modeled stochastic current channel; Csub17fF is noiseless"},
        "Rt":{"nodes":["XQ:t","0"],"native_resistor_literal":1e9,
            "role":"original temperature-node shunt; node voltage is deltaT[K], deterministic row is heat flow[W], effective thermal resistance1e9K/W in the electrothermal analogue",
            "deterministic_term_modeled":true,"stochastic_channel_modeled":false,
            "raw_output_DNO_units":"V^2/Hz at the measured load, one-sided native convention",
            "maximum_DNO_over_raw_ONOISE":1e-6,"subtracted_from_raw_total":false},
        "comparison":"all230 native primitives are retained, but Rt noise is explicitly unrepresented; compare unchanged raw totals with0.001 relative gate and bound Rt separately. Eight additional EM bulk-resistor directions are covariance-compressed, not omitted.",
        "synthetic_heat_flow_noise_added":false,"noise_semantics_changed":false})
}
