//! Literal committee-1.2 defaults and the historical Infineon parameter card.
//! Manufacturer data keeps its original notice in data/bfq790-2015.lib.
use super::*;
use std::collections::BTreeMap;
use std::sync::OnceLock;

pub const BFQ790_CARD: &str = include_str!("../data/bfq790-2015.lib");
pub const DEFAULTS_SOURCE: &str =
    "VBIC committee release1.2 vbic_4T_it_xf C DefaultParameters[108]";

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum StandardCard {
    Bfq790June2015,
    Bfq790June2015Ngspice44Effective,
    /// A literal NPN numerical model, carrying no manufacturer-fit assertion.
    Literal {
        identity: String,
        parameters: BTreeMap<String, f64>,
    },
}
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Bfq790CompatibilityProfile {
    #[default]
    LiteralCommittee12,
    Ngspice44EffectiveV1,
}
impl Bfq790CompatibilityProfile {
    pub fn is_literal(&self) -> bool {
        *self == Self::LiteralCommittee12
    }
    pub fn parameters(self, thermal_profile: ThermalProfile) -> StandardVbicParameters {
        match self {
            Self::LiteralCommittee12 => StandardVbicParameters::bfq790_2015(thermal_profile),
            Self::Ngspice44EffectiveV1 => {
                StandardVbicParameters::bfq790_ngspice44_effective(thermal_profile)
            }
        }
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EffectiveParameterOverride {
    pub name: String,
    pub literal_value: f64,
    pub effective_value: f64,
    pub authority: String,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompatibilityAudit {
    pub profile: Option<Bfq790CompatibilityProfile>,
    pub provenance: String,
    pub overrides: Vec<EffectiveParameterOverride>,
    pub parameters: Vec<ParameterAudit>,
    pub native_executed: bool,
    pub native_noise_supported: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ParameterAudit {
    pub name: String,
    pub standard_default: f64,
    pub resolved: f64,
    pub explicitly_provided: bool,
    pub disposition: String,
}
#[derive(Deserialize)]
struct DefaultRow {
    name: String,
    value: f64,
}
fn defaults() -> &'static BTreeMap<String, f64> {
    static VALUE: OnceLock<BTreeMap<String, f64>> = OnceLock::new();
    VALUE.get_or_init(|| {
        let rows: Vec<DefaultRow> =
            serde_json::from_str(include_str!("../data/vbic12-defaults.json"))
                .expect("reviewed compile-time committee defaults");
        rows.into_iter().map(|r| (r.name, r.value)).collect()
    })
}

/// Deliberately parses only a .MODEL parameter continuation, not a SPICE deck.
/// Unknowns, duplicate aliases and simulator-specific active extensions refuse.
pub fn parse_model_parameters(text: &str) -> Result<BTreeMap<String, f64>> {
    if text.len() > 65_536 {
        return Err(Error::Budget);
    }
    let mut result = BTreeMap::new();
    let mut model_headers = 0usize;
    for line in text
        .lines()
        .map(str::trim)
        .filter(|line| line.to_ascii_uppercase().starts_with(".MODEL "))
    {
        model_headers += 1;
        if model_headers > 1 {
            return Err(Error::Unsupported("one literal model header only".into()));
        }
        let tokens = line.split_whitespace().collect::<Vec<_>>();
        if tokens
            .get(2)
            .map(|s| s.trim_end_matches('(').to_ascii_uppercase())
            != Some("NPN".into())
        {
            return Err(Error::Unsupported(
                "this literal standard VBIC profile is NPN only".into(),
            ));
        }
        if tokens
            .iter()
            .skip(3)
            .any(|t| !t.eq_ignore_ascii_case("LEVEL=4("))
        {
            return Err(Error::Unsupported(
                "unsupported literal model-header dialect/field".into(),
            ));
        }
    }
    for token in text
        .lines()
        .filter_map(|line| line.trim().strip_prefix('+'))
        .flat_map(str::split_whitespace)
    {
        let token = token.trim_end_matches(')');
        if token.is_empty() {
            continue;
        }
        let (name, literal) = token
            .split_once('=')
            .ok_or_else(|| Error::InvalidInput("VBIC parameter assignment".into()))?;
        let name = name.to_ascii_uppercase();
        let value: f64 = literal
            .parse()
            .map_err(|_| Error::InvalidInput(format!("VBIC finite SI literal {name}")))?;
        let mantissa = literal.split(['e', 'E']).next().unwrap_or(literal);
        if !value.is_finite() || (value == 0. && mantissa.bytes().any(|b| matches!(b, b'1'..=b'9')))
        {
            return Err(Error::NonFinite);
        }
        if result.insert(name, value).is_some() {
            return Err(Error::InvalidInput("duplicate VBIC field".into()));
        }
        if result.len() > 110 {
            return Err(Error::Budget);
        }
    }
    if result.is_empty() {
        return Err(Error::InvalidInput("empty VBIC parameter card".into()));
    }
    Ok(result)
}

pub(super) fn resolve(
    card: &StandardCard,
) -> Result<(String, BTreeMap<String, f64>, Vec<ParameterAudit>)> {
    static BFQ: OnceLock<BTreeMap<String, f64>> = OnceLock::new();
    let (identity, provided) = match card {
        StandardCard::Bfq790June2015 | StandardCard::Bfq790June2015Ngspice44Effective => (
            if matches!(card, StandardCard::Bfq790June2015) {
                "Infineon BFQ790 v1.0 June2015 literal VBIC1.2"
            } else {
                "Infineon BFQ790 June2015 ngspice44-effective-v1 deterministic parameters; committee1.2 equations"
            },
            BFQ.get_or_init(|| {
                parse_model_parameters(BFQ790_CARD).expect("reviewed compile-time BFQ790 card")
            })
            .clone(),
        ),
        StandardCard::Literal {
            identity,
            parameters,
        } => {
            if identity.trim().is_empty() || identity.len() > 4096 {
                return Err(Error::InvalidInput("literal VBIC identity".into()));
            }
            if parameters.len() > 110 || parameters.keys().any(|key| key.len() > 32) {
                return Err(Error::Budget);
            }
            (identity.as_str(), parameters.clone())
        }
    };
    let mut supplied = BTreeMap::new();
    for (key, value) in provided {
        if matches!(key.to_ascii_uppercase().as_str(), "XRB" | "XRC") && value != 0. {
            return Err(Error::Unsupported("nonzero historical XRB/XRC aliases require an explicit simulator dialect; spell independent committee exponents instead".into()));
        }
        let canonical = match key.to_ascii_uppercase().as_str() {
            // Infineon's historical SPICE aliases bind extrinsic coefficients;
            // intrinsic exponents retain their independently declared defaults.
            "XRB" => "XRBX".to_string(),
            "XRC" => "XRCX".to_string(),
            _ => key.to_ascii_uppercase(),
        };
        if !defaults().contains_key(&canonical) {
            return Err(Error::Unsupported(format!(
                "unknown standard VBIC field {key}"
            )));
        }
        if !value.is_finite() {
            return Err(Error::NonFinite);
        }
        if supplied.insert(canonical, value).is_some() {
            return Err(Error::InvalidInput("duplicate VBIC field/alias".into()));
        }
    }
    let mut values = defaults().clone();
    values.extend(supplied.clone());
    if matches!(card, StandardCard::Bfq790June2015Ngspice44Effective) {
        values.insert("RBP".into(), 0.01);
        values.insert("CTH".into(), 1e-12);
    }
    if values["VERS"] != 1.2
        || values["VREV"] != 0.
        || values["VBBE"] != 0.
        || values["DTEMP"] != 0.
    {
        return Err(Error::Unsupported(
            "only literal VBIC1.2, VREV0, inactive VBBE0 and reference-bound DTEMP0 admitted"
                .into(),
        ));
    }
    if values["QBM"] != 0. && values["QBM"] != 1. {
        return Err(Error::InvalidInput("VBIC QBM must be 0 or 1".into()));
    }
    let audit = defaults()
        .iter()
        .map(|(name, default)| ParameterAudit {
            name: name.clone(),
            standard_default: *default,
            resolved: values[name],
            explicitly_provided: supplied.contains_key(name),
            disposition: if ["NBBE", "IBBE", "TVBBE1", "TVBBE2", "TNBBE", "EBBE"]
                .contains(&name.as_str())
            {
                "dormant because VBBE=0; active breakdown explicitly unsupported"
            } else if ["VERS", "VREV", "VBBE"].contains(&name.as_str()) {
                "admission discriminator"
            } else {
                "constitutive parameter"
            }
            .into(),
        })
        .collect();
    Ok((identity.into(), values, audit))
}
