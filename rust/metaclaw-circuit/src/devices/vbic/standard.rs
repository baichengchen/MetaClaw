//! Standard four-terminal VBIC1.2, independent of the IHP-specific wrapper.
//!
//! Historical BFQ790 parameters are literal manufacturer data, not a silicon
//! qualification. This first topology admits positive intrinsic R and TD only;
//! ideal shorts and zero-delay elaboration explicitly refuse before allocation.
mod amplifier;
mod card;
pub use amplifier::{
    AmplifierScales, Bfq790Amplifier, Bfq790AmplifierRecipe, Bfq790VoltageForm, BiasChoke,
    BranchPowerReadback, EmitterConnection, PackageBinding, RefinedVoltageDrive,
    SignedCurrentState, ThermalEquationScale,
};
mod noise;
mod package;
mod validity;
use super::{Evaluation, VbicParameters};
use crate::{Error, Result, finite};
pub use card::{
    BFQ790_CARD, Bfq790CompatibilityProfile, CompatibilityAudit, DEFAULTS_SOURCE,
    EffectiveParameterOverride, ParameterAudit, StandardCard, parse_model_parameters,
};
pub use noise::STANDARD_NOISE_CHANNELS;
pub use package::{Bfq790Package, PackagePart};
use serde::{Deserialize, Serialize};
pub use validity::{ProspectiveNumericalRegion, StandardStressReport};

/// Test-only observation of values already computed by the constitutive core.
/// Disabled by default; this neither changes nor replaces any current stamp.
#[cfg(test)]
pub(crate) mod irbp_precision_observer {
    use std::cell::RefCell;

    #[derive(Clone, Copy, serde::Serialize)]
    pub(crate) struct Sample {
        pub bp_v: f64,
        pub cx_v: f64,
        pub qbp: f64,
        pub rbp_ohm: f64,
        pub irbp_a: f64,
        pub temperature_k: f64,
    }
    std::thread_local! {
        static OBSERVATION: RefCell<Option<Vec<Sample>>> = const { RefCell::new(None) };
    }
    pub(crate) fn begin() {
        OBSERVATION.with(|cell| *cell.borrow_mut() = Some(Vec::new()));
    }
    pub(crate) fn record(sample: Sample) {
        OBSERVATION.with(|cell| {
            if let Some(samples) = cell.borrow_mut().as_mut() {
                samples.push(sample);
            }
        });
    }
    pub(crate) fn take() -> Vec<Sample> {
        OBSERVATION.with(|cell| cell.borrow_mut().take().unwrap_or_default())
    }
}

pub const CORE_STATE_COUNT: usize = 14;
pub const CORE_INTERNAL_COUNT: usize = 10;
pub const CORE_STATE_NAMES: [&str; 14] = [
    "c",
    "b",
    "e",
    "s",
    "cx",
    "ci",
    "bx",
    "bi",
    "ei",
    "bp",
    "si",
    "xf1",
    "xf2",
    "temperature_rise_k",
];
pub const CORE_NOISE_NAMES: [&str; 12] = [
    "ibei-shot-flicker",
    "ibex-shot-flicker",
    "forward-transport-shot",
    "ibep-shot-flicker",
    "rcx-thermal",
    "rci-thermal",
    "rbx-thermal",
    "rbi-thermal",
    "re-thermal",
    "rbp-thermal",
    "rs-thermal",
    "parasitic-transport-shot",
];

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ThermalProfile {
    /// Explicit isothermal profile. Historical simulator defaults vary; this
    /// profile never infers self-heating from the presence of RTH.
    Isothermal,
    /// Published optional external-thermal-node variant, retained as an
    /// unshunted internal heat DOF. Literal RTH20.05/CTH0 stay unchanged.
    /// This does not assert that a native four-node Q with SELFT1 creates a
    /// thermal node: ngspice44 grounds its omitted fifth thermal terminal.
    SelfHeatingCard2015,
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct StandardVbicParameters {
    pub card: StandardCard,
    pub thermal_profile: ThermalProfile,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub numerical_region: Option<ProspectiveNumericalRegion>,
}
impl StandardVbicParameters {
    pub fn bfq790_ngspice44_effective(thermal_profile: ThermalProfile) -> Self {
        Self {
            card: StandardCard::Bfq790June2015Ngspice44Effective,
            thermal_profile,
            numerical_region: None,
        }
    }
    pub fn compatibility_profile(&self) -> Option<Bfq790CompatibilityProfile> {
        match self.card {
            StandardCard::Bfq790June2015 => Some(Bfq790CompatibilityProfile::LiteralCommittee12),
            StandardCard::Bfq790June2015Ngspice44Effective => {
                Some(Bfq790CompatibilityProfile::Ngspice44EffectiveV1)
            }
            _ => None,
        }
    }
    pub fn compatibility_audit(&self) -> Result<CompatibilityAudit> {
        let ng = matches!(
            self.compatibility_profile(),
            Some(Bfq790CompatibilityProfile::Ngspice44EffectiveV1)
        );
        let overrides = if ng {
            vec![EffectiveParameterOverride{name:"RBP".into(),literal_value:0.001,effective_value:0.01,authority:"Audited parser snapshot vbicmpar.c R_MIN=.01; official44 version binding pending".into()},EffectiveParameterOverride{name:"CTH".into(),literal_value:0.,effective_value:1e-12,authority:"Audited parser snapshot vbicsetup.c CTH>=1e-12; official44 version binding pending".into()}]
        } else {
            Vec::new()
        };
        Ok(CompatibilityAudit{profile:self.compatibility_profile(),provenance:if ng {"Proposed ngspice44-effective-v1 deterministic parameter recipe from audited retained parser snapshots/manual44; official44 source/executable binding remains pending. Exactly2 overrides; explicit SELFT and published fifth thermal terminal required for future nativeSH. No native execution or universal engine/card claim."} else {"Literal committee1.2/default parameter semantics; no simulator-effective substitutions"}.into(),overrides,parameters:self.parameter_audit()?,native_executed:false,native_noise_supported:false})
    }
    pub fn admit_noise(&self) -> Result<()> {
        if matches!(
            self.compatibility_profile(),
            Some(Bfq790CompatibilityProfile::Ngspice44EffectiveV1)
        ) {
            return Err(Error::Unsupported("ngspice44-effective profile is deterministic only: upstream noise has RBP incidence/RS/ICCP omissions; no noise provider admitted".into()));
        }
        Ok(())
    }
    pub fn bfq790_2015(thermal_profile: ThermalProfile) -> Self {
        Self {
            card: StandardCard::Bfq790June2015,
            thermal_profile,
            numerical_region: None,
        }
    }
    pub fn parameter_audit(&self) -> Result<Vec<ParameterAudit>> {
        let mut audit = card::resolve(&self.card)?.2;
        if self.thermal_profile == ThermalProfile::Isothermal {
            for row in &mut audit {
                if matches!(row.name.as_str(), "RTH" | "CTH") {
                    row.disposition =
                        "retained but dormant under explicit isothermal thermal profile".into();
                }
            }
        }
        Ok(audit)
    }
    pub fn identity(&self) -> Result<String> {
        Ok(card::resolve(&self.card)?.0)
    }
    pub fn validate(&self) -> Result<()> {
        if let Some(region) = &self.numerical_region {
            region.validate()?;
            if self.compatibility_profile().is_some() && region.maximum_frequency_hz > 6e9 {
                return Err(Error::Unsupported(
                    "BFQ790 declared package band ends at6GHz".into(),
                ));
            }
        }
        self.core_parameters()?.validate_core()
    }
    pub fn admit_frequencies(&self, frequencies: &[f64]) -> Result<()> {
        self.validate()?;
        finite(frequencies)?;
        let limit = match (&self.card, &self.numerical_region) {
            (
                StandardCard::Bfq790June2015 | StandardCard::Bfq790June2015Ngspice44Effective,
                region,
            ) => region.as_ref().map_or(6e9, |r| r.maximum_frequency_hz),
            (StandardCard::Literal { .. }, Some(region)) => region.maximum_frequency_hz,
            (StandardCard::Literal { .. }, None) => {
                if frequencies.iter().all(|f| *f == 0.) {
                    return Ok(());
                }
                return Err(Error::Unsupported(
                    "literal VBIC requires its own explicit finite spectral contract".into(),
                ));
            }
        };
        if frequencies.iter().any(|f| f.abs() > limit) {
            return Err(Error::Unsupported(
                "standard VBIC card/package frequency or declared region exceeded".into(),
            ));
        }
        Ok(())
    }
    pub fn admit_periodic_reference(
        &self,
        context: &crate::PeriodicReferenceContext,
    ) -> Result<Option<crate::PeriodicReferenceAdmission>> {
        context.validate()?;
        self.validate()?;
        if !matches!(
            context.method,
            crate::periodic::IntegrationMethod::TrBdf2
                | crate::periodic::IntegrationMethod::ConstrainedTrBdf2
        ) {
            return Err(Error::Unsupported("standard VBIC periodic numerical reference currently requires an explicit TR-BDF2 method".into()));
        }
        let region = self.numerical_region.as_ref().ok_or_else(|| {
            Error::Unsupported(
                "named finite numerical region required for periodic reference".into(),
            )
        })?;
        if let Some(binding) = &context.physical_spectral {
            self.admit_frequencies(&binding.physical_frequencies_hz)?;
        } else {
            let maximum = context.maximum_represented_frequency_hz()?;
            self.admit_frequencies(&[-maximum, 0., maximum])?;
        }
        let contract = crate::PeriodicModelContract {
            model_identity: self.identity()?,
            thermal_profile: serde_json::to_value(self.thermal_profile)
                .map_err(|_| Error::NonFinite)?
                .as_str()
                .ok_or(Error::NonFinite)?
                .into(),
            numerical_region: serde_json::to_value(region).map_err(|_| Error::NonFinite)?,
            maximum_admitted_frequency_hz: region.maximum_frequency_hz,
            parameter_binding: if context.physical_spectral.is_some() {
                Some(serde_json::to_value(self.parameter_audit()?).map_err(|_| Error::NonFinite)?)
            } else {
                None
            },
        };
        Ok(Some(crate::PeriodicReferenceAdmission::finite(
            context,
            vec![contract],
        )?))
    }
    pub fn evaluate(&self, state: &[f64], ambient_temperature_k: f64) -> Result<Evaluation> {
        self.validate()?;
        let p = self.core_parameters()?;
        if p.self_heating && ambient_temperature_k != p.tnom_k {
            return Err(Error::Unsupported("standard electrothermal reference admission currently requires ambient=TNOM; arbitrary ambient SH unqualified".into()));
        }
        super::evaluate::evaluate_core(&p, state, ambient_temperature_k)
    }
    pub fn evaluate_slices(
        &self,
        pins: [f64; 4],
        internal: &[f64],
        ambient: f64,
    ) -> Result<Evaluation> {
        if internal.len() != CORE_INTERNAL_COUNT {
            return Err(Error::Dimension);
        }
        let mut state = [0.; CORE_STATE_COUNT];
        state[..4].copy_from_slice(&pins);
        state[4..].copy_from_slice(internal);
        self.evaluate(&state, ambient)
    }
    /// Same standard-core constitutive law with its BP-CX derived coordinate
    /// supplied by a checked spectral state probe. No current is subtracted
    /// after stamping, and the full branch power uses this same voltage.
    pub fn evaluate_slices_with_rbp_probe(
        &self,
        pins: [f64; 4],
        internal: &[f64],
        ambient: f64,
        rbp_drop_v: f64,
    ) -> Result<Evaluation> {
        self.validate()?;
        if internal.len() != CORE_INTERNAL_COUNT {
            return Err(Error::Dimension);
        }
        let p = self.core_parameters()?;
        if p.self_heating && ambient != p.tnom_k {
            return Err(Error::Unsupported("standard electrothermal reference admission currently requires ambient=TNOM; arbitrary ambient SH unqualified".into()));
        }
        let mut state = [0.; CORE_STATE_COUNT];
        state[..4].copy_from_slice(&pins);
        state[4..].copy_from_slice(internal);
        super::evaluate::evaluate_core_with_probe(&p, &state, ambient, Some(rbp_drop_v))
    }
    pub fn initial_internal(&self, pins: [f64; 4]) -> [f64; CORE_INTERNAL_COUNT] {
        [
            pins[0], pins[0], pins[1], pins[1], pins[2], pins[0], pins[3], 0., 0., 0.,
        ]
    }
    pub fn charge_increment(&self, from: &[f64], to: &[f64], ambient: f64) -> Result<Vec<f64>> {
        Ok(self.charge_increment_parts(from, to, ambient)?.delta)
    }
    pub(crate) fn charge_increment_parts(
        &self,
        from: &[f64],
        to: &[f64],
        ambient: f64,
    ) -> Result<crate::charge_increment::PrimitiveDifference> {
        let a = self.evaluate(from, ambient)?;
        let b = self.evaluate(to, ambient)?;
        let p = self.core_parameters()?;
        let mut delta: Vec<_> = b.charge.iter().zip(&a.charge).map(|(b, a)| b - a).collect();
        delta[11] = p.td * (to[11] - from[11]);
        delta[12] = (p.td / 3.) * (to[12] - from[12]);
        delta[13] = if p.self_heating {
            p.cth * (to[13] - from[13])
        } else {
            0.
        };
        finite(&delta)?;
        Ok(crate::charge_increment::PrimitiveDifference {
            from: a.charge,
            to: b.charge,
            delta,
        })
    }
    fn core_parameters(&self) -> Result<VbicParameters> {
        // Registered card bytes are immutable. Cache only that resolved card;
        // caller-editable literal maps and region contracts are never cached.
        if let Some(profile) = self.compatibility_profile() {
            static ISO: std::sync::OnceLock<VbicParameters> = std::sync::OnceLock::new();
            static SH: std::sync::OnceLock<VbicParameters> = std::sync::OnceLock::new();
            static NG_ISO: std::sync::OnceLock<VbicParameters> = std::sync::OnceLock::new();
            static NG_SH: std::sync::OnceLock<VbicParameters> = std::sync::OnceLock::new();
            let heating = matches!(self.thermal_profile, ThermalProfile::SelfHeatingCard2015);
            let cache = match (profile, heating) {
                (Bfq790CompatibilityProfile::LiteralCommittee12, false) => &ISO,
                (Bfq790CompatibilityProfile::LiteralCommittee12, true) => &SH,
                (Bfq790CompatibilityProfile::Ngspice44EffectiveV1, false) => &NG_ISO,
                (Bfq790CompatibilityProfile::Ngspice44EffectiveV1, true) => &NG_SH,
            };
            return Ok(cache
                .get_or_init(|| {
                    Self::build_core_parameters(&self.card, heating)
                        .expect("reviewed immutable BFQ790 standard core")
                })
                .clone());
        }
        Self::build_core_parameters(
            &self.card,
            matches!(self.thermal_profile, ThermalProfile::SelfHeatingCard2015),
        )
    }
    fn build_core_parameters(card: &StandardCard, self_heating: bool) -> Result<VbicParameters> {
        let (identity, values, _) = card::resolve(card)?;
        let v = |name: &str| values[name];
        if ["RCX", "RCI", "RBX", "RBI", "RE", "RS", "RBP", "TD"]
            .iter()
            .any(|name| v(name) <= 0.)
        {
            return Err(Error::Unsupported("this exposed standard VBIC topology requires positive intrinsic R and TD; exact zero topology not implemented".into()));
        }
        let p = VbicParameters {
            identity,
            nx: 1,
            polarity: 1.,
            tnom_k: v("TNOM") + 273.15,
            temperature_offset_k: v("DTEMP"),
            self_heating,
            rcx: v("RCX"),
            rci: v("RCI"),
            rbx: v("RBX"),
            rbi: v("RBI"),
            re: v("RE"),
            rs: v("RS"),
            rbp: v("RBP"),
            vo: v("VO"),
            gamm: v("GAMM"),
            hrcf: v("HRCF"),
            is: v("IS"),
            isrr: v("ISRR"),
            nf: v("NF"),
            nr: v("NR"),
            qbm: v("QBM") != 0.,
            nkf: v("NKF"),
            isp: v("ISP"),
            wsp: v("WSP"),
            nfp: v("NFP"),
            fc: v("FC"),
            cbeo: v("CBEO"),
            cje: v("CJE"),
            pe: v("PE"),
            me: v("ME"),
            aje: v("AJE"),
            cbco: v("CBCO"),
            cjc: v("CJC"),
            pc: v("PC"),
            mc: v("MC"),
            ajc: v("AJC"),
            vrt: v("VRT"),
            art: v("ART"),
            qco: v("QCO"),
            cjep: v("CJEP"),
            cjcp: v("CJCP"),
            ps: v("PS"),
            ms: v("MS"),
            ajs: v("AJS"),
            ccso: v("CCSO"),
            ibei: v("IBEI"),
            wbe: v("WBE"),
            nei: v("NEI"),
            iben: v("IBEN"),
            nen: v("NEN"),
            ibci: v("IBCI"),
            nci: v("NCI"),
            ibcn: v("IBCN"),
            ncn: v("NCN"),
            ibeip: v("IBEIP"),
            ibenp: v("IBENP"),
            ibcip: v("IBCIP"),
            ncip: v("NCIP"),
            ibcnp: v("IBCNP"),
            ncnp: v("NCNP"),
            vef: v("VEF"),
            ver: v("VER"),
            ikf: v("IKF"),
            ikr: v("IKR"),
            ikp: v("IKP"),
            tf: v("TF"),
            qtf: v("QTF"),
            xtf: v("XTF"),
            vtf: v("VTF"),
            itf: v("ITF"),
            tr: v("TR"),
            td: v("TD"),
            avc1: v("AVC1"),
            avc2: v("AVC2"),
            rth: v("RTH"),
            cth: v("CTH"),
            ea: v("EA"),
            eaie: v("EAIE"),
            eaic: v("EAIC"),
            eais: v("EAIS"),
            eane: v("EANE"),
            eanc: v("EANC"),
            eans: v("EANS"),
            eap: v("EAP"),
            xre: v("XRE"),
            xrci: v("XRCI"),
            xrcx: v("XRCX"),
            xrbi: v("XRBI"),
            xrbx: v("XRBX"),
            xrbp: v("XRBP"),
            xrs: v("XRS"),
            xvo: v("XVO"),
            xis: v("XIS"),
            xii: v("XII"),
            xin: v("XIN"),
            xikf: v("XIKF"),
            xisr: v("XISR"),
            dear: v("DEAR"),
            tnf: v("TNF"),
            tavc: v("TAVC"),
            kfn: v("KFN"),
            afn: v("AFN"),
            bfn: v("BFN"),
            gmin: 0.,
            substrate_wrapper_ohms: 0.,
            substrate_wrapper_farads: 0.,
            thermal_wrapper_ohms: 0.,
        };
        p.validate_core()?;
        Ok(p)
    }
}
