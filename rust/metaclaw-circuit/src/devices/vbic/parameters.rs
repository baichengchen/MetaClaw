//! Frozen IHP parameter data: Copyright 2023/2024 IHP PDK Authors, Apache-2.0.
//! See PROVENANCE.md for the original notice, source identity and model scope.
use crate::{Error, Result};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum IhpCorner {
    Typical,
    Fast,
    Slow,
}
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ReferenceProfile {
    #[default]
    OriginalCard,
    ExplicitThermalDiagnostic,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct IhpRecipe {
    pub nx: usize,
    pub corner: IhpCorner,
    pub ambient_temperature_k: f64,
    pub temperature_offset_k: f64,
    pub self_heating: bool,
    #[serde(default)]
    pub reference_profile: ReferenceProfile,
}
impl Default for IhpRecipe {
    fn default() -> Self {
        Self {
            nx: 4,
            corner: IhpCorner::Typical,
            ambient_temperature_k: 300.15,
            temperature_offset_k: 0.,
            self_heating: true,
            reference_profile: ReferenceProfile::OriginalCard,
        }
    }
}

/// The complete set of nonzero mechanisms consumed by the frozen IHP npn13G2
/// card, plus standard VBIC knobs that change those mechanisms. No unused
/// newer model extension is silently accepted by this strict recipe.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VbicParameters {
    pub identity: String,
    pub nx: usize,
    pub polarity: f64,
    pub tnom_k: f64,
    pub temperature_offset_k: f64,
    pub self_heating: bool,
    pub rcx: f64,
    pub rci: f64,
    pub rbx: f64,
    pub rbi: f64,
    pub re: f64,
    pub rs: f64,
    pub rbp: f64,
    pub vo: f64,
    pub gamm: f64,
    pub hrcf: f64,
    pub is: f64,
    pub isrr: f64,
    pub nf: f64,
    pub nr: f64,
    pub qbm: bool,
    pub nkf: f64,
    pub isp: f64,
    pub wsp: f64,
    pub nfp: f64,
    pub fc: f64,
    pub cbeo: f64,
    pub cje: f64,
    pub pe: f64,
    pub me: f64,
    pub aje: f64,
    pub cbco: f64,
    pub cjc: f64,
    pub pc: f64,
    pub mc: f64,
    pub ajc: f64,
    pub vrt: f64,
    pub art: f64,
    pub qco: f64,
    pub cjep: f64,
    pub cjcp: f64,
    pub ps: f64,
    pub ms: f64,
    pub ajs: f64,
    pub ccso: f64,
    pub ibei: f64,
    pub wbe: f64,
    pub nei: f64,
    pub iben: f64,
    pub nen: f64,
    pub ibci: f64,
    pub nci: f64,
    pub ibcn: f64,
    pub ncn: f64,
    pub ibeip: f64,
    pub ibenp: f64,
    pub ibcip: f64,
    pub ncip: f64,
    pub ibcnp: f64,
    pub ncnp: f64,
    pub vef: f64,
    pub ver: f64,
    pub ikf: f64,
    pub ikr: f64,
    pub ikp: f64,
    pub tf: f64,
    pub qtf: f64,
    pub xtf: f64,
    pub vtf: f64,
    pub itf: f64,
    pub tr: f64,
    pub td: f64,
    pub avc1: f64,
    pub avc2: f64,
    pub rth: f64,
    pub cth: f64,
    pub ea: f64,
    pub eaie: f64,
    pub eaic: f64,
    pub eais: f64,
    pub eane: f64,
    pub eanc: f64,
    pub eans: f64,
    pub eap: f64,
    pub xre: f64,
    pub xrci: f64,
    pub xrcx: f64,
    pub xrbi: f64,
    pub xrbx: f64,
    pub xrbp: f64,
    pub xrs: f64,
    pub xvo: f64,
    pub xis: f64,
    pub xii: f64,
    pub xin: f64,
    pub xikf: f64,
    pub xisr: f64,
    pub dear: f64,
    pub tnf: f64,
    pub tavc: f64,
    pub kfn: f64,
    pub afn: f64,
    pub bfn: f64,
    pub gmin: f64,
    pub substrate_wrapper_ohms: f64,
    pub substrate_wrapper_farads: f64,
    pub thermal_wrapper_ohms: f64,
}
impl IhpRecipe {
    /// Resolve the fixed 2026-09-21 local PDK snapshot. The original card's XRB
    /// inherits to both RBI/RBX and XRC to RCI/RCX/RBP unless individually
    /// overridden. A separately named diagnostic reference may spell out the
    /// same exponents; distinct source identities are never conflated.
    pub fn resolve(&self) -> Result<VbicParameters> {
        if !(1..=10).contains(&self.nx)
            || !self.ambient_temperature_k.is_finite()
            || self.ambient_temperature_k < 233.15 - 4. * f64::EPSILON * 398.15
            || self.ambient_temperature_k > 398.15 + 4. * f64::EPSILON * 398.15
            || !self.temperature_offset_k.is_finite()
            || self.temperature_offset_k.abs() > 50.
        {
            return Err(Error::InvalidInput("IHP geometry/ambient recipe".into()));
        }
        let n = self.nx as f64;
        let a = n / 4.;
        let [cje, cjc, cjcp, is, ibei, re, rcx, rbx, tf] = match self.corner {
            IhpCorner::Typical => [1.; 9],
            IhpCorner::Fast => [0.83, 0.87, 0.89, 1.26, 0.67, 0.73, 0.79, 0.88, 0.89],
            IhpCorner::Slow => [1.17, 1.13, 1.11, 0.74, 1.33, 1.27, 1.21, 1.12, 1.11],
        };
        let p = VbicParameters {
            identity: format!(
                "ihp-20260921/npn13G2/vbic13-4t/{:?}-v1/{:?}/nx{}",
                self.reference_profile, self.corner, self.nx
            ),
            nx: self.nx,
            polarity: 1.,
            tnom_k: 300.15,
            temperature_offset_k: self.temperature_offset_k,
            self_heating: self.self_heating,
            rcx: 13. / a * rcx,
            rci: 12.9 / a,
            rbx: 6.93 * a.powf(-0.95) * rbx,
            rbi: 22. * a.powf(-0.95) * rbx,
            re: 7.13 / a * re,
            rs: 1.,
            rbp: 5.5 / a,
            vo: 0.8,
            gamm: 2.25e-14,
            hrcf: 1000.,
            is: 4.81e-17 * a * is,
            isrr: 1.,
            nf: 1.018,
            nr: 1.01,
            qbm: false,
            nkf: 0.5,
            isp: 4e-20 * a,
            wsp: 1.,
            nfp: 1.04,
            fc: 0.8,
            cbeo: 8e-16 * a.powf(0.975),
            cje: 8.418e-15 * a.powf(0.975) * cje,
            pe: 0.92,
            me: 0.12,
            aje: -0.5,
            cbco: 2.36e-15 * a,
            cjc: 1.53e-15 * a * cjc,
            pc: 0.558,
            mc: 0.12,
            ajc: -0.5,
            vrt: 0.,
            art: 0.1,
            qco: 1e-18,
            cjep: 3.56e-15 * a * cjc,
            cjcp: 4.56e-15 * a.powf(0.8) * cjcp,
            ps: 0.46,
            ms: 0.23,
            ajs: -0.5,
            ccso: 0.,
            ibei: 1.9e-19 * a * ibei,
            wbe: 1.,
            nei: 1.066,
            iben: 4e-16 * a,
            nen: 2.,
            ibci: 1.5e-20 * a,
            nci: 1.103,
            ibcn: 1e-15 * a,
            ncn: 1.96,
            ibeip: 4e-19 * a,
            ibenp: 2e-14 * a,
            ibcip: 2e-15 * a.powf(0.7),
            ncip: 1.,
            ibcnp: 5e-15 * a,
            ncnp: 1.5,
            vef: 189.,
            ver: 5.3,
            ikf: 0.009 * a,
            ikr: 0.01 * a,
            ikp: 0.,
            tf: 2.08e-13 * tf * ((self.ambient_temperature_k - 0.15) / 300.).powf(0.7),
            qtf: 1e-18,
            xtf: 10.,
            vtf: 20.,
            itf: 0.585 * a,
            tr: 3.5e-13,
            td: 2.8e-13,
            avc1: 2.4,
            avc2: 10.81,
            rth: 3260. * a.powf(-0.9),
            cth: 1.6e-12 * a.powf(0.95),
            ea: 1.056,
            eaie: 1.056,
            eaic: 1.12,
            eais: 1.12,
            eane: 1.12,
            eanc: 1.12,
            eans: 1.12,
            eap: 1.12,
            xre: -0.42,
            xrci: 0.245,
            xrcx: 0.245,
            xrbi: 0.9,
            xrbx: 0.9,
            xrbp: 0.245,
            xrs: 1.5,
            xvo: 1.5,
            xis: 2.3,
            xii: 3.3,
            xin: 3.3,
            xikf: 0.,
            xisr: 0.,
            dear: 0.,
            tnf: 0.00015,
            tavc: -0.00188,
            kfn: 6e-9 / a,
            afn: 1.8,
            bfn: 1.,
            gmin: 1e-12,
            substrate_wrapper_ohms: 300. + 100. * n,
            substrate_wrapper_farads: 2.3e-14 - 1.5e-15 * n,
            thermal_wrapper_ohms: 1e9,
        };
        p.validate()?;
        Ok(p)
    }
}
impl VbicParameters {
    pub fn validate(&self) -> Result<()> {
        self.validate_profile(true)
    }
    pub(super) fn validate_core(&self) -> Result<()> {
        self.validate_profile(false)
    }
    fn validate_profile(&self, ihp_wrapper: bool) -> Result<()> {
        if self.identity.trim().is_empty()
            || self.identity.len() > 4096
            || !(1..=10).contains(&self.nx)
            || ![-1., 1.].contains(&self.polarity)
        {
            return Err(Error::InvalidInput(
                "VBIC model identity/polarity/geometry".into(),
            ));
        }
        for value in [
            self.temperature_offset_k,
            self.aje,
            self.ajc,
            self.ajs,
            self.ea,
            self.eaie,
            self.eaic,
            self.eais,
            self.eane,
            self.eanc,
            self.eans,
            self.eap,
            self.xre,
            self.xrci,
            self.xrcx,
            self.xrbi,
            self.xrbx,
            self.xrbp,
            self.xrs,
            self.xvo,
            self.xis,
            self.xii,
            self.xin,
            self.xikf,
            self.xisr,
            self.dear,
            self.tnf,
            self.tavc,
        ] {
            if !value.is_finite() {
                return Err(Error::NonFinite);
            }
        }
        for v in [
            self.tnom_k,
            self.rcx,
            self.rci,
            self.rbx,
            self.rbi,
            self.re,
            self.rs,
            self.rbp,
            self.is,
            self.isrr,
            self.nf,
            self.nr,
            self.nfp,
            self.nei,
            self.nen,
            self.nci,
            self.ncn,
            self.ncip,
            self.ncnp,
            self.nkf,
            self.pe,
            self.pc,
            self.ps,
            self.art,
            self.td,
        ] {
            if !v.is_finite() || v <= 0. {
                return Err(Error::InvalidInput("positive VBIC model parameter".into()));
            }
        }
        if (ihp_wrapper
            && [
                self.rth,
                self.substrate_wrapper_ohms,
                self.thermal_wrapper_ohms,
            ]
            .iter()
            .any(|v| !v.is_finite() || *v <= 0.))
            || (!ihp_wrapper
                && (!self.rth.is_finite()
                    || self.rth < 0.
                    || (self.self_heating && self.rth == 0.)))
        {
            return Err(Error::InvalidInput("VBIC thermal/wrapper profile".into()));
        }
        for v in [
            self.vo,
            self.gamm,
            self.hrcf,
            self.isp,
            self.cbeo,
            self.cje,
            self.cbco,
            self.cjc,
            self.qco,
            self.cjep,
            self.cjcp,
            self.ccso,
            self.ibei,
            self.iben,
            self.ibci,
            self.ibcn,
            self.ibeip,
            self.ibenp,
            self.ibcip,
            self.ibcnp,
            self.vef,
            self.ver,
            self.ikf,
            self.ikr,
            self.ikp,
            self.tf,
            self.qtf,
            self.xtf,
            self.vtf,
            self.itf,
            self.tr,
            self.avc1,
            self.avc2,
            self.cth,
            self.kfn,
            self.afn,
            self.bfn,
            self.gmin,
            self.vrt,
            self.substrate_wrapper_farads,
        ] {
            if !v.is_finite() || v < 0. {
                return Err(Error::InvalidInput(
                    "nonnegative VBIC model parameter".into(),
                ));
            }
        }
        for v in [self.me, self.mc, self.ms, self.wbe, self.wsp, self.fc] {
            if !v.is_finite() || !(0. ..1.).contains(&v) && v != 1. {
                return Err(Error::InvalidInput("VBIC fractional parameter".into()));
            }
        }
        if self.fc >= 1. || self.me >= 1. || self.mc >= 1. || self.ms >= 1. {
            return Err(Error::InvalidInput("VBIC depletion exponents".into()));
        }
        Ok(())
    }
}
