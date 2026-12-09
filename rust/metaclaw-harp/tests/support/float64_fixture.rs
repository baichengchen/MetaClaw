use metaclaw_harp::{
    Layout,
    direct::Observer,
    float64::{Coefficients, executor::Config},
};
use serde_json::Value;
pub fn values(v: &Value) -> Vec<f64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_f64().unwrap())
        .collect()
}
pub fn ids(v: &Value) -> Vec<usize> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| x.as_u64().unwrap() as usize)
        .collect()
}
pub struct Fixture {
    pub raw: Value,
    pub layout: Layout,
    pub widths: Vec<f64>,
    pub sh: Vec<f64>,
    pub ie: Vec<f64>,
    pub loss: Vec<f64>,
    pub ca: Vec<f64>,
    pub cb: Vec<f64>,
    pub profiles: Vec<f64>,
    pub pec: Vec<u8>,
    pub indices: Vec<usize>,
    pub g: Vec<f64>,
    pub pulse: Vec<f64>,
    pub direct_pulse: Vec<f64>,
    pub frequencies: Vec<f64>,
    pub offsets: Vec<usize>,
    pub obs: Vec<usize>,
    pub coefficients: Vec<f64>,
    pub magnetic: Vec<bool>,
    pub obs_frequencies: Vec<f64>,
    pub local: Vec<usize>,
    pub basis: Vec<f64>,
}
impl Fixture {
    pub fn parse(text: &str) -> Self {
        let v: Value = serde_json::from_str(text).unwrap();
        let a = &v["arrays"];
        let m = &v["metrics"];
        let n = ids(&v["cells"]);
        let dt = v["dt"].as_f64().unwrap();
        let loss = values(&m["loss"]);
        let ca = loss
            .iter()
            .map(|x| (1. - dt * x / 2.) / (1. + dt * x / 2.))
            .collect();
        let cb = loss.iter().map(|x| dt / (1. + dt * x / 2.)).collect();
        let mut out = Self {
            layout: Layout::new([n[0], n[1], n[2]]).unwrap(),
            widths: values(&m["widths"]),
            sh: values(&m["sh"]),
            ie: values(&m["ie"]),
            loss,
            ca,
            cb,
            profiles: values(&a["profiles"]),
            pec: ids(&a["pec"]).iter().map(|x| *x as u8).collect(),
            indices: ids(&a["indices"]),
            g: values(&a["g"]),
            pulse: values(&a["pulse"]),
            direct_pulse: values(a.get("pulse_direct").unwrap_or(&a["pulse"])),
            frequencies: values(&a["frequencies"]),
            offsets: ids(&a["obs_offsets"]),
            obs: ids(&a["obs_indices"]),
            coefficients: values(&a["obs_coefficients"]),
            magnetic: ids(&a["obs_magnetic"]).iter().map(|x| *x != 0).collect(),
            obs_frequencies: values(&a["obs_frequencies"]),
            local: ids(&v["local"]["local_indices"]),
            basis: values(&v["basis"]),
            raw: v,
        };
        // The pre-existing FP32 fixture supplies exact geometry separately.
        // New native FP64 fixtures already carry these values verbatim.
        let local_source = values(&out.raw["metrics"]["source"]);
        for (j, &i) in out.indices.iter().enumerate() {
            out.g[j] = local_source[out.local.iter().position(|&x| x == i).unwrap()];
        }
        out
    }
    pub fn config(&self, local: bool) -> Config<'_> {
        Config {
            layout: self.layout,
            coefficients: Coefficients {
                widths: &self.widths,
                sh: &self.sh,
                ie: &self.ie,
                ca: &self.ca,
                cb: &self.cb,
                profiles: &self.profiles,
                pec: &self.pec,
            },
            dt: self.raw["dt"].as_f64().unwrap(),
            pulse: if local {
                &self.pulse
            } else {
                &self.direct_pulse
            },
            frequencies: &self.frequencies,
            resistance: 50.,
            indices: &self.indices,
            g: &self.g,
            observer: Some(Observer {
                offsets: &self.offsets,
                indices: &self.obs,
                coefficients: &self.coefficients,
                magnetic: &self.magnetic,
                frequencies: &self.obs_frequencies,
            }),
        }
    }
}
