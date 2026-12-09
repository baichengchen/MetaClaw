//! Opt-in sparse spectral observations shared by CPU/device scene preparation.
use super::{Result, ScenePlan};
use crate::{
    physical::{Material, MetricSampler, PhysicalObserver, Solid},
    scene_exports::{ExportRequest, PreparedExports},
    scene_radiation::{PreparedRadiation, RadiationRequest},
};
use serde_json::Value;
use std::{ops::Range, sync::Arc};

pub struct Request {
    pub radiation: Option<RadiationRequest>,
    pub exports: Option<ExportRequest>,
}

impl Request {
    pub fn parse(settings: &Value, frequencies: &[f64]) -> Result<Option<Self>> {
        let radiation = settings
            .get("radiation")
            .map(|v| RadiationRequest::parse(v, frequencies))
            .transpose()?;
        let exports = crate::scene_exports::parse_requests(settings, frequencies)?;
        Ok((radiation.is_some() || exports.is_some()).then_some(Self { radiation, exports }))
    }
}

pub struct Support {
    pub observer: Arc<PhysicalObserver>,
    pub legacy_scalars: usize,
    pub radiation: Option<(Range<usize>, PreparedRadiation)>,
    pub exports: Option<(Range<usize>, PreparedExports)>,
    pub accumulator_bytes: usize,
    pub incremental_device_bytes: usize,
    pub incremental_host_bytes: usize,
}

impl ScenePlan {
    pub fn spectral_request(&self) -> Option<&Request> {
        self.spectral.as_ref()
    }
    pub fn spectral_support(&self) -> Option<&Support> {
        self.spectral_support.get()
    }

    /// Immutable geometry/mass supports are prepared once and reused for every
    /// conductivity forward; dynamic accumulators are reset by the executor.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attach_spectral_observer(
        &self,
        sampler: &MetricSampler<'_>,
        materials: &[Material],
        port_indices: &[usize],
        profiles: &[f64],
        legacy: Option<Arc<PhysicalObserver>>,
        frequencies: &[f64],
    ) -> Result<Option<Arc<PhysicalObserver>>> {
        let Some(request) = &self.spectral else {
            return Ok(legacy);
        };
        if self.spectral_support.get().is_none() {
            let selected = self.candidate["conductor_ids"]
                .as_array()
                .ok_or("candidate conductor roster")?;
            let conductors: Vec<Solid> = self
                .metals
                .iter()
                .filter(|m| m.fixed || selected.iter().any(|v| v.as_str() == Some(m.id.as_str())))
                .map(|m| Solid {
                    id: m.id.clone(),
                    material: 0,
                    bounds: m.bounds,
                })
                .chain(self.finite.iter().cloned())
                .collect();
            let mut bounds = crate::near_to_far::SceneBounds::from_scene(&self.scene)
                .map_err(|e| e.to_string())?;
            bounds.geometry = conductors
                .iter()
                .chain(&self.dielectrics)
                .map(|s| s.bounds)
                .collect();
            let radiation = request
                .radiation
                .as_ref()
                .map(|r| {
                    crate::scene_radiation::prepare_sampled(
                        sampler,
                        &bounds,
                        r,
                        materials,
                        &self.dielectrics,
                        &conductors,
                        &[self.geometry.aperture],
                        port_indices,
                        self.layers,
                        profiles,
                        self.resource().get("exterior_padding"),
                    )
                })
                .transpose()?;
            let exports = request
                .exports
                .as_ref()
                .map(|r| {
                    crate::scene_exports::prepare_export(
                        r,
                        sampler,
                        materials,
                        &self.dielectrics,
                        &conductors,
                        &[self.geometry.aperture],
                        port_indices,
                        self.layers,
                        profiles,
                    )
                })
                .transpose()?;
            let empty = crate::scene_exports::empty_observer();
            // Include legacy rows even on forwards outside their requested
            // subset so row addresses never shift across material forwards.
            let legacy = self.field_support.get().map(Arc::as_ref).unwrap_or(&empty);
            let rad_observer = radiation.as_ref().map(PreparedRadiation::observer);
            let rad_ref = rad_observer.as_ref().unwrap_or(&empty);
            let export_ref = exports.as_ref().map(|e| &e.observer).unwrap_or(&empty);
            let layout = sampler.layout();
            let cap = self.settings["device_memory_bytes"]
                .as_u64()
                .unwrap_or(16 << 30) as usize;
            let rows = rad_ref
                .magnetic
                .len()
                .checked_add(export_ref.magnetic.len())
                .ok_or("spectral row count overflow")?;
            let terms = rad_ref
                .indices
                .len()
                .checked_add(export_ref.indices.len())
                .ok_or("spectral support size overflow")?;
            let device_extra = rows
                .checked_mul(16 * frequencies.len() + 24)
                .and_then(|n| terms.checked_mul(16).and_then(|m| n.checked_add(m)))
                .ok_or("spectral device size overflow")?;
            let host_extra = rows
                .checked_mul(16 * self.frequencies.len() + 96)
                .and_then(|n| terms.checked_mul(64).and_then(|m| n.checked_add(m)))
                .ok_or("spectral host size overflow")?;
            let output_extra = request
                .radiation
                .as_ref()
                .map_or(0, |r| {
                    let nt = (180. / r.step_degrees).round() as usize + 1;
                    let np = (360. / r.step_degrees).round() as usize;
                    (nt * np * 112 + 65536) * r.frequencies.len()
                })
                .checked_add(exports.as_ref().map_or(0, |e| e.estimated_output_bytes))
                .ok_or("spectral output size overflow")?;
            for (key, extra) in [
                ("device", device_extra),
                ("host", host_extra),
                ("storage", output_extra),
            ] {
                let base = self.resource[format!("estimated_{key}_bytes")]
                    .as_u64()
                    .unwrap_or(0);
                let limit = self.settings[format!("{key}_memory_bytes")]
                    .as_u64()
                    .or_else(|| {
                        (key == "storage")
                            .then(|| self.settings["storage_bytes"].as_u64())
                            .flatten()
                    })
                    .unwrap_or(match key {
                        "storage" => 64 << 30,
                        "host" => 32 << 30,
                        _ => 16 << 30,
                    });
                if base.checked_add(extra as u64).is_none_or(|n| n > limit) {
                    return Err(format!(
                        "Spectral observations exceed the requested {key} byte budget."
                    ));
                }
            }
            let joined = crate::scene_observations::join_observers(
                &[legacy, rad_ref, export_ref],
                layout.count(true),
                layout.count(false),
                frequencies.len(),
                cap,
            )?;
            if let (Some(r), Some(_)) = (&request.radiation, &radiation) {
                let bytes = rad_ref
                    .magnetic
                    .len()
                    .checked_mul(frequencies.len())
                    .and_then(|v| v.checked_mul(16))
                    .and_then(|v| v.checked_add(rad_ref.magnetic.len() * 8))
                    .ok_or("radiation accumulator overflow")?;
                if bytes as u64 > r.max_accumulator_bytes {
                    return Err("Radiation accumulators exceed max_accumulator_bytes at the forward frequency roster.".into());
                }
            }
            let support = Support {
                observer: Arc::new(joined.observer),
                legacy_scalars: legacy.magnetic.len(),
                radiation: radiation.map(|r| (joined.ranges[1].clone(), r)),
                exports: exports.map(|e| (joined.ranges[2].clone(), e)),
                accumulator_bytes: joined.accumulator_bytes,
                incremental_device_bytes: device_extra,
                incremental_host_bytes: host_extra,
            };
            let _ = self.spectral_support.set(support);
        }
        Ok(Some(Arc::clone(
            &self
                .spectral_support
                .get()
                .ok_or("spectral support missing")?
                .observer,
        )))
    }
}
