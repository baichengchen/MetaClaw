//! GPU short-dipole transmit/receive reciprocity on one discretization.
//! Usage: plane_wave_reciprocity PTX OUT tx|rx0|rx1|rx2, or compare TX RX0 RX1 RX2 OUT_JSON.
use metaclaw_cuda::{plane_wave::CudaPlane, plane_wave_scene};
use metaclaw_harp::{
    physical::{EPS0, MU0},
    plane_wave_reference::{
        ReferenceComplex as C, effective_length_from_transmit, open_circuit_voltage,
    },
    scene::ScenePlan,
};
use serde_json::{Value, json};
use std::{
    error::Error,
    fs,
    path::Path,
    sync::atomic::AtomicBool,
    time::{Duration, Instant},
};
type Result<T> = std::result::Result<T, Box<dyn Error>>;
const FREQ: [f64; 3] = [300e6, 500e6, 750e6];
const ANGLES: [[f64; 3]; 3] = [[90., 180., 0.], [60., 200., 0.], [47., 63., 23.]];

fn look_angles() -> Vec<[f64; 2]> {
    ANGLES
        .iter()
        .map(|a| [180. - a[0], (a[1] + 180.) % 360.])
        .collect()
}

fn scene(direction: usize) -> Value {
    let [theta, phi, polarization] = ANGLES[direction];
    let axes = |offset: f64| {
        (0..=222)
            .map(|i| (i as f64 - 111.) * 0.002 - offset)
            .collect::<Vec<_>>()
    };
    // Shift the prescribed x and z coordinates by 1 mm so that the Huygens
    // phase origin is the midpoint of the original 2 mm feed aperture.
    json!({"schema":"metaclaw.antenna-scene/1","id":"plane-dipole","revision":0,
        "name":"PLANE short dipole reciprocity","units":"m","provenance":{"scope":"PLANE gate D"},
        "materials":[],"dielectrics":[],
        "conductors":[
            {"id":"negative","kind":"sheet","role":"fixed","bounds_m":[-0.001,0.001,0.,0.,-0.019,-0.001]},
            {"id":"positive","kind":"sheet","role":"fixed","bounds_m":[-0.001,0.001,0.,0.,0.001,0.019]}],
        "initial_conductor_ids":[],
        "ports":[{"id":"P1","type":"lumped","reference_ohm":50.,
            "positive_conductor_ids":["positive"],"negative_conductor_ids":["negative"],
            "sheet_bounds_m":[-0.001,0.001,0.,0.,-0.001,0.001],
            "integration_line_m":[[0.,0.,0.001],[0.,0.,-0.001]],"deembed_m":0.}],
        "frequencies_hz":FREQ,"targets":[],"mesh":{"axes_m":{"x":axes(0.001),"y":axes(0.),"z":axes(0.001)},"pml_cells":16},
        "boundary":{"type":"open","padding_m":0.032},
        "excitation":{"type":"plane_wave","theta_deg":theta,"phi_deg":phi,
            "polarization":{"type":"linear","angle_deg":polarization},"electric_peak_v_m":1.,
            "pulse":{"center_frequency_hz":525e6,"bandwidth_hz":700e6},
            "bounds_m":[[-0.011,0.011],[-0.010,0.010],[-0.029,0.029]],"phase_origin_m":[0.,0.,0.],
            "scattering":{"huygens_bounds_m":[[-0.017,0.017],[-0.016,0.016],[-0.035,0.035]],
                "directions_deg":look_angles(),"quadrature_order":1}}})
}

fn transmit(plan: &ScenePlan, ptx: &str, cap: usize) -> Result<Value> {
    let begin = Instant::now();
    let (p, monitor) = plan.prepare_plane_wave_with_scattering()?;
    let monitor = monitor.ok_or("Missing transmit Huygens monitor")?;
    let sigma = p.timing.sigma_t_s;
    let omega = std::f64::consts::TAU * p.pulse.spec.pulse.center_frequency_hz;
    let dt = p.dt_s;
    let steps = plan.steps_per_forward();
    let drive = (0..steps)
        .map(|n| {
            let t = (n as f64 + 0.5) * dt - 6. * sigma;
            (-0.5 * (t / sigma).powi(2)).exp() * (omega * t).cos()
        })
        .collect();
    let p = p.transmit_twin(drive)?;
    let mut native = CudaPlane::new(&p, steps, ptx, 0, cap)?;
    let setup = begin.elapsed().as_secs_f64();
    let result = (|| -> Result<Value> {
        native.advance(steps, || false)?;
        let ports = native.received()?;
        let port = ports.first().ok_or("Missing transmit port spectrum")?;
        let dft = native
            .surface_dft()?
            .ok_or("Missing transmit surface spectrum")?;
        let mut fields = Vec::new();
        for i in 0..FREQ.len() {
            let far = monitor.transform(&dft, &FREQ, i)?;
            fields.push(
                far.e_theta()
                    .iter()
                    .zip(far.e_phi())
                    .map(|(t, p)| [[t.re, t.im], [p.re, p.im]])
                    .collect::<Vec<_>>(),
            );
        }
        let (wall, gpu) = native.timings_s();
        Ok(
            json!({"status":"completed","kind":"transmit","cells":[222,222,222],"dx_m":0.002,"steps":steps,"dt_s":dt,
            "frequency_hz":FREQ,"allocated_bytes":native.allocated_bytes(),"setup_s":setup,
            "propagation_wall_s":wall,"propagation_gpu_s":gpu,"voltage_dft":port.voltage_dft,
            "antenna_current_dft":port.current_into_load_dft.iter().map(|v|[-v[0],-v[1]]).collect::<Vec<_>>(),
            "directions_deg":look_angles(),"far_dft":fields}),
        )
    })();
    let closed = native.close();
    match (result, closed) {
        (Ok(mut v), Ok(())) => {
            v["explicit_close_completed"] = json!(true);
            Ok(v)
        }
        (Err(e), Ok(())) => Err(e),
        (Ok(_), Err(e)) => Err(e.into()),
        (Err(e), Err(c)) => Err(format!("{e}; cleanup: {c}").into()),
    }
}

fn complex(v: &Value) -> Result<C> {
    let c = C::new(
        v[0].as_f64().ok_or("Missing real part")?,
        v[1].as_f64().ok_or("Missing imaginary part")?,
    );
    if !c.re.is_finite() || !c.im.is_finite() {
        return Err("Nonfinite complex output".into());
    }
    Ok(c)
}

fn compare(tx: &Value, rx: &[Value]) -> Result<Value> {
    if tx["status"] != "completed" || rx.iter().any(|v| v["status"] != "completed") {
        return Err("A dipole run did not complete".into());
    }
    let mut rows = Vec::new();
    let mut maximum = 0f64;
    for (d, received) in rx.iter().enumerate() {
        let [theta, phi] = look_angles()[d].map(f64::to_radians);
        let basis = [
            [
                theta.cos() * phi.cos(),
                theta.cos() * phi.sin(),
                -theta.sin(),
            ],
            [-phi.sin(), phi.cos(), 0.],
        ];
        for (i, &frequency) in FREQ.iter().enumerate() {
            let vt = complex(&tx["voltage_dft"][i])?;
            let it = complex(&tx["antenna_current_dft"][i])?;
            let h = effective_length_from_transmit(
                [
                    complex(&tx["far_dft"][i][d][0])?,
                    complex(&tx["far_dft"][i][d][1])?,
                ],
                frequency,
                it,
            )?;
            let incident = (0..3)
                .map(|a| complex(&received["incident_electric_dft_v_s_per_m"][i][a]))
                .collect::<Result<Vec<_>>>()?;
            let e = basis.map(|q| (0..3).map(|a| incident[a] * q[a]).sum::<C>());
            let prediction = open_circuit_voltage(h, e)?;
            let load = &received["received"][0];
            let vr = complex(&load["voltage_dft_v_s"][i])?;
            let ir = complex(&load["current_into_load_dft_a_s"][i])?;
            let observed = vr + vt / it * ir;
            let error = (observed / prediction - C::new(1., 0.)).norm();
            if !error.is_finite() {
                return Err("Nonfinite reciprocity error".into());
            }
            maximum = maximum.max(error);
            let pair = |x: C| [x.re, x.im];
            rows.push(json!({"incidence_deg":ANGLES[d],"frequency_hz":frequency,
                "antenna_impedance_ohm":pair(vt/it),"voc_observed_dft_v_s":pair(observed),"voc_predicted_dft_v_s":pair(prediction),
                "relative_complex_error":error,"pass":error<=0.03}));
        }
    }
    Ok(
        json!({"schema":"metaclaw.harp-plane-dipole-reciprocity/1","threshold":0.03,
        "max_relative_complex_error":maximum,"pass":maximum<=0.03,"samples":rows,
        "vacuum_impedance_ohm":(MU0/EPS0).sqrt()}),
    )
}

fn main() -> Result<()> {
    let args = std::env::args().collect::<Vec<_>>();
    if args.get(1).is_some_and(|x| x == "compare") && args.len() == 7 {
        let read = |p: &str| -> Result<Value> { Ok(serde_json::from_slice(&fs::read(p)?)?) };
        let tx = read(&args[2])?;
        let rx = [read(&args[3])?, read(&args[4])?, read(&args[5])?];
        let report = compare(&tx, &rx)?;
        fs::write(&args[6], serde_json::to_vec_pretty(&report)?)?;
        return Ok(());
    }
    if args.len() != 4 {
        return Err("Usage: plane_wave_reciprocity PTX OUT tx|rx0|rx1|rx2".into());
    }
    let direction = match args[3].as_str() {
        "tx" | "rx0" => 0,
        "rx1" => 1,
        "rx2" => 2,
        _ => return Err("Unknown dipole mode".into()),
    };
    let ptx = fs::read_to_string(&args[1])?;
    let out = Path::new(&args[2]);
    fs::create_dir(out)?;
    let input = scene(direction);
    let settings = json!({"duration_ns":40.,"precision":"float64",
        "pml_profile":{"grading_order":3.,"kappa_max":1.,"alpha_max":0.,"reflection":1e-12}});
    fs::write(out.join("scene.json"), serde_json::to_vec_pretty(&input)?)?;
    let begin = Instant::now();
    let outcome = (|| -> Result<Value> {
        let plan = ScenePlan::from_request(&input, None, &settings)?;
        let cap = 16 * 1024 * 1024 * 1024;
        if args[3] == "tx" {
            transmit(&plan, &ptx, cap)
        } else {
            let mut result = plane_wave_scene::run(
                &plan,
                &ptx,
                0,
                cap,
                &AtomicBool::new(false),
                begin + Duration::from_secs(2250),
            )?;
            result["mesh_cells"] = json!([222, 222, 222]);
            result["cell_width_m"] = json!(0.002);
            Ok(result)
        }
    })();
    let report = match &outcome {
        Ok(v) => v.clone(),
        Err(e) => json!({"status":"failed","error":e.to_string()}),
    };
    fs::write(out.join("result.json"), serde_json::to_vec_pretty(&report)?)?;
    outcome.map(|_| ())
}
