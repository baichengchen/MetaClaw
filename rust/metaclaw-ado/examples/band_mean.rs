//! Bounded pure JSONL scoring/lattice driver. No file, process, solver or model owner.
use metaclaw_ado::{band_center, lattice_poll, planar_catalogue, planar_comb, planar_longitudinal};
use metaclaw_ado::{
    band_mean::{self, RankedCandidate, Sample},
    lattice::{self, Cache, Dimension, Point, Rank, Space, State},
};
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::{Value, json};
use std::io::{self, BufRead, Write};

const MAX_LINE_BYTES: usize = 4 * 1024 * 1024;

#[derive(Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
enum Request {
    ValidateObjective {
        objective: Value,
    },
    Score {
        objective: Value,
        samples: Vec<Sample>,
    },
    CenterScore {
        objective: band_center::Objective,
        samples: Vec<Sample>,
    },
    SelectBest {
        candidates: Vec<RankedCandidate>,
    },
    PlanarCatalogue {
        request: planar_catalogue::Request,
    },
    PlanarLongitudinalCatalogue {
        request: planar_longitudinal::Request,
    },
    PlanarCombCatalogue {
        request: planar_comb::Request,
    },
    PlanarMenu {
        request: planar_catalogue::Request,
        maximum: usize,
        round_index: u64,
    },
    PlanarValidate {
        request: planar_catalogue::Request,
    },
    Lattice {
        request: Value,
    },
    LatticePoll {
        request: lattice_poll::Request,
    },
}
fn field<T: DeserializeOwned>(value: &Value, key: &str) -> Result<T, String> {
    serde_json::from_value(value[key].clone()).map_err(|error| error.to_string())
}
fn validate_objective(value: &Value) -> Result<Value, String> {
    let mean_objective = match value.get("schema").and_then(Value::as_str) {
        Some(band_mean::SCHEMA) => {
            let objective: band_mean::Objective =
                serde_json::from_value(value.clone()).map_err(|error| error.to_string())?;
            objective.validate()?;
            objective
        }
        Some(band_center::SCHEMA) => {
            let objective: band_center::Objective =
                serde_json::from_value(value.clone()).map_err(|error| error.to_string())?;
            objective.validate()?;
            objective.mean_objective()
        }
        _ => {
            return Err(
                "Supported explicit band-mean or band-center objective schema required".into(),
            );
        }
    };
    let centers = mean_objective
        .bands
        .iter()
        .map(|band| band.start_hz as f64 + (band.stop_hz - band.start_hz) as f64 / 2.0)
        .collect::<Vec<_>>();
    let middle_samples = mean_objective
        .bands
        .iter()
        .map(|band| band.frequencies_hz[band_center::CENTER_INDEX])
        .collect::<Vec<_>>();
    Ok(
        json!({"valid":true,"schema":value["schema"],"centers_hz":centers,
        "center_sample_frequencies_hz":middle_samples,
        "exact_center_samples":centers.iter().zip(&middle_samples).map(|(a,b)|*a == *b as f64).collect::<Vec<_>>()}),
    )
}
fn lattice_request(value: &Value) -> Result<Value, String> {
    if value["operation"] == "improves" {
        return Ok(json!(lattice::improves(
            &field::<Rank>(value, "candidate")?,
            &field::<Rank>(value, "incumbent")?
        )?));
    }
    let space = Space::new(field::<Vec<Dimension>>(value, "dimensions")?)?;
    match value["operation"].as_str().unwrap_or("") {
        "initial" => serde_json::to_value(State::initial(
            &space,
            field(value, "controls")?,
            field(value, "incumbent")?,
            field(value, "rank")?,
            field(value, "step")?,
            field(value, "reference")?,
        )?)
        .map_err(|e| e.to_string()),
        "key" => {
            let point: Point = field(value, "point")?;
            Ok(json!({"key":space.key(&point)?,"units":space.units(&point)?}))
        }
        "indices" => Ok(json!(space.indices_from_units(&field(value, "units")?)?)),
        "next" => Ok(field::<State>(value, "state")?
            .next_action(&space, &field::<Cache>(value, "cache")?)?
            .unwrap_or(Value::Null)),
        "step" => Ok(json!(
            field::<State>(value, "state")?.step(&space, &value["event"])?
        )),
        "advance" => Ok(json!(lattice::advance(
            &space,
            &field(value, "state")?,
            &field(value, "cache")?,
            field(value, "restart_step")?,
            field(value, "restart_used")?,
            field(value, "limit")?
        )?)),
        "replay" => Ok(json!(lattice::replay(
            &space,
            &field::<Vec<Value>>(value, "events")?
        )?)),
        _ => Err("Unsupported lattice operation".into()),
    }
}
fn evaluate(request: Request) -> Result<Value, String> {
    match request {
        Request::ValidateObjective { objective } => validate_objective(&objective),
        Request::Score { objective, samples } => {
            match objective.get("schema").and_then(Value::as_str) {
                Some(band_mean::SCHEMA) => {
                    let objective =
                        serde_json::from_value(objective).map_err(|error| error.to_string())?;
                    let score = band_mean::score(&samples, &objective)?;
                    Ok(json!({"score":score,"lattice_rank":score.lattice_rank()?}))
                }
                Some(band_center::SCHEMA) => {
                    let objective =
                        serde_json::from_value(objective).map_err(|error| error.to_string())?;
                    let score = band_center::score(&samples, &objective)?;
                    Ok(json!({"score":score,"lattice_rank":score.lattice_rank()?}))
                }
                _ => Err(
                    "Supported explicit band-mean or band-center objective schema required".into(),
                ),
            }
        }
        Request::CenterScore { objective, samples } => {
            let score = band_center::score(&samples, &objective)?;
            Ok(json!({"score":score,"lattice_rank":score.lattice_rank()?}))
        }
        Request::Lattice { request } => lattice_request(&request),
        Request::LatticePoll { request } => Ok(json!(lattice_poll::evaluate(&request)?)),
        Request::SelectBest { candidates } => Ok(json!(band_mean::select_best(&candidates)?)),
        Request::PlanarCatalogue { request } => Ok(json!(planar_catalogue::catalogue(&request)?)),
        Request::PlanarLongitudinalCatalogue { request } => {
            Ok(json!(planar_longitudinal::catalogue(&request)?))
        }
        Request::PlanarCombCatalogue { request } => Ok(json!(planar_comb::catalogue(&request)?)),
        Request::PlanarMenu {
            request,
            maximum,
            round_index,
        } => Ok(json!(planar_catalogue::menu(
            &request,
            maximum,
            round_index
        )?)),
        Request::PlanarValidate { request } => {
            Ok(json!({"valid":true,"mask_key":planar_catalogue::mask_key(&request)?}))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;
    #[test]
    fn jsonl_frames_are_independent_and_final_newline_is_optional() {
        let mut reader = Cursor::new(b"{\"a\":1}\n{\"b\":2}".to_vec());
        assert_eq!(read_line(&mut reader).unwrap().unwrap(), b"{\"a\":1}\n");
        assert_eq!(read_line(&mut reader).unwrap().unwrap(), b"{\"b\":2}");
        assert!(read_line(&mut reader).unwrap().is_none());
    }
    #[test]
    fn oversized_jsonl_frame_refuses_before_parsing() {
        assert!(read_line(&mut Cursor::new(vec![b' '; MAX_LINE_BYTES + 1])).is_err());
    }
    #[test]
    fn closed_driver_refuses_unknown_operations_fields_and_lattice_actions() {
        assert!(serde_json::from_str::<Request>("{\"operation\":\"native_solve\"}").is_err());
        assert!(
            serde_json::from_str::<Request>(
                "{\"operation\":\"select_best\",\"candidates\":[],\"run\":true}"
            )
            .is_err()
        );
        assert!(lattice_request(&json!({"operation":"native_solve","dimensions":[]})).is_err());
    }
    #[test]
    fn driver_uses_existing_lattice_rank_comparison() {
        let result = evaluate(Request::Lattice {
            request: json!({"operation":"improves","candidate":[0,4,8,-7],"incumbent":[1,0,0,-20]}),
        })
        .unwrap();
        assert_eq!(result, json!(true));
    }
    fn center_objective() -> Value {
        let bands = [
            ("wifi24", 2_400_000_000_u64, 5_000_000_u64),
            ("wifi5", 5_150_000_000, 35_000_000),
            ("wifi6", 5_925_000_000, 60_000_000),
        ]
        .map(|(id, start, step)| {
            json!({"id":id,"start_hz":start,
            "stop_hz":start+20*step,
            "frequencies_hz":(0..21).map(|index|start+index*step).collect::<Vec<_>>()})
        });
        json!({"schema":band_center::SCHEMA,"bands":bands,"mean_threshold_db":-5,
            "ideal_threshold_db":-10,"passivity_magnitude_tolerance":1e-6,
            "center_target_db":-10,"edge_contrast_db":2,"center_window_samples":1,
            "neighbor_prominence_db":0.01})
    }
    #[test]
    fn objective_preflight_requires_no_samples_and_checks_both_closed_schemas() {
        let center = center_objective();
        let preflight = evaluate(
            serde_json::from_value(json!({"operation":"validate_objective",
            "objective":center}))
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            preflight["centers_hz"],
            json!([2_450_000_000.0, 5_500_000_000.0, 6_525_000_000.0])
        );
        assert_eq!(preflight["exact_center_samples"], json!([true, true, true]));
        let mean = serde_json::to_value(
            serde_json::from_value::<band_center::Objective>(center.clone())
                .unwrap()
                .mean_objective(),
        )
        .unwrap();
        assert_eq!(
            validate_objective(&mean).unwrap()["schema"],
            band_mean::SCHEMA
        );
        let mut irregular_mean = mean.clone();
        irregular_mean["bands"][0]["frequencies_hz"][10] = json!(2_450_000_001_u64);
        assert_eq!(
            validate_objective(&irregular_mean).unwrap()["exact_center_samples"],
            json!([false, true, true])
        );
        for (key, value) in [
            ("schema", json!("unknown/1")),
            ("edge_contrast_db", json!(0)),
            ("center_window_samples", json!(10)),
            ("unexpected", json!(true)),
        ] {
            let mut invalid = center.clone();
            invalid[key] = value;
            assert!(validate_objective(&invalid).is_err());
        }
        let mut invalid_mean = mean;
        invalid_mean["unexpected"] = json!(true);
        assert!(validate_objective(&invalid_mean).is_err());
    }
    #[test]
    fn center_score_alias_matches_schema_dispatch_and_old_score_is_identical() {
        let center = center_objective();
        let objective: band_center::Objective = serde_json::from_value(center.clone()).unwrap();
        let samples = objective
            .bands
            .iter()
            .flat_map(|band| {
                band.frequencies_hz
                    .iter()
                    .enumerate()
                    .map(|(index, &frequency_hz)| {
                        let x = (index as f64 - 10.0) / 10.0;
                        Sample {
                            frequency_hz,
                            s11: [10_f64.powf((-12.0 + 3.0 * x * x) / 20.0), 0.0],
                        }
                    })
            })
            .collect::<Vec<_>>();
        let dispatched = evaluate(Request::Score {
            objective: center,
            samples: samples.clone(),
        })
        .unwrap();
        assert_eq!(
            evaluate(Request::CenterScore {
                objective: objective.clone(),
                samples: samples.clone()
            })
            .unwrap(),
            dispatched
        );
        assert_eq!(dispatched["score"]["full_center_targets_met"], true);
        let old_objective = objective.mean_objective();
        let old = band_mean::score(&samples, &old_objective).unwrap();
        let old_expected = json!({"score":old,"lattice_rank":old.lattice_rank().unwrap()});
        assert_eq!(
            evaluate(Request::Score {
                objective: serde_json::to_value(old_objective).unwrap(),
                samples
            })
            .unwrap(),
            old_expected
        );
        assert!(
            evaluate(Request::Score {
                objective: json!({"schema":"unknown/1"}),
                samples: vec![]
            })
            .is_err()
        );
    }
    #[test]
    fn native_float_and_scientific_frequency_frames_match_integer_frames() {
        let bands = [
            ("wifi24", 2_400_000_000_u64, 5_000_000_u64),
            ("wifi5", 5_150_000_000, 35_000_000),
            ("wifi6", 5_925_000_000, 60_000_000),
        ]
        .map(|(id, start, step)| {
            json!({"id":id,"start_hz":start,"stop_hz":start+20*step,
                "frequencies_hz":(0..21).map(|index|start+index*step).collect::<Vec<_>>()})
        });
        let samples = bands
            .iter()
            .flat_map(|band| {
                band["frequencies_hz"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|hz| json!({"frequency_hz":hz,"s11":[0.3,0.4]}))
            })
            .collect::<Vec<_>>();
        let integer = json!({"operation":"score","objective":{
            "schema":band_mean::SCHEMA,"bands":bands,"mean_threshold_db":-5,
            "ideal_threshold_db":-10,"passivity_magnitude_tolerance":1e-6},"samples":samples});
        let expected = evaluate(serde_json::from_value(integer.clone()).unwrap()).unwrap();
        let mut native = integer;
        for band in native["objective"]["bands"].as_array_mut().unwrap() {
            for key in ["start_hz", "stop_hz"] {
                band[key] = json!(band[key].as_u64().unwrap() as f64);
            }
            for hz in band["frequencies_hz"].as_array_mut().unwrap() {
                *hz = json!(hz.as_u64().unwrap() as f64);
            }
        }
        for sample in native["samples"].as_array_mut().unwrap() {
            sample["frequency_hz"] = json!(sample["frequency_hz"].as_u64().unwrap() as f64);
        }
        let encoded = serde_json::to_string(&native).unwrap();
        let scientific = encoded.replace("2400000000.0", "2.4e9");
        assert_eq!(
            evaluate(serde_json::from_str(&encoded).unwrap()).unwrap(),
            expected
        );
        assert_eq!(
            evaluate(serde_json::from_str(&scientific).unwrap()).unwrap(),
            expected
        );
        native["samples"][0]["frequency_hz"] = json!(2_400_000_001.0);
        assert!(evaluate(serde_json::from_value(native.clone()).unwrap()).is_err());
        native["samples"][0]["frequency_hz"] = json!(2_400_000_000.5);
        assert!(serde_json::from_value::<Request>(native.clone()).is_err());
        native["samples"][0]["frequency_hz"] = json!(1e-320);
        assert!(serde_json::from_value::<Request>(native).is_err());
    }
}
fn read_line(reader: &mut impl BufRead) -> io::Result<Option<Vec<u8>>> {
    let mut line = Vec::new();
    loop {
        let bytes = reader.fill_buf()?;
        if bytes.is_empty() {
            return Ok((!line.is_empty()).then_some(line));
        }
        let count = bytes
            .iter()
            .position(|byte| *byte == b'\n')
            .map_or(bytes.len(), |index| index + 1);
        if line.len() + count > MAX_LINE_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "JSONL request exceeds 4 MiB",
            ));
        }
        let ended = bytes[count - 1] == b'\n';
        line.extend_from_slice(&bytes[..count]);
        reader.consume(count);
        if ended {
            return Ok(Some(line));
        }
    }
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let input = io::stdin();
    let mut reader = input.lock();
    let output = io::stdout();
    let mut writer = output.lock();
    while let Some(line) = read_line(&mut reader)? {
        let response = serde_json::from_slice::<Request>(&line)
            .map_err(|e| e.to_string())
            .and_then(evaluate);
        let response = match response {
            Ok(value) => json!({"ok":true,"value":value}),
            Err(error) => json!({"ok":false,"error":error}),
        };
        serde_json::to_writer(&mut writer, &response)?;
        writer.write_all(b"\n")?;
        writer.flush()?;
    }
    Ok(())
}
