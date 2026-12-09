//! NumPy compatibility diagnostic. No lens or native solver is invoked.
use std::io::{self,BufRead};
use metaclaw_lens::numpy_rng::NumpyRng;
use serde_json::{Value,json};
fn main()->Result<(),Box<dyn std::error::Error>>{
    for line in io::stdin().lock().lines(){let line=line?;if line.len()>1024{return Err("Request too large".into());}
        let v:Value=serde_json::from_str(&line)?;let seed=v["seed"].as_u64().ok_or("seed")?;let n=v["count"].as_u64().filter(|n|*n<=1_000_000).ok_or("count")?;
        let mut rng=NumpyRng::new(seed);let initial=rng.pcg_state();let raw:Vec<_>=(0..n).map(|_|rng.next_u64()).collect();let raw_state=rng.pcg_state();
        let mut rng=NumpyRng::new(seed);let normal:Vec<_>=(0..n).map(|_|rng.standard_normal()).collect();let normal_state=rng.pcg_state();
        println!("{}",json!({"raw":raw,"normal":normal,"initial_state":[initial.0.to_string(),initial.1.to_string()],"raw_state":[raw_state.0.to_string(),raw_state.1.to_string()],"normal_state":[normal_state.0.to_string(),normal_state.1.to_string()]}));
    }Ok(())
}
