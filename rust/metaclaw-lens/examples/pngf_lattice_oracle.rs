//! Bounded original-lattice differential; no propagation or runtime service.
use metaclaw_lens::pngf_lattice::{uniform_voxelize_candidate, scene_max_voxels};
use serde_json::{Value,json};
use std::io::{self,BufRead,Read,Write};
fn run(input:&Value)->Result<Value,metaclaw_contracts::ApiError> {
    let mut check=|| Ok(());
    let representation=uniform_voxelize_candidate(&input["scene"],&input["candidate"],&mut check)?;
    let lattice=representation.materialize("original-differential",scene_max_voxels(&input["scene"])? ,&mut check)?;
    Ok(json!({"geometry":representation.geometry,"positions":lattice.positions_m(),"indices":lattice.indices(),"padded_flat":lattice.padded_flat(),
      "eps":lattice.permittivity().iter().map(|v|[v.re,v.im]).collect::<Vec<_>>() }))
}
fn main(){
    let mut input=io::stdin().lock();let mut output=io::stdout().lock();
    loop {let mut bytes=Vec::new();let read=(&mut input).take(4*1024*1024+1).read_until(b'\n',&mut bytes).expect("read");if read==0 {break;}
      if bytes.len()>4*1024*1024 {std::process::exit(2);}
      let v:Value=serde_json::from_slice(&bytes).expect("input JSON");
      let row=match run(&v) {Ok(value)=>json!({"ok":true,"id":v["id"],"value":value}),Err(e)=>json!({"ok":false,"id":v["id"],"error":e.to_string()})};
      serde_json::to_writer(&mut output,&row).expect("output JSON");writeln!(output).expect("newline");
    }
}
