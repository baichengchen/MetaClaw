//! The browser module (feature `wasm`, route B of DESIGN.md 8): `Parts3dModule` keeps a scene between
//! calls; inputs arrive as the arrays of INTERFACE.md 2.3, outputs leave in a carrier like the main module's
//! `KicadArrays` (JSON meta with array markers, each array moved out once).

use serde_json::{Value, json};
use wasm_bindgen::prelude::*;

use crate::PARTS3D_VERSION;
use crate::input::{InputArrays, PartsInput};
use crate::scene::{ArrayRef, BuildOptions, PartsScene};

/// The input arrays of one call.
#[wasm_bindgen]
pub struct Parts3dIn {
    a: InputArrays,
}

#[wasm_bindgen]
impl Parts3dIn {
    /// From the input meta JSON (`{ "version": 1, "strings": [...] }`).
    #[wasm_bindgen(constructor)]
    pub fn new(meta: &str) -> Result<Parts3dIn, String> {
        Ok(Parts3dIn {
            a: InputArrays::with_meta(meta)?,
        })
    }
    pub fn set_f32(&mut self, name: &str, v: Vec<f32>) -> Result<(), String> {
        match name {
            "inParts" => self.a.in_parts = v,
            "inPads" => self.a.in_pads = v,
            _ => return Err(format!("no f32 input array {name}")),
        }
        Ok(())
    }
    pub fn set_u32(&mut self, name: &str, v: Vec<u32>) -> Result<(), String> {
        match name {
            "inPartU" => self.a.in_part_u = v,
            _ => return Err(format!("no u32 input array {name}")),
        }
        Ok(())
    }
    pub fn set_u8(&mut self, name: &str, v: Vec<u8>) -> Result<(), String> {
        match name {
            "inPadU8" => self.a.in_pad_u8 = v,
            _ => return Err(format!("no u8 input array {name}")),
        }
        Ok(())
    }
}

/// The output carrier: `meta()` is JSON whose arrays are markers `{ "$a": "f32" | "u32" | "u8", "k": n }`.
#[wasm_bindgen]
#[derive(Default)]
pub struct Parts3dArrays {
    meta: String,
    f32s: Vec<Vec<f32>>,
    u32s: Vec<Vec<u32>>,
    u8s: Vec<Vec<u8>>,
}

impl Parts3dArrays {
    fn put(&mut self, a: ArrayRef<'_>) -> Value {
        match a {
            ArrayRef::F32(v) => {
                self.f32s.push(v.to_vec());
                json!({ "$a": "f32", "k": self.f32s.len() - 1 })
            }
            ArrayRef::U32(v) => {
                self.u32s.push(v.to_vec());
                json!({ "$a": "u32", "k": self.u32s.len() - 1 })
            }
            ArrayRef::U8(v) => {
                self.u8s.push(v.to_vec());
                json!({ "$a": "u8", "k": self.u8s.len() - 1 })
            }
        }
    }
}

#[wasm_bindgen]
impl Parts3dArrays {
    pub fn meta(&self) -> String {
        self.meta.clone()
    }
    pub fn take_f32(&mut self, k: u32) -> Vec<f32> {
        self.f32s
            .get_mut(k as usize)
            .map(std::mem::take)
            .unwrap_or_default()
    }
    pub fn take_u32(&mut self, k: u32) -> Vec<u32> {
        self.u32s
            .get_mut(k as usize)
            .map(std::mem::take)
            .unwrap_or_default()
    }
    pub fn take_u8(&mut self, k: u32) -> Vec<u8> {
        self.u8s
            .get_mut(k as usize)
            .map(std::mem::take)
            .unwrap_or_default()
    }
}

/// The parts module: one scene, built and updated from input arrays.
#[wasm_bindgen]
#[derive(Default)]
pub struct Parts3dModule {
    scene: Option<PartsScene>,
}

#[wasm_bindgen]
impl Parts3dModule {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Parts3dModule {
        Parts3dModule::default()
    }
    pub fn version(&self) -> u32 {
        PARTS3D_VERSION
    }
    /// A fresh scene (`parts3d()`): `Parts3dBuffers` with array markers.
    pub fn build(&mut self, input: Parts3dIn) -> Result<Parts3dArrays, String> {
        let pi = PartsInput::from_arrays(&input.a)?;
        let scene = PartsScene::build(&pi, &BuildOptions::default());
        let a = scene.arrays();
        let mut out = Parts3dArrays::default();
        let mut o = serde_json::Map::new();
        o.insert(
            "meta".into(),
            serde_json::to_value(&a.meta).map_err(|e| e.to_string())?,
        );
        for (name, arr, _) in a.named() {
            let m = out.put(arr);
            o.insert(name.into(), m);
        }
        out.meta = Value::Object(o).to_string();
        self.scene = Some(scene);
        Ok(out)
    }
    /// The step path (`parts3dUpdate()`): `Parts3dDelta` with array markers. Input arrays that do not read
    /// leave the scene untouched (Err). Without a scene, the same as `build` would be refused.
    pub fn update(&mut self, input: Parts3dIn) -> Result<Parts3dArrays, String> {
        let pi = PartsInput::from_arrays(&input.a)?;
        let scene = self.scene.as_mut().ok_or("parts3d: update before build")?;
        let d = scene.update(&pi);
        let mut out = Parts3dArrays::default();
        let mut o = serde_json::Map::new();
        o.insert(
            "meta".into(),
            serde_json::to_value(&d.meta).map_err(|e| e.to_string())?,
        );
        for (name, arr, _) in d.named() {
            let m = out.put(arr);
            o.insert(name.into(), m);
        }
        out.meta = Value::Object(o).to_string();
        Ok(out)
    }
}
