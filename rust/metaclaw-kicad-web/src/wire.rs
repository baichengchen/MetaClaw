//! Wire shapes the board (feature `pcb`) and the schematic (feature `sch`) share: the site's `CrossProbe` and
//! `NetRow` of `lib/kicad-doc/types/common.ts` (signed at gate 0), field for field. Compiled with `project`,
//! so either model feature can use them without the other.

use serde::{Deserialize, Serialize};

/// `NetRow`. Board: `code` is the board's net index, `nodes` its pad count. Schematic: `code` is the netlist
/// code, `nodes` its pin count, `net_class` always null (the schematic crate reads no net classes).
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct NetRow {
    pub code: u32,
    pub name: String,
    pub net_class: Option<String>,
    pub nodes: u32,
}

/// `CrossProbe` (tagged by `kind`). `path` is KiCad's footprint `(path ..)` form: the symbol's sheet instance
/// path without the root sheet's uuid, then the symbol's uuid (`/<sheet uuid>/.../<symbol uuid>`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum CrossProbe {
    Component {
        path: String,
        reference: String,
    },
    Pin {
        path: String,
        reference: String,
        pin: String,
    },
    Net {
        name: String,
    },
}
