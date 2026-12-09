//! PCB ASCII writer (.PcbDoc, LF line endings, Latin-1). Record forms from FORMAT_NOTES.md section 1.

use crate::common::{Output, Rec, Warning, WriteError, check_value};
use crate::pcb::*;
use crate::units::{Coord, Point, fmt_altium_float, fmt_mil, fmt_raw, norm_deg};
use std::collections::HashMap;

/// Write a board as PCB ASCII. Cross-reference indices (`NET=`, `COMPONENT=`, `POLYGON=`, `INDEXFORSAVE`) are
/// computed here from the order of the model's lists.
pub fn write_pcb_ascii(board: &Board) -> Result<Output, WriteError> {
    let mut w = PcbWriter::new(board)?;
    w.run()?;
    Ok(Output {
        bytes: w.out,
        warnings: w.warnings,
    })
}

struct PcbWriter<'a> {
    board: &'a Board,
    nets: HashMap<&'a str, usize>,
    out: Vec<u8>,
    warnings: Vec<Warning>,
    index: HashMap<&'static str, usize>,
}

fn layer_tok(object: &str, l: Layer) -> Result<String, WriteError> {
    l.token()
        .ok_or_else(|| WriteError::new(object, format!("layer {l:?} is out of Altium's range")))
}

fn angle(object: &str, a: f64) -> Result<String, WriteError> {
    if !a.is_finite() {
        return Err(WriteError::new(object, format!("angle {a} is not finite")));
    }
    Ok(fmt_altium_float(norm_deg(a)))
}

/// Arc end angle: keep a full circle as 360 (Altium writes 0..360 for circles).
fn end_angle(object: &str, start: f64, end: f64) -> Result<String, WriteError> {
    if !end.is_finite() || !start.is_finite() {
        return Err(WriteError::new(object, "arc angle is not finite"));
    }
    let s = norm_deg(start);
    let mut e = norm_deg(end);
    if (end - start).abs() >= 360.0 - 1e-9 || (e == s && end != start) {
        e = s + 360.0;
        if e >= 720.0 {
            e -= 360.0;
        }
    }
    Ok(fmt_altium_float(e))
}

fn nonneg(object: &str, what: &str, v: Coord) -> Result<(), WriteError> {
    if v < 0 {
        return Err(WriteError::new(
            object,
            format!("{what} {} is negative", fmt_mil(v)),
        ));
    }
    Ok(())
}

impl<'a> PcbWriter<'a> {
    fn new(board: &'a Board) -> Result<Self, WriteError> {
        let mut nets = HashMap::new();
        // names as Altium will hold them: characters outside Latin-1 become '?', so two names may merge
        let mut written: HashMap<Vec<u8>, &str> = HashMap::new();
        for (i, n) in board.nets.iter().enumerate() {
            let bytes = match crate::common::encode(&n.name) {
                crate::common::Encoded::Latin1(b) => b,
                crate::common::Encoded::Wide { fallback, .. } => fallback,
            };
            let shown: String = bytes.iter().map(|b| *b as char).collect();
            if let Some(other) = written.insert(bytes, n.name.as_str())
                && other != n.name
            {
                return Err(WriteError::new(
                    format!("Net #{i}"),
                    format!(
                        "net names {other:?} and {:?} would both be written as {shown:?} (Altium PCB net names are Latin-1)",
                        n.name
                    ),
                ));
            }
            let obj = format!("Net #{i}");
            check_value(&obj, "NAME", &n.name)?;
            if n.name.is_empty() {
                return Err(WriteError::new(obj, "empty net name"));
            }
            if nets.insert(n.name.as_str(), i).is_some() {
                return Err(WriteError::new(
                    obj,
                    format!("duplicate net name {:?}", n.name),
                ));
            }
        }
        Ok(PcbWriter {
            board,
            nets,
            out: Vec::with_capacity(1 << 20),
            warnings: Vec::new(),
            index: HashMap::new(),
        })
    }

    fn next(&mut self, kind: &'static str) -> usize {
        let e = self.index.entry(kind).or_insert(0);
        let v = *e;
        *e += 1;
        v
    }

    fn push(&mut self, r: Rec) {
        self.out.extend_from_slice(&r.finish());
        self.out.push(b'\n');
    }

    fn net(&self, object: &str, net: &Option<String>) -> Result<Option<usize>, WriteError> {
        match net {
            None => Ok(None),
            Some(n) => self.nets.get(n.as_str()).copied().map(Some).ok_or_else(|| {
                WriteError::new(object, format!("net {n:?} is not in the board's net list"))
            }),
        }
    }

    fn run(&mut self) -> Result<(), WriteError> {
        self.board_record()?;
        if let Some(n) = self.board.drc_max_violations {
            // Altium's own DesignRuleCheckerOptions record with the violation limit changed
            let mut r = Rec::new("DesignRuleCheckerOptions", true);
            r.b("DOMAKEDRCFILE", true)
                .b("DOMAKEDRCERRORLIST", true)
                .b("DOSUBNETDETAILS", true);
            r.f("REPORTFILENAME", "")
                .f("EXTERNALNETLISTFILENAME", "")
                .b("CHECKEXTERNALNETLIST", false);
            r.i("MAXVIOLATIONCOUNT", n as i64)
                .b("REPORTDRILLEDSMTPADS", true)
                .b("REPORTINVALIDMULTILAYERPADS", true);
            r.f("RULESETTOCHECK", "0,1,2,3,4,5,7,15,16,18,19,21,22,23,26,42,45,46,47,50,52,53,54,55,56,60,62,63,64,67,68");
            r.f(
                "ONLINERULESETTOCHECK",
                "0,1,2,3,4,5,9,11,15,17,18,22,23,24,45,46,47,50,51,55,60,62",
            );
            r.b("INTERNALPLANEWARNINGS", true)
                .b("VERIFYSHORTINGCOPPER", true)
                .b("REPORTBROKENPLANES", true);
            r.b("REPORTDEADCOPPER", true)
                .f("DEADCOPPERMINAREA", "10000000000.000000")
                .b("REPORTSTARVEDTHERMALS", true);
            r.i("MINSTARVEDCOPPERPERCENT", 50)
                .b("REPORTSTRADLINGHOLES", false)
                .b("REPORTHOLESINVOIDS", false);
            self.push(r);
        }
        self.classes()?;
        self.net_records();
        self.components()?;
        self.polygons()?;
        self.rules()?;
        let b = self.board;
        // Primitive kinds in Altium's file order; free primitives first, then each component's.
        let groups: Vec<(Option<usize>, &Primitives)> = std::iter::once((None, &b.free))
            .chain(
                b.components
                    .iter()
                    .enumerate()
                    .map(|(i, c)| (Some(i), &c.primitives)),
            )
            .collect();
        for (c, p) in &groups {
            for (k, a) in p.arcs.iter().enumerate() {
                self.arc(*c, k, a)?;
            }
        }
        for (c, p) in &groups {
            for (k, pad) in p.pads.iter().enumerate() {
                self.pad(*c, k, pad)?;
            }
        }
        for (c, p) in &groups {
            for (k, v) in p.vias.iter().enumerate() {
                self.via(*c, k, v)?;
            }
        }
        for (c, p) in &groups {
            for (k, t) in p.tracks.iter().enumerate() {
                self.track(*c, k, t)?;
            }
        }
        for (c, p) in &groups {
            for (k, t) in p.texts.iter().enumerate() {
                self.text(*c, k, t)?;
            }
        }
        for (c, p) in &groups {
            for (k, f) in p.fills.iter().enumerate() {
                self.fill(*c, k, f)?;
            }
        }
        for (c, p) in &groups {
            for (k, r) in p.regions.iter().enumerate() {
                self.region(*c, k, r)?;
            }
        }
        for (c, p) in &groups {
            for (k, pad) in p.pads.iter().enumerate() {
                if let Some(cs) = &pad.custom {
                    let obj = self.obj(*c, "Pad", k);
                    let net = self.net(&obj, &pad.net)?;
                    for shape in std::iter::once(&cs.shape).chain(cs.extra.iter()) {
                        for l in &cs.layers {
                            let n = if l.is_signal() || *l == Layer::MultiLayer {
                                net
                            } else {
                                None
                            };
                            self.region_shape(
                                &obj,
                                *c,
                                *l,
                                n,
                                0,
                                shape,
                                None,
                                &format!("{}_custom", pad.name),
                            )?;
                        }
                    }
                }
            }
        }
        for (i, cut) in b.cutouts.iter().enumerate() {
            self.cutout(i, cut)?;
        }
        for (pi, poly) in b.polygons.iter().enumerate() {
            let obj = format!("Polygon #{pi} {:?}", poly.name);
            let net = self.net(&obj, &poly.net)?;
            for (k, s) in poly.poured.iter().enumerate() {
                self.poured(&obj, pi, k, poly.layer, net, s)?;
            }
        }
        for (c, p) in &groups {
            for (k, body) in p.bodies.iter().enumerate() {
                self.body(*c, k, body)?;
            }
        }
        Ok(())
    }

    fn obj(&self, comp: Option<usize>, kind: &str, k: usize) -> String {
        match comp {
            None => format!("{kind} #{k}"),
            Some(c) => format!(
                "Component {} {kind} #{k}",
                self.board.components[c].designator
            ),
        }
    }

    // ------------------------------------------------------------------------------------------------- board

    fn board_record(&mut self) -> Result<(), WriteError> {
        let b = self.board;
        let mut r = Rec::new("Board", true);
        r.f("KIND", "Protel_Advanced_PCB").f("VERSION", "5.01");
        r.f("ORIGINX", fmt_mil(b.origin.x))
            .f("ORIGINY", fmt_mil(b.origin.y));
        let n = b.stack.copper.len();
        if !(2..=32).contains(&n) {
            return Err(WriteError::new(
                "Board layer stack",
                format!("{n} copper layers; Altium holds 2 to 32"),
            ));
        }
        if b.stack.dielectrics.len() != n - 1 {
            return Err(WriteError::new(
                "Board layer stack",
                format!(
                    "{} dielectrics for {n} copper layers (need {})",
                    b.stack.dielectrics.len(),
                    n - 1
                ),
            ));
        }
        let ids: Vec<u32> = (0..n)
            .map(|i| if i == n - 1 { 32 } else { i as u32 + 1 })
            .collect();
        for (i, cu) in b.stack.copper.iter().enumerate() {
            let l = ids[i];
            let obj = format!("Copper layer {i}");
            r.text(&obj, &format!("LAYER{l}NAME"), &cu.name)?;
            r.i(
                &format!("LAYER{l}PREV"),
                if i > 0 { ids[i - 1] as i64 } else { 0 },
            );
            r.i(
                &format!("LAYER{l}NEXT"),
                if i + 1 < n { ids[i + 1] as i64 } else { 0 },
            );
            r.b(&format!("LAYER{l}MECHENABLED"), false);
            nonneg(&obj, "copper thickness", cu.thickness)?;
            r.f(&format!("LAYER{l}COPTHICK"), fmt_mil(cu.thickness));
            if i + 1 < n {
                let d = &b.stack.dielectrics[i];
                let obj = format!("Dielectric below copper layer {i}");
                nonneg(&obj, "thickness", d.thickness)?;
                r.i(&format!("LAYER{l}DIELTYPE"), d.kind as i64);
                r.f(&format!("LAYER{l}DIELCONST"), format!("{:.3}", d.dk));
                r.f(&format!("LAYER{l}DIELHEIGHT"), fmt_mil(d.thickness));
                r.text(&obj, &format!("LAYER{l}DIELMATERIAL"), &d.material)?;
            }
        }
        for (side, s) in [
            ("TOP", &b.stack.top_surface),
            ("BOTTOM", &b.stack.bottom_surface),
        ] {
            if let Some(d) = s {
                let obj = format!("{side} surface layer");
                r.i(&format!("{side}TYPE"), d.kind as i64);
                r.f(&format!("{side}CONST"), format!("{:.3}", d.dk));
                r.f(&format!("{side}HEIGHT"), fmt_mil(d.thickness));
                r.text(&obj, &format!("{side}MATERIAL"), &d.material)?;
            }
        }
        let mut seen = [false; 17];
        for m in &b.mechanical_layers {
            let obj = format!("Mechanical layer {}", m.number);
            if !(1..=16).contains(&m.number) || seen[m.number as usize] {
                return Err(WriteError::new(
                    obj,
                    "mechanical layer number out of 1..16 or used twice",
                ));
            }
            seen[m.number as usize] = true;
            let l = 56 + m.number as u32;
            r.text(&obj, &format!("LAYER{l}NAME"), &m.name)?;
            r.b(&format!("LAYER{l}MECHENABLED"), true);
        }
        if b.outline.len() < 3 {
            return Err(WriteError::new(
                "Board outline",
                format!("{} vertices; need at least 3", b.outline.len()),
            ));
        }
        let mut closed = b.outline.clone();
        closed.push(Vertex {
            p: b.outline[0].p,
            arc: None,
        });
        contour_fields(&mut r, "Board outline", "", &closed)?;
        self.push(r);
        Ok(())
    }

    fn classes(&mut self) -> Result<(), WriteError> {
        let b = self.board;
        let mut names = std::collections::HashSet::new();
        for (i, c) in b.net_classes.iter().enumerate() {
            let obj = format!("Net class {:?}", c.name);
            let bytes = match crate::common::encode(&c.name) {
                crate::common::Encoded::Latin1(b) => b,
                crate::common::Encoded::Wide { fallback, .. } => fallback,
            };
            if !names.insert(bytes) {
                return Err(WriteError::new(
                    obj,
                    "duplicate net class name (as written in Latin-1)",
                ));
            }
            let mut r = Rec::new("Class", true);
            r.i("INDEXFORSAVE", i as i64).f("LAYER", "UNKNOWN");
            r.text(&obj, "NAME", &c.name)?;
            r.i("KIND", 0).b("SUPERCLASS", false);
            for (k, m) in c.members.iter().enumerate() {
                if !self.nets.contains_key(m.as_str()) {
                    return Err(WriteError::new(
                        &obj,
                        format!("member {m:?} is not a net of the board"),
                    ));
                }
                r.text(&obj, &format!("M{k}"), m)?;
            }
            self.push(r);
        }
        Ok(())
    }

    fn net_records(&mut self) {
        let b = self.board;
        for (i, n) in b.nets.iter().enumerate() {
            let mut r = Rec::new("Net", true);
            r.i("ID", i as i64).i("INDEXFORSAVE", i as i64);
            // names were checked in new(); a name outside Latin-1 keeps a '?' fallback
            if let Ok(Some(_)) = r.text("Net", "NAME", &n.name) {
                self.warnings.push(Warning::new(
                    format!("Net {:?}", n.name),
                    "name outside Latin-1 written with '?'",
                ));
            }
            r.b("VISIBLE", true);
            self.push(r);
        }
    }

    fn components(&mut self) -> Result<(), WriteError> {
        let b = self.board;
        for (i, c) in b.components.iter().enumerate() {
            let obj = format!("Component {:?}", c.designator);
            if !matches!(c.layer, Layer::Top | Layer::Bottom) {
                return Err(WriteError::new(
                    obj,
                    format!("component layer {:?}; must be Top or Bottom", c.layer),
                ));
            }
            let mut r = Rec::new("Component", true);
            r.i("ID", i as i64)
                .i("INDEXFORSAVE", i as i64)
                .f("LAYER", layer_tok(&obj, c.layer)?);
            r.f("X", fmt_mil(c.position.x))
                .f("Y", fmt_mil(c.position.y));
            r.text(&obj, "PATTERN", &c.pattern)?;
            r.b("NAMEON", c.name_on).b("COMMENTON", c.comment_on);
            r.f("ROTATION", angle(&obj, c.rotation)?);
            r.f("HEIGHT", fmt_mil(c.height))
                .i("COMPONENTKIND", c.kind as i64);
            let mut wide = Vec::new();
            for (key, v) in [
                ("SOURCEDESIGNATOR", &c.source.designator),
                ("SOURCEUNIQUEID", &c.source.unique_id),
                ("SOURCEHIERARCHICALPATH", &c.source.hierarchical_path),
                ("SOURCELIBREFERENCE", &c.source.lib_reference),
            ] {
                if r.text(&obj, key, v)?.is_some() {
                    wide.push(key);
                }
            }
            if !c.source.footprint_library.is_empty() {
                r.text(&obj, "SOURCEFOOTPRINTLIBRARY", &c.source.footprint_library)?;
            }
            if !c.source.component_library.is_empty() {
                r.text(&obj, "SOURCECOMPONENTLIBRARY", &c.source.component_library)?;
            }
            if !c.source.description.is_empty() {
                r.text(&obj, "SOURCEDESCRIPTION", &c.source.description)?;
            }
            if let Some(u) = &c.unique_id {
                r.text(&obj, "UNIQUEID", u)?;
            }
            if !wide.is_empty() {
                self.warnings.push(Warning::new(
                    &obj,
                    format!("{wide:?} outside Latin-1 written with '?'"),
                ));
            }
            self.push(r);
        }
        // parameters after the components, as Altium orders them (its examples: Component, ParamItem)
        for (i, c) in b.components.iter().enumerate() {
            let obj = format!("Component {:?}", c.designator);
            for (name, value) in &c.parameters {
                let mut r = Rec::new("ParamItem", true);
                r.f("PRIMITIVEINDEX", format!("Component#{i}"));
                r.text(&obj, "NAME", name)?;
                r.text(&obj, "VALUE", value)?;
                r.b("ISIMPORTED", true);
                self.push(r);
            }
        }
        let mut seen = HashMap::new();
        for c in &b.components {
            *seen.entry(c.designator.as_str()).or_insert(0) += 1;
        }
        let mut dup: Vec<_> = seen.into_iter().filter(|(_, n)| *n > 1).collect();
        dup.sort();
        for (d, n) in dup {
            self.warnings.push(Warning::new(
                format!("Component {d:?}"),
                format!("designator used {n} times"),
            ));
        }
        Ok(())
    }

    fn polygons(&mut self) -> Result<(), WriteError> {
        let b = self.board;
        for (i, p) in b.polygons.iter().enumerate() {
            let obj = format!("Polygon #{i} {:?}", p.name);
            let net = self.net(&obj, &p.net)?;
            let mut r = Rec::new("Polygon", true);
            r.i("ID", i as i64);
            if let Some(n) = net {
                r.i("NET", n as i64);
            }
            r.i("INDEXFORSAVE", i as i64)
                .f("LAYER", layer_tok(&obj, p.layer)?);
            r.f("POLYGONTYPE", "Polygon")
                .b("POUROVER", p.pour_over)
                .b("REMOVEDEAD", p.remove_dead);
            r.f("GRIDSIZE", fmt_mil(p.grid))
                .f("TRACKWIDTH", fmt_mil(p.track_width));
            r.f("HATCHSTYLE", "Solid")
                .b("USEOCTAGONS", false)
                .f("MINPRIMLENGTH", fmt_mil(p.min_prim_length));
            if p.outline.len() < 3 {
                return Err(WriteError::new(
                    obj,
                    "polygon outline has fewer than 3 vertices",
                ));
            }
            let mut closed = p.outline.clone();
            closed.push(Vertex {
                p: p.outline[0].p,
                arc: None,
            });
            contour_fields(&mut r, &obj, "", &closed)?;
            r.b("SHELVED", false)
                .f("RESTORELAYER", "UNKNOWN")
                .f("RESTORENET", "");
            r.b("REMOVEISLANDSBYAREA", true).b("REMOVENECKS", true);
            r.f("ARCRESOLUTION", "0.5mil").f("POUROVERSTYLE", "1");
            if let Some((wide, _)) = r.text(&obj, "NAME", &p.name)? {
                r.f("WIDENAME", wide);
            }
            r.i("POURINDEX", p.pour_index as i64)
                .b("IGNOREVIOLATIONS", false);
            self.push(r);
        }
        Ok(())
    }

    fn rules(&mut self) -> Result<(), WriteError> {
        let b = self.board;
        for (i, rule) in b.rules.iter().enumerate() {
            let mut r = Rec::new("DXPRule", true);
            r.i("INDEXFORSAVE", i as i64);
            let (kind, name, s1, s2, prio) = match rule {
                Rule::Width {
                    name,
                    scope,
                    priority,
                    ..
                } => ("Width", name, scope.as_str(), "All", *priority),
                Rule::Clearance {
                    name,
                    scope1,
                    scope2,
                    priority,
                    ..
                } => (
                    "Clearance",
                    name,
                    scope1.as_str(),
                    scope2.as_str(),
                    *priority,
                ),
                Rule::RoutingVias {
                    name,
                    scope,
                    priority,
                    ..
                } => ("RoutingVias", name, scope.as_str(), "All", *priority),
                Rule::Other {
                    kind,
                    name,
                    scope1,
                    scope2,
                    priority,
                    ..
                } => (
                    kind.as_str(),
                    name,
                    scope1.as_str(),
                    scope2.as_str(),
                    *priority,
                ),
            };
            let obj = format!("Rule {name:?}");
            r.text(&obj, "RULEKIND", kind)?;
            let netscope = if kind == "Clearance" {
                "DifferentNets"
            } else {
                "AnyNet"
            };
            r.f("NETSCOPE", netscope).f("LAYERKIND", "SameLayer");
            r.text(&obj, "SCOPE1EXPRESSION", s1)?;
            r.text(&obj, "SCOPE2EXPRESSION", s2)?;
            r.text(&obj, "NAME", name)?;
            let on = match rule {
                Rule::Other { enabled, .. } => *enabled,
                _ => true,
            };
            r.b("ENABLED", on)
                .i("PRIORITY", prio as i64)
                .f("COMMENT", "");
            match rule {
                Rule::Width {
                    min,
                    preferred,
                    max,
                    ..
                } => {
                    if !(min <= preferred && preferred <= max) {
                        return Err(WriteError::new(
                            obj,
                            "width rule needs min <= preferred <= max",
                        ));
                    }
                    r.f("MAXLIMIT", fmt_mil(*max))
                        .f("MINLIMIT", fmt_mil(*min))
                        .f("PREFEREDWIDTH", fmt_mil(*preferred));
                    for (pre, n) in self.width_layer_prefixes() {
                        let _ = n;
                        r.f(&format!("{pre}_MINWIDTH"), fmt_mil(*min));
                        r.f(&format!("{pre}_MAXWIDTH"), fmt_mil(*max));
                        r.f(&format!("{pre}_PREFWIDTH"), fmt_mil(*preferred));
                    }
                }
                Rule::Clearance { gap, .. } => {
                    nonneg(&obj, "gap", *gap)?;
                    r.f("GAP", fmt_mil(*gap))
                        .f("GENERICCLEARANCE", fmt_mil(*gap));
                    r.b("IGNOREPADTOPADCLEARANCEINFOOTPRINT", false);
                }
                Rule::RoutingVias {
                    width,
                    hole,
                    min_width,
                    max_width,
                    min_hole,
                    max_hole,
                    ..
                } => {
                    r.f("HOLEWIDTH", fmt_mil(*hole))
                        .f("WIDTH", fmt_mil(*width))
                        .f("VIASTYLE", "Through Hole");
                    r.f("MINHOLEWIDTH", fmt_mil(*min_hole))
                        .f("MINWIDTH", fmt_mil(*min_width));
                    r.f("MAXHOLEWIDTH", fmt_mil(*max_hole))
                        .f("MAXWIDTH", fmt_mil(*max_width));
                }
                Rule::Other { fields, .. } => {
                    for (k, v) in fields {
                        check_value(&obj, k, k)?;
                        r.text(&obj, k, v)?;
                    }
                }
            }
            self.push(r);
        }
        Ok(())
    }

    /// Per-layer prefixes of width rules: TOPLAYER, MIDLAYER<k>, BOTTOMLAYER.
    fn width_layer_prefixes(&self) -> Vec<(String, usize)> {
        let n = self.board.stack.copper.len();
        (0..n)
            .map(|i| {
                let p = if i == 0 {
                    "TOPLAYER".to_string()
                } else if i == n - 1 {
                    "BOTTOMLAYER".to_string()
                } else {
                    format!("MIDLAYER{i}")
                };
                (p, i)
            })
            .collect()
    }

    // ---------------------------------------------------------------------------------------------- primitives

    fn head(&mut self, r: &mut Rec, kind: &'static str, net: Option<usize>, comp: Option<usize>) {
        if let Some(n) = net {
            r.i("NET", n as i64);
        }
        if let Some(c) = comp {
            r.i("COMPONENT", c as i64);
        }
        let k = self.next(kind);
        r.i("INDEXFORSAVE", k as i64);
    }

    fn keepout(r: &mut Rec, k: Option<u8>) {
        if let Some(bits) = k {
            r.b("KEEPOUT", true).i("KEEPOUTRESTRICTIONS", bits as i64);
        }
    }

    fn arc(&mut self, comp: Option<usize>, k: usize, a: &Arc) -> Result<(), WriteError> {
        let obj = self.obj(comp, "Arc", k);
        let net = self.net(&obj, &a.net)?;
        if a.radius <= 0 {
            return Err(WriteError::new(obj, "arc radius must be positive"));
        }
        nonneg(&obj, "width", a.width)?;
        let mut r = Rec::new("Arc", true);
        self.head(&mut r, "Arc", net, comp);
        r.f("LAYER", layer_tok(&obj, a.layer)?);
        Self::keepout(&mut r, a.keepout);
        r.f("LOCATION.X", fmt_mil(a.center.x))
            .f("LOCATION.Y", fmt_mil(a.center.y))
            .f("RADIUS", fmt_mil(a.radius));
        r.f("STARTANGLE", angle(&obj, a.start_angle)?)
            .f("ENDANGLE", end_angle(&obj, a.start_angle, a.end_angle)?);
        r.f("WIDTH", fmt_mil(a.width));
        self.push(r);
        Ok(())
    }

    fn pad(&mut self, comp: Option<usize>, k: usize, p: &Pad) -> Result<(), WriteError> {
        let obj = self.obj(comp, "Pad", k);
        let net = self.net(&obj, &p.net)?;
        let mut r = Rec::new("Pad", true);
        self.head(&mut r, "Pad", net, comp);
        r.f("LAYER", layer_tok(&obj, p.layer)?);
        r.text(&obj, "NAME", &p.name)?;
        r.f("X", fmt_mil(p.position.x))
            .f("Y", fmt_mil(p.position.y));
        let tok = |s: PadShape| match s {
            PadShape::Round => "ROUND",
            PadShape::Rectangle => "RECTANGLE",
            PadShape::Octagonal => "OCTAGONAL",
            PadShape::RoundedRectangle { .. } => "ROUNDEDRECTANGLE",
        };
        for s in std::iter::once(&p.size).chain(p.stack.iter().flatten()) {
            if s.x <= 0 || s.y <= 0 {
                return Err(WriteError::new(
                    &obj,
                    format!(
                        "pad size {} x {} must be positive",
                        fmt_mil(s.x),
                        fmt_mil(s.y)
                    ),
                ));
            }
        }
        r.f("XSIZE", fmt_mil(p.size.x))
            .f("YSIZE", fmt_mil(p.size.y))
            .f("SHAPE", tok(p.size.shape));
        let hole = p.hole.map(|h| h.size).unwrap_or(0);
        if p.hole.is_some() && p.layer != Layer::MultiLayer {
            return Err(WriteError::new(
                &obj,
                "a pad with a hole must be on MULTILAYER",
            ));
        }
        nonneg(&obj, "hole", hole)?;
        r.f("HOLESIZE", fmt_mil(hole))
            .f("ROTATION", angle(&obj, p.rotation)?);
        r.b("PLATED", p.hole.map(|h| h.plated).unwrap_or(true));
        match &p.stack {
            None => {
                r.i("PADMODE", 0);
            }
            Some([top, mid, bot]) => {
                r.i("PADMODE", 2);
                r.f("TOPXSIZE", fmt_mil(top.x))
                    .f("MIDXSIZE", fmt_mil(mid.x))
                    .f("BOTXSIZE", fmt_mil(bot.x));
                r.f("TOPYSIZE", fmt_mil(top.y))
                    .f("MIDYSIZE", fmt_mil(mid.y))
                    .f("BOTYSIZE", fmt_mil(bot.y));
                r.f("TOPSHAPE", tok(top.shape))
                    .f("MIDSHAPE", tok(mid.shape))
                    .f("BOTSHAPE", tok(bot.shape));
            }
        }
        // Rounded rectangles in Altium's own order (rich_resave.PcbDoc): OVERRIDEWITHV6_6SHAPES=TRUE, then
        // TOPLAYER, MIDLAYER1..30, BOTTOMLAYER shape and corner percentage.
        let (top, mid, bot) = match &p.stack {
            None => (p.size, p.size, p.size),
            Some([t, m, b]) => (*t, *m, *b),
        };
        let is_rr = |s: &PadSize| matches!(s.shape, PadShape::RoundedRectangle { .. });
        if is_rr(&top) || is_rr(&mid) || is_rr(&bot) {
            r.b("OVERRIDEWITHV6_6SHAPES", true);
            let layer = |r: &mut Rec, pre: &str, s: &PadSize| {
                let (shape, pct) = match s.shape {
                    PadShape::RoundedRectangle { corner_pct } => {
                        ("ROUNDEDRECTANGLE", corner_pct.min(100) as i64)
                    }
                    other => (tok(other), 0),
                };
                r.f(&format!("{pre}SHAPE"), shape)
                    .i(&format!("{pre}CRPCT"), pct);
            };
            layer(&mut r, "TOPLAYER", &top);
            for k in 1..=30 {
                layer(&mut r, &format!("MIDLAYER{k}"), &mid);
            }
            layer(&mut r, "BOTTOMLAYER", &bot);
        }
        if let Some(h) = &p.hole {
            match h.kind {
                HoleKind::Round => {
                    r.i("HOLETYPE", 0);
                }
                HoleKind::Square => {
                    r.i("HOLETYPE", 1);
                }
                HoleKind::Slot { length, rotation } => {
                    if length < h.size {
                        return Err(WriteError::new(
                            &obj,
                            "slot length is shorter than its width",
                        ));
                    }
                    r.i("HOLETYPE", 2)
                        .f("HOLEWIDTH", fmt_mil(length))
                        .f("HOLEROTATION", angle(&obj, rotation)?);
                }
            }
        }
        for (key, e) in [("SOLDERMASK", p.mask), ("PASTEMASK", p.paste)] {
            match e {
                Expansion::Rule => {
                    r.f(&format!("{key}EXPANSIONMODE"), "Rule");
                }
                Expansion::Manual(v) => {
                    r.f(&format!("{key}EXPANSIONMODE"), "Manual")
                        .f(&format!("{key}EXPANSION_MANUAL"), fmt_mil(v));
                }
                Expansion::NoOpening => {
                    r.f(&format!("{key}EXPANSIONMODE"), "None");
                }
            }
        }
        self.push(r);
        Ok(())
    }

    fn via(&mut self, comp: Option<usize>, k: usize, v: &Via) -> Result<(), WriteError> {
        let obj = self.obj(comp, "Via", k);
        let net = self.net(&obj, &v.net)?;
        if v.hole <= 0 || v.diameter < v.hole {
            return Err(WriteError::new(obj, "via needs 0 < hole <= diameter"));
        }
        if !v.start_layer.is_signal()
            || !v.end_layer.is_signal()
            || v.start_layer.v6() >= v.end_layer.v6()
        {
            return Err(WriteError::new(
                obj,
                "via start layer must be a signal layer above its end layer",
            ));
        }
        let mut r = Rec::new("Via", true);
        self.head(&mut r, "Via", net, comp);
        r.f("LAYER", "MULTILAYER");
        r.f("X", fmt_mil(v.position.x))
            .f("Y", fmt_mil(v.position.y));
        r.f("DIAMETER", fmt_mil(v.diameter))
            .f("HOLESIZE", fmt_mil(v.hole));
        r.f("STARTLAYER", layer_tok(&obj, v.start_layer)?)
            .f("ENDLAYER", layer_tok(&obj, v.end_layer)?);
        r.b("TENTINGTOP", v.tented_top)
            .b("TENTINGBOTTOM", v.tented_bottom);
        self.push(r);
        Ok(())
    }

    fn track(&mut self, comp: Option<usize>, k: usize, t: &Track) -> Result<(), WriteError> {
        let obj = self.obj(comp, "Track", k);
        let net = self.net(&obj, &t.net)?;
        nonneg(&obj, "width", t.width)?;
        if t.start == t.end {
            self.warnings.push(Warning::new(
                &obj,
                "zero-length track: Altium 24 drops it on load (measured); write a dot as a full-circle arc",
            ));
        }
        let mut r = Rec::new("Track", true);
        self.head(&mut r, "Track", net, comp);
        r.f("LAYER", layer_tok(&obj, t.layer)?);
        Self::keepout(&mut r, t.keepout);
        r.f("X1", fmt_mil(t.start.x))
            .f("Y1", fmt_mil(t.start.y))
            .f("X2", fmt_mil(t.end.x))
            .f("Y2", fmt_mil(t.end.y));
        r.f("WIDTH", fmt_mil(t.width));
        self.push(r);
        Ok(())
    }

    fn text(&mut self, comp: Option<usize>, k: usize, t: &Text) -> Result<(), WriteError> {
        let obj = self.obj(comp, "Text", k);
        if t.role != TextRole::Free && comp.is_none() {
            return Err(WriteError::new(
                obj,
                "designator / comment text outside a component",
            ));
        }
        let mut r = Rec::new("Text", true);
        self.head(&mut r, "Text", None, comp);
        r.f("LAYER", layer_tok(&obj, t.layer)?);
        r.f("X", fmt_mil(t.position.x))
            .f("Y", fmt_mil(t.position.y));
        r.f("HEIGHT", fmt_mil(t.height))
            .f("WIDTH", fmt_mil(t.width));
        r.f("FONT", "DEFAULT")
            .f("ROTATION", angle(&obj, t.rotation)?)
            .b("MIRROR", t.mirror);
        let wide = r.text(&obj, "TEXT", &t.text)?;
        match t.role {
            TextRole::Designator => {
                r.f("DESIGNATOR", "True");
            }
            TextRole::Comment => {
                r.f("COMMENT", "True");
            }
            TextRole::Free => {}
        }
        if let Some(f) = &t.font_name {
            r.b("USETTFONTS", true)
                .b("BOLD", t.bold)
                .b("ITALIC", t.italic);
            r.text(&obj, "FONTNAME", f)?;
        }
        if let Some((w, _)) = wide {
            r.f("WIDESTRING", w);
            if t.font_name.is_none() {
                self.warnings.push(Warning::new(
                    &obj,
                    "non-Latin-1 text: stroke font shows '?', WIDESTRING carries it",
                ));
            }
        }
        self.push(r);
        Ok(())
    }

    fn fill(&mut self, comp: Option<usize>, k: usize, f: &Fill) -> Result<(), WriteError> {
        let obj = self.obj(comp, "Fill", k);
        let net = self.net(&obj, &f.net)?;
        let mut r = Rec::new("Fill", true);
        self.head(&mut r, "Fill", net, comp);
        r.f("LAYER", layer_tok(&obj, f.layer)?);
        Self::keepout(&mut r, f.keepout);
        r.f("X1", fmt_mil(f.corner1.x))
            .f("Y1", fmt_mil(f.corner1.y));
        r.f("X2", fmt_mil(f.corner2.x))
            .f("Y2", fmt_mil(f.corner2.y));
        r.f("ROTATION", angle(&obj, f.rotation)?);
        self.push(r);
        Ok(())
    }

    fn region(&mut self, comp: Option<usize>, k: usize, g: &Region) -> Result<(), WriteError> {
        let obj = self.obj(comp, "Region", k);
        let net = self.net(&obj, &g.net)?;
        let kind = match g.kind {
            RegionKind::Copper => 0,
            RegionKind::PolygonCutout => 1,
            RegionKind::BoardCutout => {
                return Err(WriteError::new(obj, "board cut-outs go in Board.cutouts"));
            }
        };
        self.region_shape(&obj, comp, g.layer, net, kind, &g.shape, g.keepout, &g.name)
    }

    #[allow(clippy::too_many_arguments)]
    fn region_shape(
        &mut self,
        obj: &str,
        comp: Option<usize>,
        layer: Layer,
        net: Option<usize>,
        kind: i64,
        s: &Shape,
        keepout: Option<u8>,
        name: &str,
    ) -> Result<(), WriteError> {
        if s.outer.len() < 3 {
            return Err(WriteError::new(obj, "region has fewer than 3 vertices"));
        }
        let mut r = Rec::new("Region", false);
        self.head(&mut r, "Region", net, comp);
        r.f("LAYER", layer_tok(obj, layer)?);
        Self::keepout(&mut r, keepout);
        r.i("KIND", kind);
        r.text(obj, "NAME", if name.is_empty() { " " } else { name })?;
        r.i("SUBPOLYINDEX", -1)
            .f("ARCRESOLUTION", "0.5mil")
            .b("ISSHAPEBASED", false);
        contour_fields(&mut r, obj, "MAINCONTOURVERTEXCOUNT", &s.outer)?;
        holes(&mut r, obj, &s.holes)?;
        self.push(r);
        Ok(())
    }

    fn cutout(&mut self, i: usize, s: &Shape) -> Result<(), WriteError> {
        let obj = format!("Board cut-out #{i}");
        if s.outer.len() < 3 {
            return Err(WriteError::new(obj, "cut-out has fewer than 3 vertices"));
        }
        if !s.holes.is_empty() {
            return Err(WriteError::new(obj, "a board cut-out cannot have holes"));
        }
        let mut r = Rec::new("Region", false);
        self.head(&mut r, "Region", None, None);
        r.f("LAYER", "MULTILAYER")
            .i("KIND", 3)
            .f("NAME", " ")
            .b("ISBOARDCUTOUT", true);
        r.i("SUBPOLYINDEX", -1)
            .f("ARCRESOLUTION", "0.5mil")
            .b("ISSHAPEBASED", false);
        contour_fields(&mut r, &obj, "MAINCONTOURVERTEXCOUNT", &s.outer)?;
        self.push(r);
        Ok(())
    }

    /// Poured copper of polygon `pi`: Altium's own form, raw-unit contour (`MVX`/`MVY`) and holes (`H<k>VX<i>`).
    fn poured(
        &mut self,
        obj: &str,
        pi: usize,
        sub: usize,
        layer: Layer,
        net: Option<usize>,
        s: &Shape,
    ) -> Result<(), WriteError> {
        if s.outer.len() < 3 {
            return Err(WriteError::new(
                format!("{obj} pour #{sub}"),
                "poured island has fewer than 3 vertices",
            ));
        }
        if s.outer.iter().any(|v| v.arc.is_some()) {
            return Err(WriteError::new(
                format!("{obj} pour #{sub}"),
                "poured copper must be straight-edged",
            ));
        }
        let mut r = Rec::new("Region", false);
        r.i("POLYGON", pi as i64);
        if let Some(n) = net {
            r.i("NET", n as i64);
        }
        let k = self.next("Region");
        r.i("INDEXFORSAVE", k as i64)
            .f("LAYER", layer_tok(obj, layer)?);
        r.f("NAME", " ")
            .i("KIND", 0)
            .i("SUBPOLYINDEX", sub as i64)
            .f("ARCRESOLUTION", "0.5mil");
        r.i("MAINCONTOURVERTEXCOUNT", s.outer.len() as i64);
        for (i, v) in s.outer.iter().enumerate() {
            r.f(&format!("MVX{i}"), fmt_raw(v.p.x))
                .f(&format!("MVY{i}"), fmt_raw(v.p.y));
        }
        holes(&mut r, obj, &s.holes)?;
        self.push(r);
        Ok(())
    }

    fn body(&mut self, comp: Option<usize>, k: usize, b: &ComponentBody) -> Result<(), WriteError> {
        let obj = self.obj(comp, "ComponentBody", k);
        if b.outline.len() < 3 {
            return Err(WriteError::new(
                obj,
                "body outline has fewer than 3 vertices",
            ));
        }
        if b.overall_height < b.standoff {
            return Err(WriteError::new(
                obj,
                "body overall height below its standoff",
            ));
        }
        let mut r = Rec::new("ComponentBody", false);
        self.head(&mut r, "ComponentBody", None, comp);
        r.f("LAYER", layer_tok(&obj, b.layer)?).i("KIND", 0);
        r.text(&obj, "NAME", if b.name.is_empty() { " " } else { &b.name })?;
        r.b("ISSHAPEBASED", true)
            .f("STANDOFFHEIGHT", fmt_mil(b.standoff))
            .f("OVERALLHEIGHT", fmt_mil(b.overall_height));
        r.i("BODYPROJECTION", 0)
            .i("BODYCOLOR3D", b.color as i64)
            .f("BODYOPACITY3D", "1.000");
        r.i("MODEL.MODELTYPE", 0)
            .f("MODEL.EXTRUDED.MINZ", fmt_mil(b.standoff));
        r.f("MODEL.EXTRUDED.MAXZ", fmt_mil(b.overall_height));
        let vs: Vec<Vertex> = b
            .outline
            .iter()
            .map(|p| Vertex { p: *p, arc: None })
            .collect();
        contour_fields(&mut r, &obj, "MAINCONTOURVERTEXCOUNT", &vs)?;
        self.push(r);
        Ok(())
    }
}

/// `KIND<i>/VX<i>/VY<i>/CX<i>/CY<i>/SA<i>/EA<i>/R<i>` vertex list, preceded by `count_key=<n>` when given.
fn contour_fields(
    r: &mut Rec,
    obj: &str,
    count_key: &str,
    vs: &[Vertex],
) -> Result<(), WriteError> {
    if !count_key.is_empty() {
        r.i(count_key, vs.len() as i64);
    }
    let zero = fmt_altium_float(0.0);
    for (i, v) in vs.iter().enumerate() {
        match &v.arc {
            None => {
                r.i(&format!("KIND{i}"), 0)
                    .f(&format!("VX{i}"), fmt_mil(v.p.x))
                    .f(&format!("VY{i}"), fmt_mil(v.p.y));
                r.f(&format!("CX{i}"), "0mil").f(&format!("CY{i}"), "0mil");
                r.f(&format!("SA{i}"), &zero)
                    .f(&format!("EA{i}"), &zero)
                    .f(&format!("R{i}"), "0mil");
            }
            Some(a) => {
                if a.radius <= 0 {
                    return Err(WriteError::new(
                        obj,
                        format!("arc vertex {i} has a non-positive radius"),
                    ));
                }
                r.i(&format!("KIND{i}"), 1)
                    .f(&format!("VX{i}"), fmt_mil(v.p.x))
                    .f(&format!("VY{i}"), fmt_mil(v.p.y));
                r.f(&format!("CX{i}"), fmt_mil(a.center.x))
                    .f(&format!("CY{i}"), fmt_mil(a.center.y));
                r.f(&format!("SA{i}"), angle(obj, a.start_angle)?)
                    .f(&format!("EA{i}"), angle(obj, a.end_angle)?);
                r.f(&format!("R{i}"), fmt_mil(a.radius));
            }
        }
    }
    Ok(())
}

fn holes(r: &mut Rec, obj: &str, holes: &[Vec<Point>]) -> Result<(), WriteError> {
    r.i("HOLECOUNT", holes.len() as i64);
    for (k, h) in holes.iter().enumerate() {
        if h.len() < 3 {
            return Err(WriteError::new(
                obj,
                format!("hole {k} has fewer than 3 vertices"),
            ));
        }
        r.i(&format!("HOLE{k}VERTEXCOUNT"), h.len() as i64);
        for (i, p) in h.iter().enumerate() {
            r.f(&format!("H{k}VX{i}"), fmt_raw(p.x))
                .f(&format!("H{k}VY{i}"), fmt_raw(p.y));
        }
    }
    Ok(())
}
