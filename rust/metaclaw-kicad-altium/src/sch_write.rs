//! Schematic ASCII writer (.SchDoc): CRLF line endings (an LF file opens empty), Latin-1, header with WEIGHT,
//! OWNERINDEX computed here (0 = the sheet record, the first record after the header).

use crate::common::{Output, Rec, Warning, WriteError, check_value};
use crate::sch::*;
use crate::units::{Coord, PER_SCH_UNIT, Point, sch_split};

/// Write one sheet. Every object must already carry its UNIQUEID where one is needed (see
/// [`crate::project::assign_unique_ids`]).
pub fn write_sch_ascii(sheet: &Sheet) -> Result<Output, WriteError> {
    let mut w = SchWriter {
        sheet,
        recs: Vec::new(),
        warnings: Vec::new(),
    };
    w.run()?;
    let mut out = Vec::with_capacity(64 * 1024);
    let mut head = Rec::header("Protel for Windows - Schematic Capture Ascii File Version 5.0");
    head.i("WEIGHT", w.recs.len() as i64).i("MINORVERSION", 9);
    head.text(
        &format!("Sheet {}", sheet.file_name),
        "UNIQUEID",
        &sheet.unique_id,
    )?;
    out.extend_from_slice(&head.finish());
    out.extend_from_slice(b"\r\n");
    for r in w.recs {
        out.extend_from_slice(&r);
        out.extend_from_slice(b"\r\n");
    }
    Ok(Output {
        bytes: out,
        warnings: w.warnings,
    })
}

struct SchWriter<'a> {
    sheet: &'a Sheet,
    recs: Vec<Vec<u8>>,
    warnings: Vec<Warning>,
}

/// Schematic coordinate fields: `KEY=<units>` and `KEY_FRAC=<1/100000 unit>` when not whole.
fn coord(r: &mut Rec, key: &str, c: Coord) {
    let (i, f) = sch_split(c);
    r.i(key, i);
    if f != 0 {
        r.i(&format!("{key}_FRAC"), f);
    }
}

fn point(r: &mut Rec, prefix: &str, p: Point) {
    coord(r, &format!("{prefix}.X"), p.x);
    coord(r, &format!("{prefix}.Y"), p.y);
}

fn points(r: &mut Rec, pts: &[Point]) {
    r.i("LOCATIONCOUNT", pts.len() as i64);
    for (i, p) in pts.iter().enumerate() {
        coord(r, &format!("X{}", i + 1), p.x);
        coord(r, &format!("Y{}", i + 1), p.y);
    }
}

impl<'a> SchWriter<'a> {
    fn push(&mut self, r: Rec) -> usize {
        self.recs.push(r.finish());
        self.recs.len() - 1
    }

    fn obj(&self, what: String) -> String {
        format!("Sheet {}: {what}", self.sheet.file_name)
    }

    /// Text field with a `%UTF8%` duplicate before it when the value is not plain ASCII.
    fn text(&mut self, r: &mut Rec, obj: &str, key: &str, v: &str) -> Result<(), WriteError> {
        check_value(obj, key, v)?;
        if !v.is_ascii() {
            r.utf8(&format!("%UTF8%{key}"), v);
            if !v.chars().all(|c| (c as u32) < 0x100) {
                self.warnings.push(Warning::new(
                    obj,
                    format!("{key} outside Latin-1: %UTF8% copy written, '?' in {key}"),
                ));
            }
        }
        r.text(obj, key, v)?;
        Ok(())
    }

    fn run(&mut self) -> Result<(), WriteError> {
        let s = self.sheet;
        if s.unique_id.is_empty() {
            return Err(WriteError::new(self.obj("header".into()), "empty UNIQUEID"));
        }
        if s.fonts.is_empty() {
            return Err(WriteError::new(
                self.obj("font table".into()),
                "a sheet needs at least one font",
            ));
        }
        // 31: sheet header
        let mut r = Rec::new("31", true);
        r.i("FONTIDCOUNT", s.fonts.len() as i64);
        for (i, f) in s.fonts.iter().enumerate() {
            let k = i + 1;
            r.i(&format!("SIZE{k}"), f.size as i64);
            r.t(&format!("ITALIC{k}"), f.italic)
                .t(&format!("BOLD{k}"), f.bold);
            let obj = self.obj(format!("font {k}"));
            r.text(&obj, &format!("FONTNAME{k}"), &f.name)?;
        }
        r.f("USEMBCS", "T")
            .f("ISBOC", "T")
            .f("HOTSPOTGRIDON", "T")
            .i("HOTSPOTGRIDSIZE", 4);
        // AREACOLOR: Altium's own sheets carry the light sheet colour; without it AD24 draws the sheet black
        // (measured on the RX32 export, 2026-11-15)
        if s.sheet_style != 0 {
            // before SYSTEMFONT, where Altium's own sheets carry it; 0 (A4) is Altium's default and not written
            r.i("SHEETSTYLE", s.sheet_style.min(17) as i64);
        }
        r.i("SYSTEMFONT", 1).f("BORDERON", "T");
        if s.title_block {
            // Altium's standard title block (measured: drawn on a custom sheet too, 3500 x 800 mil at the lower
            // right corner; SHEETNUMBERSPACESIZE as Altium's own sheets)
            r.f("TITLEBLOCKON", "T").i("SHEETNUMBERSPACESIZE", 4);
        }
        r.i("AREACOLOR", 16_317_695)
            .f("SNAPGRIDON", "T")
            .i("SNAPGRIDSIZE", 5);
        r.f("VISIBLEGRIDON", "T")
            .i("VISIBLEGRIDSIZE", 10)
            .f("USECUSTOMSHEET", "T");
        let (wx, _) = sch_split(s.width + PER_SCH_UNIT - 1);
        let (hy, _) = sch_split(s.height + PER_SCH_UNIT - 1);
        r.i("CUSTOMX", wx).i("CUSTOMY", hy).i("DISPLAY_UNIT", 4);
        self.push(r);

        // sheet parameters (owned by the sheet: no OWNERINDEX), as Altium's own sheets carry them
        for (k, (name, text)) in s.parameters.iter().enumerate() {
            let obj = self.obj(format!("sheet parameter #{k} {name:?}"));
            if name.is_empty() {
                return Err(WriteError::new(obj, "empty parameter name"));
            }
            let mut r = Rec::new("41", true);
            r.i("OWNERPARTID", -1)
                .i("COLOR", 8_388_608)
                .i("FONTID", 1)
                .f("ISHIDDEN", "T");
            self.text(&mut r, &obj, "TEXT", text)?;
            self.text(&mut r, &obj, "NAME", name)?;
            r.i("READONLYSTATE", 1);
            self.push(r);
        }

        for (ci, c) in s.components.iter().enumerate() {
            self.component(ci, c)?;
        }
        for w in &s.wires {
            if w.points.len() < 2 {
                return Err(WriteError::new(
                    self.obj("wire".into()),
                    "a wire needs two points",
                ));
            }
            let mut r = Rec::new("27", true);
            r.i("OWNERPARTID", -1)
                .i("LINEWIDTH", 1)
                .i("COLOR", 8_388_608);
            points(&mut r, &w.points);
            self.push(r);
        }
        for b in &s.buses {
            if b.points.len() < 2 {
                return Err(WriteError::new(
                    self.obj("bus".into()),
                    "a bus needs two points",
                ));
            }
            let mut r = Rec::new("26", true);
            r.i("OWNERPARTID", -1)
                .i("LINEWIDTH", 2)
                .i("COLOR", 8_388_608);
            points(&mut r, &b.points);
            self.push(r);
        }
        for e in &s.bus_entries {
            let mut r = Rec::new("37", true);
            r.i("OWNERPARTID", -1);
            point(&mut r, "LOCATION", e.location);
            point(&mut r, "CORNER", e.corner);
            r.i("LINEWIDTH", 1).i("COLOR", 8_388_608);
            self.push(r);
        }
        for j in &s.junctions {
            let mut r = Rec::new("29", true);
            r.i("OWNERPARTID", -1);
            point(&mut r, "LOCATION", *j);
            r.i("COLOR", 128);
            self.push(r);
        }
        for (i, l) in s.net_labels.iter().enumerate() {
            let obj = self.obj(format!("NetLabel #{i} {:?}", l.text));
            if l.text.is_empty() {
                return Err(WriteError::new(obj, "empty net label"));
            }
            if l.font_id == 0 || l.font_id as usize > s.fonts.len() {
                return Err(WriteError::new(
                    obj,
                    format!(
                        "font {} is not one of the sheet's {} fonts",
                        l.font_id,
                        s.fonts.len()
                    ),
                ));
            }
            let mut r = Rec::new("25", true);
            r.i("OWNERPARTID", -1);
            point(&mut r, "LOCATION", l.location);
            r.i("COLOR", 128).i("FONTID", l.font_id as i64);
            if l.orientation != 0 {
                r.i("ORIENTATION", (l.orientation & 3) as i64);
            }
            if l.justification != 0 {
                r.i("JUSTIFICATION", l.justification.min(8) as i64);
            }
            self.text(&mut r, &obj, "TEXT", &l.text)?;
            self.push(r);
        }
        for (i, p) in s.power_ports.iter().enumerate() {
            let obj = self.obj(format!("PowerPort #{i} {:?}", p.text));
            let mut r = Rec::new("17", true);
            r.i("OWNERPARTID", -1)
                .i("STYLE", p.style as i64)
                .t("SHOWNETNAME", p.show_net_name);
            if p.orientation != 0 {
                r.i("ORIENTATION", (p.orientation & 3) as i64);
            }
            point(&mut r, "LOCATION", p.location);
            r.i("COLOR", 128).i("FONTID", 1);
            self.text(&mut r, &obj, "TEXT", &p.text)?;
            self.push(r);
        }
        for (i, p) in s.ports.iter().enumerate() {
            let obj = self.obj(format!("Port #{i} {:?}", p.name));
            let mut r = Rec::new("18", true);
            // styles 0..3 are horizontal (3 = arrows left and right), 4..7 vertical (7 = top and bottom)
            r.i("OWNERPARTID", -1)
                .i("STYLE", if p.vertical { 7 } else { 3 })
                .i("IOTYPE", p.io as i64);
            coord(&mut r, "WIDTH", p.width);
            point(&mut r, "LOCATION", p.location);
            r.i("COLOR", 128).i("FONTID", 1).i("AREACOLOR", 8_454_143);
            self.text(&mut r, &obj, "NAME", &p.name)?;
            r.i("HEIGHT", 10);
            if let Some(u) = &p.unique_id {
                r.text(&obj, "UNIQUEID", u)?;
            }
            self.push(r);
        }
        for (i, sym) in s.sheet_symbols.iter().enumerate() {
            self.sheet_symbol(i, sym)?;
        }
        for p in &s.no_ercs {
            let mut r = Rec::new("22", true);
            r.i("OWNERPARTID", -1);
            point(&mut r, "LOCATION", *p);
            r.i("COLOR", 255)
                .i("ORIENTATION", 1)
                .f("SYMBOL", "Thin Cross")
                .f("ISACTIVE", "T")
                .f("SUPPRESSALL", "T");
            self.push(r);
        }
        for (i, g) in s.graphics.iter().enumerate() {
            let obj = self.obj(format!("graphic #{i}"));
            self.graphic(&obj, None, -1, g)?;
        }
        for (i, t) in s.text_frames.iter().enumerate() {
            let obj = self.obj(format!("TextFrame #{i}"));
            let mut r = Rec::new("28", true);
            r.i("OWNERPARTID", -1);
            point(&mut r, "LOCATION", t.corner1);
            point(&mut r, "CORNER", t.corner2);
            r.i("AREACOLOR", 16_777_215)
                .i("FONTID", t.font_id as i64)
                .i("ALIGNMENT", 1);
            r.f("WORDWRAP", "T")
                .f("CLIPTORECT", "T")
                .t("SHOWBORDER", t.show_border);
            if t.text.contains("~1") || t.text.contains("~2") {
                self.warnings.push(Warning::new(
                    &obj,
                    "text contains '~1' / '~2', which Altium reads as a line break / tab",
                ));
            }
            let v = t.text.replace("\r\n", "\n").replace('\n', "~1");
            self.text(&mut r, &obj, "TEXT", &v)?;
            self.push(r);
        }
        Ok(())
    }

    fn component(&mut self, ci: usize, c: &SchComponent) -> Result<(), WriteError> {
        let obj = self.obj(format!("Component #{ci} {:?}", c.designator.text));
        if c.unique_id.is_empty() {
            return Err(WriteError::new(obj, "empty UNIQUEID"));
        }
        if c.part_count == 0 || c.current_part == 0 || c.current_part > c.part_count {
            return Err(WriteError::new(
                obj,
                format!(
                    "part {} of {} is out of range",
                    c.current_part, c.part_count
                ),
            ));
        }
        let mut r = Rec::new("1", true);
        self.text(&mut r, &obj, "LIBREFERENCE", &c.lib_reference)?;
        self.text(&mut r, &obj, "COMPONENTDESCRIPTION", &c.description)?;
        r.i("PARTCOUNT", c.part_count as i64 + 1)
            .i("DISPLAYMODECOUNT", 1)
            .i("OWNERPARTID", -1);
        point(&mut r, "LOCATION", c.location);
        r.i("CURRENTPARTID", c.current_part as i64);
        r.f("LIBRARYPATH", "*")
            .f("SOURCELIBRARYNAME", "*")
            .f("TARGETFILENAME", "*");
        r.text(&obj, "UNIQUEID", &c.unique_id)?;
        r.i("AREACOLOR", 11_599_871)
            .i("COLOR", 128)
            .f("PARTIDLOCKED", "F");
        self.text(&mut r, &obj, "DESIGNITEMID", &c.lib_reference)?;
        if c.orientation & 3 != 0 {
            r.i("ORIENTATION", (c.orientation & 3) as i64);
        }
        r.t("ISMIRRORED", c.mirrored);
        match c.kind {
            ComponentKind::Standard => {}
            // Altium's own forms (its example sheets; read back as kinds 1, 2 and 5)
            ComponentKind::Mechanical => {
                r.i("COMPONENTKIND", 1);
            }
            ComponentKind::Graphical => {
                r.i("COMPONENTKIND", 2);
            }
            ComponentKind::StandardNoBom => {
                r.i("COMPONENTKINDVERSION2", 5);
            }
            // Altium's own forms: COMPONENTKIND=4 stands in its example sheets; 3 is the same field
            ComponentKind::NetTie => {
                r.i("COMPONENTKIND", 3);
            }
            ComponentKind::NetTieNoBom => {
                r.i("COMPONENTKIND", 4);
            }
        }
        let owner = self.push(r) as i64;

        for (gi, g) in c.graphics.iter().enumerate() {
            let gobj = format!("{obj} graphic #{gi}");
            self.graphic(&gobj, Some(owner), g.owner_part as i64, &g.graphic)?;
        }
        for (pi, p) in c.pins.iter().enumerate() {
            let pobj = format!("{obj} pin #{pi} {:?}", p.designator);
            if p.owner_part == 0 || p.owner_part > c.part_count {
                // measured: Altium compiles no pin with OWNERPARTID=-1 (FORMAT_NOTES 5)
                return Err(WriteError::new(
                    pobj,
                    format!(
                        "pin part {} is not one of the component's {} parts",
                        p.owner_part, c.part_count
                    ),
                ));
            }
            let mut r = Rec::new("2", true);
            r.i("OWNERINDEX", owner).i(
                "OWNERPARTID",
                if p.owner_part == 0 {
                    -1
                } else {
                    p.owner_part as i64
                },
            );
            r.i("FORMALTYPE", 1).i("ELECTRICAL", p.electrical as i64);
            let mut cong = (p.orientation & 3) as i64 | 32;
            if p.hidden {
                cong |= 4;
            }
            if p.name_visible {
                cong |= 8;
            }
            if p.number_visible {
                cong |= 16;
            }
            r.i("PINCONGLOMERATE", cong);
            coord(&mut r, "PINLENGTH", p.length);
            point(&mut r, "LOCATION", p.location);
            self.text(&mut r, &pobj, "NAME", &p.name)?;
            self.text(&mut r, &pobj, "DESIGNATOR", &p.designator)?;
            if let Some(n) = &p.hidden_net {
                self.text(&mut r, &pobj, "HIDDENNETNAME", n)?;
            }
            // per-pin text (measured, see `PinText`): bit 1 custom position, bit 16 custom font
            for (pos_key, font_key, font) in [
                (
                    "PinName_PositionConglomerate",
                    "Name_CustomFontID",
                    p.text.name_font,
                ),
                (
                    "PinDesignator_PositionConglomerate",
                    "Designator_CustomFontID",
                    p.text.number_font,
                ),
            ] {
                if font as usize > self.sheet.fonts.len() {
                    return Err(WriteError::new(
                        &pobj,
                        format!(
                            "font {font} is not one of the sheet's {} fonts",
                            self.sheet.fonts.len()
                        ),
                    ));
                }
                let bits = i64::from(p.text.at_body) | if font > 0 { 16 } else { 0 };
                if bits != 0 {
                    r.i(pos_key, bits);
                }
                if font > 0 {
                    r.i(font_key, font as i64);
                }
            }
            self.push(r);
        }
        // designator
        let d = &c.designator;
        let mut r = Rec::new("34", true);
        r.i("OWNERINDEX", owner).i("OWNERPARTID", -1);
        point(&mut r, "LOCATION", d.location);
        r.i("COLOR", 8_388_608).i("FONTID", d.font_id as i64);
        if d.orientation & 3 != 0 {
            r.i("ORIENTATION", (d.orientation & 3) as i64);
        }
        if d.justification != 0 {
            r.i("JUSTIFICATION", d.justification.min(8) as i64);
        }
        self.text(&mut r, &obj, "TEXT", &d.text)?;
        r.f("NAME", "Designator")
            .i("READONLYSTATE", 1)
            .t("ISHIDDEN", d.hidden);
        self.push(r);
        for (k, p) in c.parameters.iter().enumerate() {
            let pobj = format!("{obj} parameter #{k} {:?}", p.name);
            let mut r = Rec::new("41", true);
            r.i("OWNERINDEX", owner).i("OWNERPARTID", -1);
            point(&mut r, "LOCATION", p.location);
            r.i("COLOR", 8_388_608).i("FONTID", p.font_id as i64);
            if p.orientation & 3 != 0 {
                r.i("ORIENTATION", (p.orientation & 3) as i64);
            }
            if p.justification != 0 {
                r.i("JUSTIFICATION", p.justification.min(8) as i64);
            }
            r.t("ISHIDDEN", p.hidden);
            self.text(&mut r, &pobj, "TEXT", &p.text)?;
            self.text(&mut r, &pobj, "NAME", &p.name)?;
            self.push(r);
        }
        if let Some(fp) = &c.footprint {
            let mut r = Rec::new("44", true);
            r.i("OWNERINDEX", owner);
            let il = self.push(r) as i64;
            let mut r = Rec::new("45", true);
            r.i("OWNERINDEX", il);
            self.text(&mut r, &obj, "DESCRIPTION", &fp.description)?;
            r.f("USECOMPONENTLIBRARY", "T");
            self.text(&mut r, &obj, "MODELNAME", &fp.model_name)?;
            r.f("MODELTYPE", "PCBLIB").i("DATAFILECOUNT", 1);
            self.text(&mut r, &obj, "MODELDATAFILEENTITY0", &fp.model_name)?;
            r.f("MODELDATAFILEKIND0", "PCBLib").f("ISCURRENT", "T");
            let im = self.push(r) as i64;
            for kind in ["46", "48"] {
                let mut r = Rec::new(kind, true);
                r.i("OWNERINDEX", im);
                self.push(r);
            }
        }
        Ok(())
    }

    fn graphic(
        &mut self,
        obj: &str,
        owner: Option<i64>,
        part: i64,
        g: &Graphic,
    ) -> Result<(), WriteError> {
        let head = |kind: &str| {
            let mut r = Rec::new(kind, true);
            if let Some(o) = owner {
                r.i("OWNERINDEX", o);
            }
            r.i("OWNERPARTID", part);
            r
        };
        let r = match g {
            Graphic::Rectangle {
                corner1,
                corner2,
                line_width,
                solid,
            } => {
                let mut r = head("14");
                point(&mut r, "LOCATION", *corner1);
                point(&mut r, "CORNER", *corner2);
                r.i("LINEWIDTH", *line_width as i64)
                    .i("COLOR", 128)
                    .i("AREACOLOR", 11_599_871)
                    .t("ISSOLID", *solid);
                r
            }
            Graphic::Line {
                start,
                end,
                line_width,
                color,
            } => {
                let mut r = head("13");
                point(&mut r, "LOCATION", *start);
                point(&mut r, "CORNER", *end);
                r.i("LINEWIDTH", *line_width as i64)
                    .i("COLOR", if *color == 0 { 128 } else { *color as i64 });
                r
            }
            Graphic::Polyline {
                points: pts,
                line_width,
            } => {
                if pts.len() < 2 {
                    return Err(WriteError::new(obj, "polyline needs two points"));
                }
                let mut r = head("6");
                r.i("LINEWIDTH", *line_width as i64).i("COLOR", 128);
                points(&mut r, pts);
                r
            }
            Graphic::Polygon {
                points: pts,
                line_width,
                solid,
            } => {
                if pts.len() < 3 {
                    return Err(WriteError::new(obj, "polygon needs three points"));
                }
                let mut r = head("7");
                r.i("LINEWIDTH", *line_width as i64)
                    .i("COLOR", 128)
                    .i("AREACOLOR", 11_599_871)
                    .t("ISSOLID", *solid);
                points(&mut r, pts);
                r
            }
            Graphic::Arc {
                center,
                radius,
                start_angle,
                end_angle,
                line_width,
            } => {
                if !start_angle.is_finite() || !end_angle.is_finite() {
                    return Err(WriteError::new(obj, "arc angle is not finite"));
                }
                let mut r = head("12");
                point(&mut r, "LOCATION", *center);
                coord(&mut r, "RADIUS", *radius);
                r.i("LINEWIDTH", *line_width as i64);
                let sa = start_angle.rem_euclid(360.0);
                let mut ea = end_angle.rem_euclid(360.0);
                if (end_angle - start_angle).abs() >= 360.0 - 1e-9 {
                    ea = sa + 360.0;
                }
                if sa != 0.0 {
                    r.f("STARTANGLE", format!("{sa:.3}"));
                }
                r.f("ENDANGLE", format!("{ea:.3}")).i("COLOR", 128);
                r
            }
            Graphic::Ellipse {
                center,
                radius_x,
                radius_y,
                solid,
                line_width,
            } => {
                let mut r = head("8");
                point(&mut r, "LOCATION", *center);
                coord(&mut r, "RADIUS", *radius_x);
                coord(&mut r, "SECONDARYRADIUS", *radius_y);
                r.i("LINEWIDTH", *line_width as i64)
                    .i("COLOR", 128)
                    .i("AREACOLOR", 11_599_871)
                    .t("ISSOLID", *solid);
                r
            }
            Graphic::Label {
                location,
                text,
                font_id,
                orientation,
            } => {
                let mut r = head("4");
                point(&mut r, "LOCATION", *location);
                r.i("COLOR", 8_388_608).i("FONTID", *font_id as i64);
                if orientation & 3 != 0 {
                    r.i("ORIENTATION", (orientation & 3) as i64);
                }
                self.text(&mut r, obj, "TEXT", text)?;
                r
            }
        };
        self.push(r);
        Ok(())
    }

    fn sheet_symbol(&mut self, i: usize, sym: &SheetSymbol) -> Result<(), WriteError> {
        let obj = self.obj(format!("SheetSymbol #{i} {:?}", sym.sheet_name));
        if sym.unique_id.is_empty() {
            return Err(WriteError::new(obj, "empty UNIQUEID"));
        }
        let mut r = Rec::new("15", true);
        r.i("OWNERPARTID", -1);
        point(&mut r, "LOCATION", sym.location);
        coord(&mut r, "XSIZE", sym.size_x);
        coord(&mut r, "YSIZE", sym.size_y);
        r.i("COLOR", 128)
            .i("AREACOLOR", 8_454_016)
            .f("ISSOLID", "T");
        r.text(&obj, "UNIQUEID", &sym.unique_id)?;
        r.f("SYMBOLTYPE", "Normal");
        let owner = self.push(r) as i64;
        for (k, e) in sym.entries.iter().enumerate() {
            let eobj = format!("{obj} entry #{k} {:?}", e.name);
            let mut r = Rec::new("16", true);
            r.i("OWNERINDEX", owner)
                .i("OWNERPARTID", -1)
                .i("SIDE", e.side as i64);
            // DISTANCEFROMTOP is in 100-mil steps (10 schematic units); the remainder goes in a fraction field
            let step = 10 * PER_SCH_UNIT;
            r.i("DISTANCEFROMTOP", e.distance / step);
            let rem = e.distance % step;
            if rem != 0 {
                // the remainder in 1/10000 mil (TESTED: an entry 250 mil from the top connects, FORMAT_NOTES 5)
                r.i("DISTANCEFROMTOP_FRAC1", rem);
            }
            r.i("COLOR", 128)
                .i("AREACOLOR", 8_454_143)
                .i("TEXTFONTID", 1)
                .f("TEXTSTYLE", "Full");
            self.text(&mut r, &eobj, "NAME", &e.name)?;
            r.i("IOTYPE", e.io as i64);
            self.push(r);
        }
        let mut r = Rec::new("32", true);
        r.i("OWNERINDEX", owner).i("OWNERPARTID", -1);
        point(
            &mut r,
            "LOCATION",
            Point::new(sym.location.x, sym.location.y + 5 * PER_SCH_UNIT),
        );
        r.i("FONTID", 1);
        self.text(&mut r, &obj, "TEXT", &sym.sheet_name)?;
        self.push(r);
        let mut r = Rec::new("33", true);
        r.i("OWNERINDEX", owner).i("OWNERPARTID", -1);
        point(
            &mut r,
            "LOCATION",
            Point::new(
                sym.location.x,
                sym.location.y - sym.size_y - 8 * PER_SCH_UNIT,
            ),
        );
        r.i("FONTID", 1);
        self.text(&mut r, &obj, "TEXT", &sym.file_name)?;
        self.push(r);
        Ok(())
    }
}
