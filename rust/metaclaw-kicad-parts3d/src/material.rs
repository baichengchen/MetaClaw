//! Material classes and the palette (DESIGN.md 4.4, INTERFACE.md 3.4). sRGB, each channel byte / 255; the
//! renderer has no colour table of its own.

pub const INSTANCE: u8 = 0;
pub const MOLD_BLACK: u8 = 1;
pub const CERAMIC: u8 = 2;
pub const FERRITE: u8 = 3;
pub const TIN: u8 = 4;
pub const GOLD: u8 = 5;
pub const ALU: u8 = 6;
pub const CAN_SLEEVE: u8 = 7;
pub const TANTALUM: u8 = 8;
pub const BAND_LIGHT: u8 = 9;
pub const BAND_DARK: u8 = 10;
pub const MARK: u8 = 11;
pub const LED_BODY: u8 = 12;
pub const LED_LENS: u8 = 13;
pub const PLASTIC_BLACK: u8 = 14;
pub const PLASTIC_BEIGE: u8 = 15;
pub const PLASTIC_WHITE: u8 = 16;
pub const TERMINAL_GREEN: u8 = 17;
pub const TRIMMER_BLUE: u8 = 18;
pub const CERAMIC_DISC: u8 = 19;
pub const AXIAL_BEIGE: u8 = 20;
pub const FILM_RED: u8 = 21;
pub const CERAMIC_BASE: u8 = 22;
pub const BGA_SUBSTRATE: u8 = 23;
pub const FUSE: u8 = 24;
pub const BOX_DEFAULT: u8 = 25;
pub const LENS_RED: u8 = 26;
pub const LENS_GREEN: u8 = 27;
pub const LENS_BLUE: u8 = 28;
pub const LENS_YELLOW: u8 = 29;
pub const LENS_ORANGE: u8 = 30;
pub const LENS_WHITE: u8 = 31;

pub const CLASS_COUNT: usize = 32;

/// Alpha of the translucent classes (13 and 26..31).
pub const LENS_ALPHA: f64 = 0.65;

/// (name, sRGB hex, translucent) per class.
pub const PALETTE: [(&str, u32, bool); CLASS_COUNT] = [
    ("instance", 0x000000, false),
    ("mold_black", 0x1d1d1f, false),
    ("ceramic", 0xb48a5a, false),
    ("ferrite", 0x3c3c3e, false),
    ("tin", 0xc9ccd1, false),
    ("gold", 0xd6a842, false),
    ("alu", 0xd4d8de, false),
    ("can_sleeve", 0x233a5e, false),
    ("tantalum", 0xe0a526, false),
    ("band_light", 0xd9d9d9, false),
    ("band_dark", 0x5a3a1a, false),
    ("mark", 0x8e8e93, false),
    ("led_body", 0xf2f2ee, false),
    ("led_lens", 0xfff4d6, true),
    ("plastic_black", 0x2b2b2d, false),
    ("plastic_beige", 0xe6dcc4, false),
    ("plastic_white", 0xf0f0f0, false),
    ("terminal_green", 0x2f8a4c, false),
    ("trimmer_blue", 0x2f5fa6, false),
    ("ceramic_disc", 0xd88a2c, false),
    ("axial_beige", 0xd6c29a, false),
    ("film_red", 0xa63a2c, false),
    ("ceramic_base", 0xd9c7a0, false),
    ("bga_substrate", 0x3e4a32, false),
    ("fuse", 0xe8e2d6, false),
    ("box_default", 0x2b2b2b, false),
    ("lens_red", 0xff3b30, true),
    ("lens_green", 0x34c759, true),
    ("lens_blue", 0x0a84ff, true),
    ("lens_yellow", 0xffd60a, true),
    ("lens_orange", 0xff9f0a, true),
    ("lens_white", 0xf5f5f0, true),
];

/// Whether instances of this class go to the translucent batch.
pub fn translucent(class: u8) -> bool {
    PALETTE.get(class as usize).is_some_and(|p| p.2)
}

/// rgba 0..1 of a class (class 0 is [0, 0, 0, 0]).
pub fn rgba(class: u8) -> [f64; 4] {
    let Some(&(_, hex, tr)) = PALETTE.get(class as usize) else {
        return [0.0; 4];
    };
    if class == INSTANCE {
        return [0.0; 4];
    }
    let c = |s: u32| ((hex >> s) & 0xff) as f64 / 255.0;
    [c(16), c(8), c(0), if tr { LENS_ALPHA } else { 1.0 }]
}

/// The lens class of an LED by the first colour word found (whole token, case-insensitive) in the value,
/// else the footprint name, else the model stem; `LED_LENS` when none.
pub fn led_class(texts: &[&str]) -> u8 {
    const WORDS: [(&str, u8); 11] = [
        ("red", LENS_RED),
        ("green", LENS_GREEN),
        ("grn", LENS_GREEN),
        ("blue", LENS_BLUE),
        ("blu", LENS_BLUE),
        ("yellow", LENS_YELLOW),
        ("yel", LENS_YELLOW),
        ("orange", LENS_ORANGE),
        ("amber", LENS_ORANGE),
        ("white", LENS_WHITE),
        ("wht", LENS_WHITE),
    ];
    for t in texts {
        for tok in t.split(|c: char| !c.is_ascii_alphanumeric()) {
            if let Some((_, c)) = WORDS.iter().find(|(w, _)| tok.eq_ignore_ascii_case(w)) {
                return *c;
            }
        }
    }
    LED_LENS
}
