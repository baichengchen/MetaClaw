use metaclaw_harp::Layout;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct YeeView {
    pub layout: *const Layout,
    pub widths: *const f64,
    pub sh: *const f64,
    pub ie: *const f64,
    pub ca: *const f64,
    pub cb: *const f64,
    pub profiles: *const f64,
    pub pec: *const u8,
    pub e: *mut f64,
    pub h: *mut f64,
    pub he: *mut f64,
    pub hh: *mut f64,
    pub dt: f64,
}
