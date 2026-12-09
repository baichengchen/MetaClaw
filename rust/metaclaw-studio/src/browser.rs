//! Browser effects only. The numerical solver stays behind the existing paired API.
use crate::{
    model::{self, Result, Workspace},
    view,
};
use serde_json::{Value, json};
use std::{cell::RefCell, rc::Rc};
use wasm_bindgen::{JsCast, prelude::*};
use wasm_bindgen_futures::{JsFuture, spawn_local};
use web_sys::{
    Element, HtmlInputElement, HtmlSelectElement, HtmlTextAreaElement, Request, RequestInit,
    Response,
};
#[path = "rfic60_browser.rs"]
mod rfic60_browser;
#[path = "amplifier_browser.rs"]
mod amplifier_browser;
#[path = "amplifier_remote.rs"]
mod amplifier_remote;
#[path = "array_browser.rs"]
mod array_browser;
#[path = "array_remote.rs"]
mod array_remote;
#[path = "discovery_browser.rs"]
mod discovery_browser;
#[path = "hemisphere_browser.rs"]
mod hemisphere_remote;
#[path = "runtime_http.rs"]
mod runtime_http;
#[path = "procedural_browser.rs"]
mod procedural_remote;
#[path = "preset_browser.rs"]
mod preset_browser;
#[path = "preset_storage.rs"]
mod preset_storage;
#[path = "dashboard_browser.rs"]
mod dashboard_browser;
#[path = "dashboard_circuits_browser.rs"]
mod dashboard_circuits_browser;
#[path = "learning_browser.rs"]
mod learning_browser;
#[path = "learning_tools_browser.rs"]
mod learning_tools_browser;
#[path = "unit_cell_browser.rs"]
mod unit_cell_browser;
#[path = "flexible_browser.rs"]
mod flexible_browser;
#[path = "filter_studio_browser.rs"]
mod filter_studio_browser;
#[path = "closed_form_browser.rs"]
mod closed_form_browser;
#[path = "circuit_t1_browser.rs"]
mod circuit_t1_browser;
#[path = "prepared_family_browser.rs"]
mod prepared_family_browser;
#[path = "prepared_family_setup_browser.rs"]
mod prepared_family_setup_browser;

struct App {
    root: Element,
    workspace: Workspace,
    presets: crate::antenna_presets::Session,
    preset_store: Rc<RefCell<preset_storage::Store>>,
    custom_slot: crate::antenna_presets::Slot,
    custom_restore_blocked: bool,
    preset_restore_blocked: bool,
    busy: bool,
    message: String,
    error: bool,
    readiness: Option<Value>,
    ready_request: Option<Value>,
    catalog: Option<Value>,
    section: String,
    document: String,
    restore_blocked: bool,
    field_view: Option<Value>,
    field_region: String,
    property_drafts: crate::properties::Drafts,
    object_undo: Option<(Value, Value, Option<String>)>,
    page: String,
    lens: crate::metasurface::Session,
    hemisphere_document: String,
    procedural_document: String,
    procedural_capability: Option<(Connection, Value)>,
    lens_restore_blocked: bool,
    lens_loaded: bool,
    lens_saved: Option<String>,
    lens_save_requested: bool,
    lens_save_active: bool,
    lens_storage_error: Option<String>,
    lens_export_url: Option<String>,
    lens_export_name: String,
    lens_export_page: String,
    rfic: crate::rfic::Session,
    rfic_document: String,
    rfic_store: Stored,
    amplifier: crate::amplifier::Session,
    amplifier_document: String,
    amplifier_store: Stored,
    amplifier_busy: bool,
    amplifier_capability: Option<(Connection, Value, Value)>,
    amplifier_jobs: Vec<Value>,
    array: crate::array4x4::Session,
    array_document: String,
    array_store: Stored,
    array_busy: bool,
    array_capability: Option<(Connection, Value)>,
    hemisphere_busy: bool,
    hemisphere_capability: Option<(Connection, Value)>,
    hemisphere_jobs: Vec<Value>,
    procedural_busy: bool,
    discovery_run: Option<crate::discovery_state::Saved>,
    discovery_capability: Option<(Connection, Value)>,
    dashboard_status: Value,
    dashboard_jobs: Value,
    dashboard_inventory: Value,
    dashboard_result: Option<Value>,
    dashboard_connections: Value,
    dashboard_editing_connection: Option<String>,
    dashboard_circuits:crate::dashboard_circuits::State,
    learning:crate::learning::workspace::State,
    learning_store:Stored,
    learning_document:String,
    tools:crate::learning_tools::State,
    tools_store:Stored,
    unit:crate::unit_cell::Session,
    unit_store:Stored,
    unit_busy:bool,
    unit_document:String,
    flexible:crate::flexible::Session,
    flexible_store:Stored,
    flexible_records:[Stored;2],
    flexible_document:String,
    flexible_busy:bool,
    filter:crate::filter_studio::Session,
    filter_store:Stored,
    filter_document:String,
    filter_busy:bool,
    closed_form:Value,
    closed_calculator:crate::closed_form::calculator::Calculator,
    t1:crate::circuit_t1::Session,
    t1_store:Stored,
    t1_busy:bool,
    t1_capability:Option<(Connection,Value)>,
    t1_document:String,
    prepared:crate::prepared_family::Session,
    prepared_store:Stored,
    prepared_busy:bool,
    prepared_setup:crate::prepared_family_setup::State,
}
#[derive(Default)]
struct Stored {
    loaded: bool,
    saved: Option<String>,
    active: bool,
    requested: bool,
    blocked: bool,
    error: Option<String>,
}
type Shared = Rc<RefCell<App>>;
fn window() -> web_sys::Window {
    web_sys::window().expect("WASM runs in a browser window")
}
fn doc() -> web_sys::Document {
    window().document().expect("Browser document")
}
fn value(id: &str) -> String {
    let Some(e) = doc().get_element_by_id(id) else {
        return String::new();
    };
    if let Some(t) = e.dyn_ref::<HtmlTextAreaElement>() {
        t.value()
    } else if let Some(t) = e.dyn_ref::<HtmlInputElement>() {
        t.value()
    } else if let Some(t) = e.dyn_ref::<HtmlSelectElement>() {
        t.value()
    } else {
        String::new()
    }
}
fn runtime_hint() -> Option<String> {
    let url = web_sys::Url::new(&window().location().href().ok()?).ok()?;
    crate::shell::loopback_hint(&url.search_params().get("runtime")?)
}
fn source_captured_at() -> Option<String> {
    doc().query_selector("meta[name=\"metahz-source-captured-at\"]")
        .ok().flatten()?.get_attribute("content")
}
impl App {
    fn render(&self) {
        let hint = runtime_hint();
        let content = if self.page == "home" {
            crate::shell::home(hint.as_deref())
        } else if self.page == "dashboard" {
            let address=dashboard_browser::initial_address();
            crate::dashboard::render_with_address(&self.dashboard_status,&self.dashboard_jobs,if self.error {Some(&self.message)} else {None},Some(&address))
        } else if self.page == "learning" {
            learning_browser::render(self)
        } else if crate::learning_tools::path_for_page(&self.page).is_some() {
            crate::learning_tools::render(&self.tools,&self.page)
        } else if self.page=="unit-cell" {
            unit_cell_browser::render(self)
        } else if self.page=="flexible" {
            flexible_browser::render(self)
        } else if self.page=="prepared-family" {
            format!("{}{}",prepared_family_browser::render(self),crate::prepared_family_setup::render(&self.prepared_setup,self.busy||self.prepared_busy))
        } else if self.page=="filter" {
            filter_studio_browser::render(self)
        } else if self.page == "closed-form" {
            format!("{}{}",crate::closed_form::render(&self.closed_form), self.closed_calculator.render())
        } else if self.page == "circuit-t1" {
            circuit_t1_browser::render(self)
        } else if self.page == "rfic60" {
            crate::rfic60::view::render(&self.message, self.error)
        } else if self.page == "amplifier" {
            crate::amplifier::view::render(
                &self.amplifier,
                &self.amplifier_document,
                self.amplifier_store
                    .error
                    .as_deref()
                    .unwrap_or(&self.message),
                self.error || self.amplifier_store.error.is_some(),
                self.amplifier_store.blocked || !self.amplifier_store.loaded || self.amplifier_busy,
            )
        } else if self.page == "array" {
            crate::array4x4::view::render(
                &self.array,
                &self.array_document,
                self.array_store.error.as_deref().unwrap_or(&self.message),
                self.error || self.array_store.error.is_some(),
                self.array_store.blocked || !self.array_store.loaded || self.array_busy,
            )
        } else if self.page == "rfic" {
            crate::rfic::view::render(
                &self.rfic,
                &self.rfic_document,
                self.rfic_store.error.as_deref().unwrap_or(&self.message),
                self.error || self.rfic_store.error.is_some(),
                self.rfic_store.blocked || !self.rfic_store.loaded,
            )
        } else if self.page == "procedural" {
            crate::procedural::render(&self.lens.procedural,&self.procedural_document,
                self.lens_storage_error.as_deref().unwrap_or(&self.message),self.error || self.lens_storage_error.is_some(),
                self.procedural_capability.as_ref().is_some_and(|(c,v)|current(c).is_ok()&&crate::procedural::capability(v).is_ok()),
                self.procedural_capability.as_ref().is_some_and(|(c,v)|current(c).is_ok()&&crate::procedural::search_capability(v).is_ok()),
                self.procedural_busy||self.hemisphere_busy||self.lens_save_active||!self.lens_loaded||self.lens_restore_blocked)
        } else if self.page == "hemisphere" {
            crate::hemisphere::render(
                &self.lens.hemisphere,
                &self.hemisphere_document,
                self.lens_storage_error.as_deref().unwrap_or(&self.message),
                self.error || self.lens_storage_error.is_some(),
            )
        } else {
            view::render(view::View {
                workspace: &self.workspace,
                busy: self.busy || discovery_browser::locked(self),
                message: &self.message,
                error: self.error,
                readiness: self.readiness.as_ref(),
                catalog: self.catalog.as_ref(),
                object_section: &self.section,
                document: &self.document,
                restore_blocked: self.restore_blocked,
                field_view: self.field_view.as_ref(),
                field_region: &self.field_region,
                property_drafts: Some(&self.property_drafts),
            })
        };
        let _ = self.root.set_attribute("data-studio-page", &self.page);
        let content = if self.page == "dashboard" {
            format!("<div class=\"suite-dashboard-page\">{content}</div>")
        } else { content };
        self.root.set_inner_html(&format!("{}{content}",crate::shell::header(&self.page,hint.as_deref())));
        if self.page=="dashboard" {
            let dashboard=self.root.query_selector(".suite-dashboard-page").ok().flatten().unwrap_or_else(||self.root.clone());
            let _=dashboard.insert_adjacent_html("beforeend",&crate::dashboard_circuits::render(&self.dashboard_circuits,self.busy));
            let _=dashboard.insert_adjacent_html("beforeend",&crate::dashboard::profiles::render(&self.dashboard_status["profiles"],&self.dashboard_connections));
            let _ = dashboard.insert_adjacent_html("beforeend", &crate::dashboard::connections::render(&self.dashboard_connections,self.dashboard_editing_connection.as_deref()));
            if let Some(e)=doc().get_element_by_id("dashboard-models") {
                e.set_outer_html(&crate::dashboard::models(&self.dashboard_status["models"],&self.dashboard_inventory));
            }
            if let Some(result)=&self.dashboard_result {
                let _=dashboard.insert_adjacent_html("beforeend",&format!("<section class=\"saved-result\"><h2>Recorded owner response</h2><p>No new solve was requested.</p><pre>{}</pre></section>",view::escape(&view::pretty(result))));
            }
        }
        if let Some(nav)=crate::shell::family_nav(&self.page)
            && let Ok(Some(header))=self.root.query_selector(".suite-nav") {
            let _=header.insert_adjacent_html("afterend",&nav);
        }
        if let Some(banner)=crate::shell::banner_title(&self.page)
            && let Ok(Some(header))=self.root.query_selector("header.titlebar")
            && let Ok(Some(brand))=header.query_selector(".brand") {
            let _=header.set_attribute("class","titlebar suite-page-banner");
            let _=brand.set_attribute("class","brand suite-page-heading");
            brand.set_inner_html(&banner);
        }
        // Attribute name retained for procedural-runtime-browser.mjs; it reports the radome request.
        let _ = self.root.set_attribute(
            "data-planar-busy",
            if self.procedural_busy { "true" } else { "false" },
        );
        amplifier_remote::render(self);
        if self.page == "antenna" {
            preset_browser::render(self);
        }
        if self.page == "array" {
            array_remote::render(self);
        }
        if let Some(nav)=crate::shell::rfic_nav(&self.page)
            && let Ok(Some(header))=self.root.query_selector("header.titlebar") {
            let _=header.insert_adjacent_html("afterend",&nav);
        }
        let _ = self.root.set_attribute(
            "data-amplifier-loaded",
            if self.amplifier_store.loaded {
                "true"
            } else {
                "false"
            },
        );
        let _ = self.root.set_attribute(
            "data-amplifier-saving",
            if self.amplifier_store.active {
                "true"
            } else {
                "false"
            },
        );
        let _ = self.root.set_attribute(
            "data-array-loaded",
            if self.array_store.loaded {
                "true"
            } else {
                "false"
            },
        );
        let _ = self.root.set_attribute(
            "data-array-saving",
            if self.array_store.active {
                "true"
            } else {
                "false"
            },
        );
        let _ = self.root.set_attribute(
            "data-hemisphere-busy",
            if self.hemisphere_busy {
                "true"
            } else {
                "false"
            },
        );
        if self.page == "hemisphere"
            && let Ok(Some(sidebar)) = self.root.query_selector("aside.properties")
        {
            let ready = self
                .hemisphere_capability
                .as_ref()
                .is_some_and(|(connection, caps)| {
                    current(connection).is_ok()
                        && crate::hemisphere_jobs::submission_capability(caps).is_ok()
                });
            let controls = crate::hemisphere_jobs::controls(
                &self.lens.hemisphere,
                ready,
                self.hemisphere_busy,
                &self.hemisphere_jobs,
            );
            let _ = sidebar.insert_adjacent_html("beforeend", &controls);
        }
        if self.page == self.lens_export_page
            && let Some(url) = &self.lens_export_url
            && let Ok(link) = doc().create_element("a")
        {
            let container=self.root.query_selector(".document>div").ok().flatten().unwrap_or_else(||self.root.clone());
            let _ = link.set_attribute("id", "lens-download");
            let _ = link.set_attribute("href", url);
            let _ = link.set_attribute("download", &self.lens_export_name);
            link.set_text_content(Some(&format!("Download {}", self.lens_export_name)));
            let _ = container.append_child(&link);
        }
        let _ = self.root.set_attribute(
            "data-lens-loaded",
            if self.lens_loaded { "true" } else { "false" },
        );
        let _ = self.root.set_attribute(
            "data-rfic-loaded",
            if self.rfic_store.loaded {
                "true"
            } else {
                "false"
            },
        );
        let _ = self.root.set_attribute(
            "data-rfic-saving",
            if self.rfic_store.active {
                "true"
            } else {
                "false"
            },
        );
        let _ = self.root.set_attribute(
            "data-lens-saving",
            if self.lens_save_active {
                "true"
            } else {
                "false"
            },
        );
        let _ = self.root.insert_adjacent_html("beforeend",&crate::shell::footer(source_captured_at().as_deref()));
    }
    fn prepare_download(&mut self, text: &str, name: &str) -> Result<()> {
        let parts: JsValue = vec![JsValue::from_str(text)].into();
        let blob = web_sys::Blob::new_with_str_sequence(&parts)
            .map_err(|_| "Portable download allocation failed; workspace retained")?;
        let url = web_sys::Url::create_object_url_with_blob(&blob)
            .map_err(|_| "Portable download URL unavailable; workspace retained")?;
        if let Some(previous) = self.lens_export_url.replace(url) {
            let _ = web_sys::Url::revoke_object_url(&previous);
        }
        self.lens_export_name = name.into();
        self.lens_export_page = self.page.clone();
        Ok(())
    }
    fn persist(&self) -> Result<()> {
        if self.restore_blocked {
            return Err("Invalid saved state retained; explicitly discard or recover first".into());
        }
        if crate::antenna_presets::named(&self.presets.selected) {
            return preset_browser::persist(self);
        }
        window()
            .local_storage()
            .map_err(|_| "Browser storage unavailable")?
            .ok_or("Browser storage unavailable")?
            .set_item(model::STORAGE_KEY, &self.workspace.persist()?)
            .map_err(|_| {
                "Browser storage full or denied; copy the workspace document to preserve it".into()
            })
    }
    fn changed(&mut self) {
        self.field_view = None;
        self.readiness = None;
        self.ready_request = None;
        let discovery = self.property_drafts.remove("__preset__").map(|draft| {
            draft
                .into_iter()
                .filter(|(key, _)| crate::discovery::defaults().contains_key(key))
                .collect::<std::collections::BTreeMap<_, _>>()
        });
        self.property_drafts.clear();
        if self.presets.selected == crate::antenna_presets::METAMATERIAL
            && let Some(draft) = discovery.filter(|d| !d.is_empty())
        {
            self.property_drafts.insert("__preset__".into(), draft);
        }
    }
}

/// Shared presentation for retained static pages. No application state,
/// storage, pairing, worker or solver handler is initialized here.
#[wasm_bindgen]
pub fn mount_shell(header_id: &str, footer_id: &str, path: &str) -> std::result::Result<(), JsValue> {
    if !crate::deployment::admitted_origin(&window().location().protocol()?, &window().location().hostname()?) {
        return Err(JsValue::from_str("Open MetaHz on its public site or local runtime"));
    }
    let page = crate::shell::page_for_shell_path(path);
    let header = doc().get_element_by_id(header_id).ok_or_else(||JsValue::from_str("Shared header host absent"))?;
    let footer = doc().get_element_by_id(footer_id).ok_or_else(||JsValue::from_str("Shared footer host absent"))?;
    header.set_inner_html(&crate::shell::header(page,runtime_hint().as_deref()));
    footer.set_inner_html(&crate::shell::footer(source_captured_at().as_deref()));
    header.set_attribute("data-shared-shell",page)?;
    footer.set_attribute("data-shared-shell",page)?;
    Ok(())
}

#[wasm_bindgen]
pub fn mount(element_id: &str) -> std::result::Result<(), JsValue> {
    let hostname = window().location().hostname()?;
    if !crate::deployment::admitted_origin(&window().location().protocol()?, &hostname) {
        return Err(JsValue::from_str("Open MetaHz Studio on metahz.ai or through your local runtime"));
    }
    let root = doc()
        .get_element_by_id(element_id)
        .ok_or_else(|| JsValue::from_str("Mount element absent"))?;
    if root.get_attribute("data-rust-mounted").is_some() {
        return Err(JsValue::from_str("Studio already mounted"));
    }
    root.set_attribute("data-rust-mounted", "true")?;
    let mut workspace = Workspace::default();
    let mut document = view::pretty(&workspace.scene);
    let mut restore_blocked = false;
    let mut message="Unsolved authoring model. Connect using this tab's existing paired runtime; no solve runs on page load.".to_string();
    match preset_storage::legacy_value(model::STORAGE_KEY) {
        Ok(Some(saved)) => {
            match Workspace::restore(&saved) {
                Ok(s) => {
                    workspace = s;
                    document = view::pretty(&workspace.scene);
                    message = "Saved workspace reopened. No solve or polling was started. Refresh an owned active job explicitly.".into();
                }
                Err(error) => { restore_blocked = true; document = saved; message = format!("Saved workspace refused: {error}"); }
            }
        }
        Ok(None) => {}
        Err(error) => { restore_blocked = true; message = format!("Custom workspace storage unavailable: {error}. Existing data retained."); }
    }
    let section = crate::properties::selected_section(&workspace).into();
    let mut custom_slot = crate::antenna_presets::Slot::from_workspace(workspace.clone());
    custom_slot.document = document.clone();
    let custom_restore_blocked = restore_blocked;
    let preset_restore_blocked = false;
    let presets = crate::antenna_presets::Session::default();
    let property_drafts = crate::properties::Drafts::default();
    let discovery_run = None;
    let mut page = "antenna".to_string();
    let mut lens = crate::metasurface::Session::default();
    let mut lens_restore_blocked = false;
    if let Ok(Some(saved)) = preset_storage::legacy_value("metaclaw.rust-studio.page.v1") {
        if saved == "lens" {
            // The general lens page was retired (TEST-016); its saved selection opens the hemisphere.
            page = "hemisphere".into();
        } else if ["hemisphere", "procedural", "rfic", "array", "amplifier", "rfic60"].contains(&saved.as_str()) {
            page = saved;
        }
    }
    match preset_storage::legacy_value(crate::metasurface::STORAGE_KEY) {
        Ok(Some(saved)) => match crate::metasurface::Session::restore(&saved) {
            Ok(restored) => { lens = restored; }
            Err(error) => {
                lens_restore_blocked = true;
                if ["hemisphere", "procedural"].contains(&page.as_str()) {
                    message = format!("Saved lens workspace refused: {error}");
                }
            }
        },
        Ok(None) => {},
        Err(error) => {
            lens_restore_blocked = true;
            if ["hemisphere", "procedural"].contains(&page.as_str()) {
                message = format!("Legacy lens storage unavailable: {error}. Existing data retained.");
            }
        }
    }
    if let Ok(path)=window().location().pathname()
        && let Some(route)=crate::deployment::page_for_path(&path) {
        page=route.into();
    }
    message=crate::shell::initial_notice(&page,&message,restore_blocked || lens_restore_blocked).into();
    let app = Rc::new(RefCell::new(App {
        root: root.clone(),
        workspace,
        presets,
        preset_store: Rc::new(RefCell::new(preset_storage::Store::default())),
        custom_slot,
        custom_restore_blocked,
        preset_restore_blocked,
        busy: false,
        message,
        error: if ["hemisphere", "procedural"].contains(&page.as_str()) {
            lens_restore_blocked
        } else {
            restore_blocked
        },
        readiness: None,
        ready_request: None,
        catalog: None,
        section,
        document,
        restore_blocked,
        field_view: None,
        field_region: "air_near".into(),
        property_drafts,
        object_undo: None,
        page,
        dashboard_status: Value::Null,
        dashboard_jobs: Value::Null,
        dashboard_inventory: Value::Null,
        dashboard_result: None,
        dashboard_connections: Value::Null,
        dashboard_editing_connection: None,
        dashboard_circuits:Default::default(),
        learning:crate::learning::workspace::State::default(),
        learning_store:Stored::default(),
        learning_document:String::new(),
        tools:crate::learning_tools::State::default(),
        tools_store:Stored::default(),
        unit:crate::unit_cell::Session::default(),
        unit_store:Stored::default(),
        unit_busy:false,
        unit_document:String::new(),
        flexible:crate::flexible::Session::default(),
        flexible_store:Stored::default(),
        flexible_records:Default::default(),
        flexible_document:String::new(),
        flexible_busy:false,
        filter:crate::filter_studio::Session::default(),
        filter_store:Stored::default(),
        filter_document:String::new(),
        filter_busy:false,
        closed_form:closed_form_browser::initial(),
        closed_calculator:crate::closed_form::calculator::Calculator::default(),
        t1:crate::circuit_t1::Session::default(),
        t1_store:Stored::default(),
        t1_busy:false,
        t1_capability:None,
        t1_document:String::new(),
        prepared:crate::prepared_family::Session::default(),
        prepared_store:Stored::default(),
        prepared_busy:false,
        prepared_setup:Default::default(),
        lens,
        hemisphere_document: String::new(),
        procedural_document: String::new(),
        procedural_capability: None,
        lens_restore_blocked,
        lens_loaded: false,
        lens_saved: None,
        lens_save_requested: false,
        lens_save_active: false,
        lens_storage_error: None,
        lens_export_url: None,
        lens_export_name: String::new(),
        lens_export_page: String::new(),
        rfic: crate::rfic::Session::default(),
        rfic_document: String::new(),
        rfic_store: Stored::default(),
        amplifier: crate::amplifier::Session::default(),
        amplifier_document: String::new(),
        amplifier_store: Stored::default(),
        amplifier_busy: false,
        amplifier_capability: None,
        amplifier_jobs: vec![],
        array: crate::array4x4::Session::default(),
        array_document: String::new(),
        array_store: Stored::default(),
        array_busy: false,
        array_capability: None,
        hemisphere_busy: false,
        hemisphere_capability: None,
        hemisphere_jobs: vec![],
        procedural_busy: false,
        discovery_run,
        discovery_capability: None,
    }));
    let handler = Closure::<dyn FnMut(web_sys::Event)>::new({
        let app = app.clone();
        move |event: web_sys::Event| {
            let Some(target) = event.target().and_then(|t| t.dyn_into::<Element>().ok()) else {
                return;
            };
            let Ok(Some(button)) = target.closest("[data-action]") else {
                return;
            };
            if event.type_() == "keydown"
                && (button.tag_name() != "g"
                    || ![
                        Some("rfic-select"),
                        Some("array-select"),
                        Some("amplifier-select"),
                    ]
                    .contains(&button.get_attribute("data-action").as_deref())
                    || event
                        .dyn_ref::<web_sys::KeyboardEvent>()
                        .is_none_or(|key| !["Enter", " "].contains(&key.key().as_str())))
            {
                return;
            }
            if button.has_attribute("disabled") {
                return;
            }
            if ["INPUT", "SELECT", "TEXTAREA"].contains(&button.tag_name().as_str()) {
                return;
            }
            event.prevent_default();
            let action = button.get_attribute("data-action").unwrap_or_default();
            let result = handle(app.clone(), &action, &button);
            if let Err(error) = result {
                let mut a = app.borrow_mut();
                a.error = true;
                a.message = error;
                a.render();
            }
        }
    });
    root.add_event_listener_with_callback("click", handler.as_ref().unchecked_ref())?;
    root.add_event_listener_with_callback("keydown", handler.as_ref().unchecked_ref())?;
    // One delegated handler per mount, retained for the mount's page lifetime.
    handler.forget();
    let inputs = Closure::<dyn FnMut(web_sys::Event)>::new({
        let app = app.clone();
        move |event: web_sys::Event| {
            let Some(target) = event.target().and_then(|t| t.dyn_into::<Element>().ok()) else {
                return;
            };
            if learning_browser::edit(&app,&target,&event.type_()) {return;}
            if learning_tools_browser::edit(&app,&target,&event.type_()) {return;}
            if target.has_attribute("data-circuit-field") {
                let text=target.dyn_ref::<HtmlInputElement>().map(HtmlInputElement::value)
                    .or_else(||target.dyn_ref::<HtmlSelectElement>().map(HtmlSelectElement::value)).unwrap_or_default();
                if let Err(error)=dashboard_circuits_browser::input(app.clone(),&target,text) {let mut a=app.borrow_mut();a.error=true;a.message=error;a.render();}
                return;
            }
            if target.has_attribute("data-filter-input") {
                let text=target.dyn_ref::<HtmlInputElement>().map(HtmlInputElement::value)
                    .or_else(||target.dyn_ref::<HtmlSelectElement>().map(HtmlSelectElement::value))
                    .or_else(||target.dyn_ref::<HtmlTextAreaElement>().map(HtmlTextAreaElement::value)).unwrap_or_default();
                if let Err(error)=filter_studio_browser::input(app.clone(),&target,text) {let mut a=app.borrow_mut();a.error=true;a.message=error;a.render();}
                return;
            }
            if target.has_attribute("data-family-setup") {
                let text=target.dyn_ref::<HtmlTextAreaElement>().map(HtmlTextAreaElement::value).unwrap_or_default();
                if let Err(error)=prepared_family_setup_browser::input(app.clone(),text) {let mut a=app.borrow_mut();a.error=true;a.message=error;a.render();}
                return;
            }
            if let Some(key)=target.get_attribute("data-family-input") {
                if event.type_()=="change" {
                    let text=target.dyn_ref::<HtmlInputElement>().map(HtmlInputElement::value)
                        .or_else(||target.dyn_ref::<HtmlSelectElement>().map(HtmlSelectElement::value)).unwrap_or_default();
                    if let Err(error)=prepared_family_browser::input(app.clone(),&key,text) {let mut a=app.borrow_mut();a.error=true;a.message=error;a.render();}
                }
                return;
            }
            if target.has_attribute("data-flexible-input") {
                let text=target.dyn_ref::<HtmlInputElement>().map(HtmlInputElement::value)
                    .or_else(||target.dyn_ref::<HtmlSelectElement>().map(HtmlSelectElement::value))
                    .or_else(||target.dyn_ref::<HtmlTextAreaElement>().map(HtmlTextAreaElement::value)).unwrap_or_default();
                if let Err(error)=flexible_browser::input(app.clone(),&target,text) {let mut a=app.borrow_mut();a.error=true;a.message=error;a.render();}
                return;
            }
            if target.has_attribute("data-discovery-candidate") {
                if event.type_()=="change" {
                    let selected=target.dyn_ref::<HtmlSelectElement>().map(HtmlSelectElement::value).unwrap_or_default();
                    if let Err(error)=discovery_browser::select(app.clone(),Some(&selected)) {let mut a=app.borrow_mut();a.error=true;a.message=error;a.render();}
                }
                return;
            }
            if target.has_attribute("data-unit-property") || target.has_attribute("data-unit-document") {
                let text=target.dyn_ref::<HtmlInputElement>().map(HtmlInputElement::value)
                    .or_else(||target.dyn_ref::<HtmlSelectElement>().map(HtmlSelectElement::value))
                    .or_else(||target.dyn_ref::<HtmlTextAreaElement>().map(HtmlTextAreaElement::value)).unwrap_or_default();
                if let Err(error)=unit_cell_browser::input(app.clone(),&target,text) {let mut a=app.borrow_mut();a.error=true;a.message=error;a.render();}
                return;
            }
            if closed_form_browser::edit(&app,&target,&event.type_()) {return;}
            if target.has_attribute("data-t1-input") {
                let text=target.id();
                if let Err(error)=circuit_t1_browser::input(app.clone(),&target,value(&text)) {
                    let mut a=app.borrow_mut();a.error=true;a.message=error;a.render();
                }
                return;
            }
            let property = target.get_attribute("data-property");
            let object_field = target.get_attribute("data-object-field");
            let port_field = target.get_attribute("data-port-field");
            let preset_field = target.get_attribute("data-preset-field");
            let hemisphere_document = target.has_attribute("data-hemi-document");
            let hemisphere_property = target.get_attribute("data-hemi-property");
            let procedural_document = target.has_attribute("data-cap-document");
            let procedural_property = target.get_attribute("data-cap-property");
            let rfic_document = target.has_attribute("data-rfic-document");
            let rfic_property = target.get_attribute("data-rfic-property");
            let amplifier_document = target.has_attribute("data-amplifier-document");
            let amplifier_property = target.get_attribute("data-amplifier-property");
            let array_document = target.has_attribute("data-array-document");
            let array_property = target.get_attribute("data-array-property");
            if property.is_none()
                && object_field.is_none()
                && port_field.is_none()
                && preset_field.is_none()
                && !hemisphere_document
                && hemisphere_property.is_none()
                && !procedural_document
                && procedural_property.is_none()
                && !rfic_document
                && rfic_property.is_none()
                && !amplifier_document
                && amplifier_property.is_none()
                && !array_document
                && array_property.is_none()
            {
                return;
            }
            if target.has_attribute("readonly") {
                return;
            }
            let text = if let Some(t) = target.dyn_ref::<HtmlInputElement>() {
                t.value()
            } else if let Some(t) = target.dyn_ref::<HtmlSelectElement>() {
                t.value()
            } else if let Some(t) = target.dyn_ref::<HtmlTextAreaElement>() {
                t.value()
            } else {
                return;
            };
            let mut a = app.borrow_mut();
            if a.page == "antenna" && discovery_browser::locked(&a) {
                return;
            }
            if amplifier_document {
                a.amplifier_document = text;
                return;
            }
            if let Some(key) = amplifier_property {
                if !a.amplifier_store.loaded
                    || a.amplifier_store.blocked
                    || a.amplifier.runtime_locked()
                    || a.amplifier_busy
                    || a.amplifier.remote.displaying_result
                    || a.amplifier.pane == "candidate"
                {
                    return;
                }
                a.amplifier.pending.insert(key, text);
                drop(a);
                amplifier_browser::save(app.clone());
                return;
            }
            if array_document {
                a.array_document = text;
                return;
            }
            if let Some(key) = array_property {
                if !a.array_store.loaded
                    || a.array_store.blocked
                    || a.array_busy
                    || a.array.work().submission.is_some()
                {
                    return;
                }
                a.array.work_mut().record_input(key, text);
                drop(a);
                array_browser::save(app.clone());
                return;
            }
            if (a.hemisphere_busy || a.procedural_busy)
                && (hemisphere_property.is_some()
                    || procedural_property.is_some()
                    || procedural_document
                    || hemisphere_document)
            {
                return;
            }
            if rfic_document {
                a.rfic_document = text;
                return;
            }
            if let Some(path) = rfic_property {
                if !a.rfic_store.loaded || a.rfic_store.blocked {
                    return;
                }
                a.rfic.pending.insert(path, text);
                drop(a);
                queue_rfic_save(app.clone());
                return;
            }
            if hemisphere_document {
                a.hemisphere_document = text;
                return;
            }
            if procedural_document { a.procedural_document=text; return; }
            if let Some(path)=procedural_property {
                if !a.lens_loaded||a.lens_restore_blocked||a.lens.procedural.workspace.view=="result"||a.lens.procedural.editable().is_err(){return;}
                a.lens.procedural.pending.insert(path,text);
                drop(a);queue_lens_save(app.clone());return;
            }
            if let Some(path) = hemisphere_property {
                if !a.lens_loaded
                    || a.lens_restore_blocked
                    || a.lens.hemisphere.pane == "results"
                    || a.lens.hemisphere.editable().is_err()
                {
                    return;
                }
                a.lens.hemisphere.pending.insert(path, text);
                drop(a);
                queue_lens_save(app.clone());
                return;
            }
            if a.busy || a.restore_blocked || preset_storage::require_loaded(&a).is_err() || a.workspace.editable().is_err() {
                return;
            }
            if let Some(field) = preset_field {
                a.property_drafts
                    .entry("__preset__".into())
                    .or_default()
                    .insert(field, text);
                preset_browser::save_input(&mut a);
                return;
            }
            if let Some(field) = port_field {
                a.property_drafts
                    .entry(crate::ports::DRAFT_KEY.into())
                    .or_default()
                    .insert(field, text);
                preset_browser::save_input(&mut a);
                return;
            }
            if let Some(field) = object_field {
                a.property_drafts
                    .entry("__objects__".into())
                    .or_default()
                    .insert(field, text);
                preset_browser::save_input(&mut a);
                return;
            }
            let Some(path) = property else {
                return;
            };
            let Some(id) = a.workspace.selected.as_deref() else {
                return;
            };
            let key = crate::properties::key(&a.section, id);
            a.property_drafts.entry(key).or_default().insert(path, text);
            preset_browser::save_input(&mut a);
        }
    });
    root.add_event_listener_with_callback("input", inputs.as_ref().unchecked_ref())?;
    root.add_event_listener_with_callback("change", inputs.as_ref().unchecked_ref())?;
    inputs.forget();
    app.borrow().render();
    preset_storage::load(app.clone())?;
    amplifier_browser::load(app.clone());
    array_browser::load(app.clone());
    circuit_t1_browser::load(app.clone());
    learning_tools_browser::load(app.clone());
    unit_cell_browser::load(app.clone());
    learning_browser::load(app.clone());
    flexible_browser::load(app.clone());
    filter_studio_browser::load(app.clone());
    prepared_family_browser::load(app.clone());
    spawn_local({
        let app = app.clone();
        async move {
            let saved = crate::browser_storage::read_for("rfic-physical").await;
            let mut a = app.borrow_mut();
            match saved {
                Ok(Some(raw)) => {
                    a.rfic_store.saved = Some(raw.clone());
                    match crate::rfic::Session::restore(&raw) {
                        Ok(session) => a.rfic = session,
                        Err(error) => {
                            a.rfic_document = raw;
                            a.rfic_store.blocked = true;
                            a.rfic_store.error = Some(format!(
                                "Saved RFIC workspace refused: {error}. Original data retained."
                            ));
                        }
                    }
                }
                Ok(None) => {}
                Err(error) => {
                    a.rfic_store.blocked = true;
                    a.rfic_store.error = Some(format!(
                        "RFIC storage unavailable: {error}. Original data retained."
                    ));
                }
            }
            a.rfic_store.loaded = true;
            let _ = a.root.set_attribute("data-rfic-loaded", "true");
            if a.page == "rfic" {
                a.render();
            }
        }
    });
    spawn_local({
        let app = app.clone();
        async move {
            let saved = crate::browser_storage::read().await;
            let mut a = app.borrow_mut();
            match saved {
                Ok(Some(raw)) => {
                    a.lens_saved = Some(raw.clone());
                    match crate::metasurface::Session::restore(&raw) {
                        Ok(session) => {
                            a.lens = session;
                            a.lens_restore_blocked = false;
                        }
                        Err(error) => {
                            a.lens_restore_blocked = true;
                            a.lens_storage_error = Some(format!(
                                "Saved lens workspace refused: {error}. Original data retained."
                            ));
                        }
                    }
                }
                Ok(None) => {}
                Err(error) => {
                    a.lens_restore_blocked = true;
                    a.lens_storage_error = Some(format!(
                        "Lens storage unavailable: {error}. No saved workspace was replaced."
                    ));
                }
            }
            a.lens_loaded = true;
            let _ = a.root.set_attribute("data-lens-loaded", "true");
            if ["hemisphere", "procedural"].contains(&a.page.as_str()) {
                a.render();
            }
        }
    });
    Ok(())
}

fn handle(app: Shared, action: &str, target: &Element) -> Result<()> {
    if action.starts_with("antenna-view-") { return crate::view::browser::handle(action, target); }
    if app.borrow().page == "antenna" && !action.starts_with("page-") {
        preset_storage::require_loaded(&app.borrow())?;
    }
    if action == "save" && crate::antenna_presets::named(&app.borrow().presets.selected) {
        app.borrow().persist()?;
        spawn_local(async move {
            let result = preset_storage::flush(&app).await;
            let mut a = app.borrow_mut();
            a.error = result.is_err();
            a.message = result.err().unwrap_or_else(|| "Complete named preset state saved in this browser origin. No native request was made.".into());
            a.render();
        });
        return Ok(());
    }
    if action.starts_with("prepared-setup-") {return prepared_family_setup_browser::start(app,action);}
    if action.starts_with("family-") {return prepared_family_browser::handle(app,action,target);}
    if ["evaluate","discovery-start","flexible-start","flexible-sweep-start","flexible-sweep-resume"].contains(&action)
        && (app.borrow().prepared_busy||app.borrow().prepared.locked()) {
        return Err("Resolve the prepared-family request before starting another antenna calculation".into());
    }
    if action.starts_with("flexible-") {return flexible_browser::start(app,action.to_owned());}
    if action.starts_with("filter-") {return filter_studio_browser::handle(app,&action,&target);}
    if action.starts_with("unit-cell-") {return unit_cell_browser::handle(app,action,target);}
    if action.starts_with("tools-") {return learning_tools_browser::handle(app,action,target);}
    if action=="closed-calculate" {let mut a=app.borrow_mut();a.closed_calculator.calculate();a.render();return Ok(());}
    if action=="closed-export-calculation" {
        let mut a=app.borrow_mut();let text=serde_json::to_string_pretty(a.closed_calculator.result.as_ref().ok_or("Calculate the current inputs first")?).map_err(|e|e.to_string())?;
        a.prepare_download(&text,"analytical-calculation.json")?;a.render();return Ok(());
    }
    if action.starts_with("learning-") {return learning_browser::handle(app,action,target);}
    if action.starts_with("closed-form-") {return closed_form_browser::handle(app,action,target);}
    if action.starts_with("t1-") {return circuit_t1_browser::handle(app,action,target);}
    if action=="discovery-follow" {return discovery_browser::select(app,None);}
    if action.starts_with("discovery-") {
        return discovery_browser::start(app, action);
    }
    if app.borrow().page == "antenna"
        && discovery_browser::locked(&app.borrow())
        && !action.starts_with("page-")
        && ![
            "preset-select",
            "preset-request",
            "preset-package-export",
            "preset-discovery-export",
            "model",
            "results",
            "coverage",
            "select",
            "field-region",
            "scene-field-frequency",
            "scene-field-export",
            "show-scene",
            "export",
            "save",
            "fields",
            "connect",
        ]
        .contains(&action)
    {
        return Err("Stop or reconcile the saved discovery before changing its input or starting other work".into());
    }
    if action == "refresh" && app.borrow().discovery_run.is_some() {
        return discovery_browser::start(app, "discovery-open");
    }
    if action.starts_with("preset-") {
        return preset_browser::handle(app, action, target);
    }
    if action.starts_with("rfic60-") {
        return rfic60_browser::handle(app, action);
    }
    if action.starts_with("dashboard-circuits-") {return dashboard_circuits_browser::start(app,action);}
    if action.starts_with("dashboard-") {
        return dashboard_browser::start(app,action,target);
    }
    if action.starts_with("page-") {
        let mut a = app.borrow_mut();
        if a.page == "antenna" {
            a.document = value("document");
        }
        a.page = match action {
            "page-dashboard" => "dashboard",
            "page-learning" => "learning",
            "page-closed-form" => "closed-form",
            "page-circuit-t1" => "circuit-t1",
            "page-hemisphere" => "hemisphere",
            "page-procedural" => "procedural",
            "page-antenna" => "antenna",
            "page-rfic" => "rfic",
            "page-array" => "array",
            "page-amplifier" => "amplifier",
            "page-rfic60" => "rfic60",
            _ => return Err("Unknown desktop workspace".into()),
        }
        .into();
        if let Some(storage) = window()
            .local_storage()
            .map_err(|_| "Browser storage unavailable")?
        {
            storage
                .set_item("metaclaw.rust-studio.page.v1", &a.page)
                .map_err(|_| "Workspace selection could not be saved")?;
        }
        a.error = false;
        a.message = "Workspace selected. Committed scenes, pending properties and recorded owners are retained; no solve requested.".into();
        a.render();
        return Ok(());
    }
    if action.starts_with("cap-") {
        return procedural_remote::start(app,action,target);
    }
    if action.starts_with("hemisphere-") {
        if [
            "hemisphere-connect",
            "hemisphere-evaluate",
            "hemisphere-reconcile",
            "hemisphere-refresh",
            "hemisphere-cancel",
            "hemisphere-list",
            "hemisphere-reopen",
            "hemisphere-artifact",
        ]
        .contains(&action)
        {
            return hemisphere_remote::start(app, action);
        }
        if app.borrow().hemisphere_busy || app.borrow().procedural_busy {
            return Err("Wait for the explicit hemisphere runtime request to finish".into());
        }
        return handle_hemisphere(app, action, target);
    }
    if action.starts_with("rfic-") {
        return handle_rfic(app, action, target);
    }
    if action.starts_with("amplifier-remote-") {
        return amplifier_remote::start(app, action, target);
    }
    if action.starts_with("amplifier-") {
        return amplifier_browser::handle(app, action, target);
    }
    if action.starts_with("array-remote-") {
        return array_remote::start(app, action);
    }
    if action.starts_with("array-") {
        return array_browser::handle(app, action, target);
    }
    if [
        "connect",
        "readiness",
        "evaluate",
        "refresh",
        "cancel",
        "recover",
        "close-profile",
        "fields",
        "open-saved-job",
    ]
    .contains(&action)
    {
        if app.borrow().busy {
            return Err("An explicit request is already pending".into());
        }
        let recovery_id = value(if action == "open-saved-job" {
            "saved-result-id"
        } else {
            "recover-id"
        });
        let action = action.to_string();
        spawn_local(async move {
            remote_action(app, &action, &recovery_id).await;
        });
        return Ok(());
    }
    let mut a = app.borrow_mut();
    a.document = value("document");
    a.error = false;
    match action {
        "cancel-port-draft" => {
            a.property_drafts.remove(crate::ports::DRAFT_KEY);
            a.message =
                "Replacement port draft discarded; the current port and source are unchanged."
                    .into();
        }
        "validate-port-replacement" | "replace-port" => {
            if a.busy || a.restore_blocked {
                return Err("Resolve the pending request or saved state first".into());
            }
            let draft = a
                .property_drafts
                .get(crate::ports::DRAFT_KEY)
                .cloned()
                .unwrap_or_default();
            let mut candidate = a.workspace.clone();
            crate::ports::replace_draft(&mut candidate, &draft)?;
            if action == "replace-port" {
                let before = a.workspace.scene.clone();
                let selected = a.workspace.selected.clone();
                a.workspace = candidate;
                a.object_undo = Some((before, a.workspace.scene.clone(), selected));
                a.section = "ports".into();
                a.changed();
                a.document = view::pretty(&a.workspace.scene);
                a.message = "Port replaced atomically with the chosen source assignment. Previous results are hidden and readiness must be checked again.".into();
            } else {
                a.message = "Replacement port and source pass complete local scene validation. The current model is unchanged; no solve requested.".into();
            }
        }
        "remove-source" => {
            if a.busy || a.restore_blocked {
                return Err("Resolve the pending request or saved state first".into());
            }
            let before = a.workspace.scene.clone();
            let selected = a.workspace.selected.clone();
            crate::ports::assign_source(&mut a.workspace, None)?;
            a.object_undo = Some((before, a.workspace.scene.clone(), selected));
            a.section = "excitations".into();
            a.changed();
            a.document = view::pretty(&a.workspace.scene);
            a.message = "Explicit source removed. The backend default source contract applies; excitation is not disabled. Previous results and readiness are invalidated.".into();
        }
        "cancel-object-draft" => {
            a.property_drafts.remove("__objects__");
            a.message = "Creation draft discarded; model unchanged.".into();
        }
        "reverse-port" => {
            if a.busy || a.restore_blocked {
                return Err("Resolve the pending request or saved state first".into());
            }
            let id = a.workspace.selected.clone().ok_or("Select a port")?;
            let before = a.workspace.scene.clone();
            let selected = a.workspace.selected.clone();
            crate::ports::reverse(&mut a.workspace, &id)?;
            a.object_undo = Some((before, a.workspace.scene.clone(), selected));
            a.changed();
            a.document = view::pretty(&a.workspace.scene);
            a.message = "Port terminals and voltage path reversed. Source amplitude and phase are unchanged. This is a new input and requires readiness again.".into();
        }
        "create-material" | "create-metal" | "create-dielectric" | "duplicate-object"
        | "delete-object" => {
            if a.busy || a.restore_blocked {
                return Err("Resolve the pending request or saved state first".into());
            }
            let before = a.workspace.scene.clone();
            let selected = a.workspace.selected.clone();
            let number = |id: &str| -> Result<f64> {
                value(id)
                    .parse::<f64>()
                    .ok()
                    .filter(|n| n.is_finite())
                    .ok_or_else(|| format!("Enter a finite value for {id}"))
            };
            let section = match action {
                "create-material" => {
                    let law = value("new-material-law");
                    let loss = number("new-material-loss")?;
                    let loss = match law.as_str() {
                        "conductivity" => json!({"kind":law,"sigma_s_m":loss}),
                        "loss_tangent" => json!({"kind":law,"tan_delta":loss}),
                        _ => return Err("Choose a supported material law".into()),
                    };
                    crate::objects::add(
                        &mut a.workspace,
                        "materials",
                        json!({"id":value("new-material-name"),"epsilon_r":number("new-material-er")?,"mu_r":number("new-material-mur")?,"loss":loss}),
                    )?;
                    "materials".to_string()
                }
                "create-metal" | "create-dielectric" => {
                    let mut b = [0.; 6];
                    for (i, v) in b.iter_mut().enumerate() {
                        *v = number(&format!("new-solid-b{i}"))?;
                    }
                    let metal = action == "create-metal";
                    let section = if metal { "conductors" } else { "dielectrics" };
                    crate::objects::add(
                        &mut a.workspace,
                        section,
                        crate::objects::solid(
                            &value("new-solid-name"),
                            &value("new-solid-material"),
                            b,
                            metal,
                        ),
                    )?;
                    section.into()
                }
                _ => {
                    let section = a.section.clone();
                    let id = a
                        .workspace
                        .selected
                        .clone()
                        .ok_or("Select a geometry object or material")?;
                    if action == "delete-object" {
                        crate::objects::remove(&mut a.workspace, &section, &id)?;
                    } else {
                        let offset = [
                            number("duplicate-offset0")?,
                            number("duplicate-offset1")?,
                            number("duplicate-offset2")?,
                        ];
                        crate::objects::duplicate(
                            &mut a.workspace,
                            &section,
                            &id,
                            &value("duplicate-name"),
                            offset,
                        )?;
                    }
                    section
                }
            };
            a.object_undo = Some((before, a.workspace.scene.clone(), selected));
            a.section = section;
            a.changed();
            a.document = view::pretty(&a.workspace.scene);
            a.message = "Object change applied. Previous results and readiness cleared; runtime physics support must be checked again.".into();
        }
        "undo-object" => {
            if a.busy || a.restore_blocked {
                return Err("Resolve the pending request or saved state first".into());
            }
            a.workspace.editable()?;
            let (mut before, after, selected) =
                a.object_undo.clone().ok_or("No object change to undo")?;
            if a.workspace.scene != after {
                return Err(
                    "Another model change followed this operation; undo is no longer available"
                        .into(),
                );
            }
            before["revision"] = json!(
                a.workspace.scene["revision"]
                    .as_u64()
                    .ok_or("Revision absent")?
                    + 1
            );
            a.workspace.replace_scene(before)?;
            a.workspace.selected = selected;
            a.section = crate::properties::selected_section(&a.workspace).into();
            a.object_undo = None;
            a.changed();
            a.document = view::pretty(&a.workspace.scene);
            a.message =
                "Previous geometry restored with a new revision. No solve performed.".into();
        }
        "model" => a.workspace.pane = "model".into(),
        "results" => a.workspace.pane = "results".into(),
        "coverage" => a.workspace.pane = "coverage".into(),
        "field-region" => {
            let region = target
                .get_attribute("data-region")
                .ok_or("region missing")?;
            if !["air_near", "air_far", "substrate_mid"].contains(&region.as_str()) {
                return Err("unknown field region".into());
            }
            a.field_region = region;
        }
        "select" => {
            a.workspace.selected = target.get_attribute("data-object");
            a.section = target
                .get_attribute("data-section")
                .unwrap_or_else(|| "conductors".into());
        }
        "cancel-properties" => {
            let id = a
                .workspace
                .selected
                .as_deref()
                .ok_or("Select a property item")?;
            let key = crate::properties::key(&a.section, id);
            a.property_drafts.remove(&key);
            a.message = "Unapplied property edits discarded; model unchanged.".into();
        }
        "validate-properties" | "apply-properties" => {
            if a.restore_blocked {
                return Err("Recover the saved workspace first".into());
            }
            let id = a
                .workspace
                .selected
                .as_deref()
                .ok_or("Select a property item")?;
            let key = crate::properties::key(&a.section, id);
            let draft = a.property_drafts.get(&key).cloned().unwrap_or_default();
            let mut candidate = a.workspace.clone();
            crate::properties::apply(&mut candidate, &a.section, id, &draft)?;
            if action == "apply-properties" {
                a.workspace = candidate;
                a.changed();
                a.document = view::pretty(&a.workspace.scene);
                a.message="Properties applied and readiness cleared. Check the runtime for support; edited physics may be refused by the frozen profile.".into();
            } else {
                a.message="Property draft passes local model validation; nothing applied and no solver requested.".into();
            }
        }
        "show-scene" => a.document = view::pretty(&a.workspace.scene),
        "apply-scene" => {
            let scene = model::decode(&a.document)?;
            a.workspace.replace_scene(scene)?;
            a.changed();
            a.message =
                "Scene admitted locally. Previous RF is hidden; check runtime readiness again."
                    .into();
        }
        "apply-object" => {
            let object = model::decode(&value("object-editor"))?;
            let section = a.section.clone();
            let id = a.workspace.selected.clone().ok_or("Select an object")?;
            a.workspace.edit_object(&section, &id, object)?;
            a.changed();
            a.document = view::pretty(&a.workspace.scene);
            a.message =
                "Object edit applied; scene revision advanced and readiness invalidated.".into();
        }
        "apply-settings" => {
            a.workspace.editable()?;
            let mut candidate = a.workspace.clone();
            candidate.solver = value("solver");
            candidate.settings = model::decode(&value("settings"))?;
            candidate.request()?;
            a.workspace = candidate;
            a.changed();
            a.message =
                "Analysis settings saved. Runtime support must be checked for this exact scene."
                    .into();
        }
        "load-profile" => {
            if crate::antenna_presets::named(&a.presets.selected) {
                return Err("Use Custom / runtime profiles to load a benchmark; the named physical preset is retained".into());
            }
            a.workspace.editable()?;
            let selection = value("profile-scene");
            let (index, id) = selection
                .split_once(':')
                .ok_or("Choose an advertised profile scene")?;
            let p = a
                .catalog
                .as_ref()
                .and_then(|c| c["preview_profiles"].get(index.parse::<usize>().ok()?))
                .cloned()
                .ok_or("Profile absent")?;
            if p["enabled"] != true {
                return Err("Runtime profile is disabled".into());
            }
            let scene = p["scenes"][id].clone();
            let mut candidate = a.workspace.clone();
            candidate.replace_scene(scene)?;
            candidate.solver = "harp_v1".into();
            candidate.settings = p["settings"].clone();
            candidate.request()?;
            a.workspace = candidate;
            a.changed();
            a.document = view::pretty(&a.workspace.scene);
            a.message="Exact runtime-advertised scene and settings loaded. No parameter substitution or solve performed.".into();
        }
        "save" => {
            a.persist()?;
            a.message =
                "Workspace saved in this browser origin. No native request was made.".into();
        }
        "scene-field-frequency" => {
            let index: usize = target
                .get_attribute("data-frequency")
                .ok_or("Field frequency absent")?
                .parse()
                .map_err(|_| "Invalid field frequency")?;
            let job=a.workspace.current_job().ok_or("Exact field owner absent")?;
            let observations=if let Some(fields)=a.field_view.as_ref() {
                crate::antenna_fields::validate_view(fields,job)?;
                &fields["observations"]
            } else {crate::antenna_fields::embedded(job)?};
            if observations["observer"]["frequencies_hz"]
                    .as_array()
                    .is_none_or(|fs| index >= fs.len())
            {
                return Err("Frequency absent from the recorded observer".into());
            }
            a.field_region = index.to_string();
        }
        "scene-field-export" => {
            let job=a.workspace.current_job().ok_or("Exact field owner absent")?;
            let observations=if let Some(fields)=a.field_view.as_ref() {
                crate::antenna_fields::validate_view(fields,job)?;
                &fields["observations"]
            } else {crate::antenna_fields::embedded(job)?};
            let csv = crate::antenna_fields::csv(observations)?;
            a.prepare_download(&csv, "recorded-fields.csv")?;
            a.document =
                "Complete recorded complex point samples are available through the download link."
                    .into();
            a.message="Complete recorded E/H CSV prepared with its native owner, coordinates, components and frequencies. No new solve.".into();
        }
        "export" => {
            a.document = a.workspace.persist()?;
            a.message="Complete workspace is in the text editor for copying. It contains no pairing token.".into();
        }
        "restore" => {
            a.workspace.editable()?;
            let w = Workspace::restore(&a.document)?;
            a.workspace = w;
            a.changed();
            a.message = "Workspace reopened. Native jobs are never replayed automatically.".into();
        }
        "import-job" => {
            a.workspace.editable()?;
            let record = model::decode(&a.document)?;
            let job = if record["storage_schema"] == "metaclaw.antenna-workspace-job/2" {
                record["payload"].clone()
            } else {
                record
            };
            model::validate_job(&job, None, None)?;
            if model::job_active(&job) {
                return Err("Use exact owned job recovery for active runs".into());
            }
            let mut w = a.workspace.clone();
            w.scene = job["scene"].clone();
            w.solver = job["solver"].as_str().ok_or("Solver absent")?.into();
            if !job["settings"].is_object() {
                return Err("Saved job has no recorded execution settings; current settings cannot be substituted".into());
            }
            w.settings = job["settings"].clone();
            w.submitted = None;
            w.job = Some(job);
            w.pane = "results".into();
            w.request()?;
            a.workspace = w;
            a.changed();
            a.message =
                "Finished native record opened after scene/owner/RF checks. No solve performed."
                    .into();
        }
        "discard-invalid" => {
            if a.preset_restore_blocked {
                return Err("Invalid named preset data retained. Export its original text for recovery; default/custom storage will not be discarded as a substitute".into());
            }
            if !a.restore_blocked {
                return Err("No invalid restore to discard".into());
            }
            a.restore_blocked = false;
            a.custom_restore_blocked = false;
            a.workspace = Workspace::default();
            a.document = view::pretty(&a.workspace.scene);
            a.changed();
            a.message =
                "Invalid browser state discarded explicitly; runtime artifacts unchanged.".into();
        }
        _ => return Err("Unknown command".into()),
    }
    if !a.restore_blocked {
        a.persist()?;
    }
    a.render();
    Ok(())
}

fn handle_rfic(app: Shared, action: &str, target: &Element) -> Result<()> {
    let mut a = app.borrow_mut();
    if !a.rfic_store.loaded {
        return Err("Opening saved RFIC work; wait for browser storage".into());
    }
    if a.rfic_store.blocked && action != "rfic-open" {
        return Err("Saved RFIC session refused. Export/copy its retained text and open a valid physical workspace explicitly".into());
    }
    a.error = false;
    let mut export = None;
    match action {
        "rfic-select" => a.rfic.workspace.select(
            &target
                .get_attribute("data-object")
                .ok_or("Missing RFIC object")?,
        )?,
        "rfic-toggle" => a.rfic.workspace.toggle(
            &target
                .get_attribute("data-object")
                .ok_or("Missing RFIC visibility identity")?,
        )?,
        "rfic-left" => a.rfic.yaw_deg = (a.rfic.yaw_deg - 15. + 180.).rem_euclid(360.) - 180.,
        "rfic-right" => a.rfic.yaw_deg = (a.rfic.yaw_deg + 15. + 180.).rem_euclid(360.) - 180.,
        "rfic-raise" => a.rfic.pitch_deg = (a.rfic.pitch_deg + 10.).min(85.),
        "rfic-lower" => a.rfic.pitch_deg = (a.rfic.pitch_deg - 10.).max(5.),
        "rfic-zoom" => a.rfic.zoom = if a.rfic.zoom == 1. { 1.5 } else { 1. },
        "rfic-fit" => {
            a.rfic.yaw_deg = 35.;
            a.rfic.pitch_deg = 32.;
            a.rfic.zoom = 1.;
        }
        "rfic-validate" | "rfic-apply" => {
            let mut next = a.rfic.workspace.clone();
            next.apply(&a.rfic.pending)?;
            if action == "rfic-apply" {
                a.rfic.workspace = next;
                a.rfic.pending.clear();
                a.message="Physical board regenerated and committed atomically. Copper, linked terminals and layer stack share one revision; no result attached.".into();
            } else {
                a.message="All pending RFIC parameters validate together; the committed geometry is unchanged.".into();
            }
        }
        "rfic-discard" => {
            a.rfic.pending.clear();
            a.message = "Pending RFIC parameters discarded; committed geometry retained.".into();
        }
        "rfic-reset" => {
            let revision = a
                .rfic
                .workspace
                .revision
                .checked_add(1)
                .ok_or("RFIC revision exhausted")?;
            let mut next = crate::rfic::Workspace::default();
            next.revision = revision;
            next.resolved_design = crate::rfic::resolve(&next.parameters, revision)?;
            a.rfic.workspace = next;
            a.rfic.pending.clear();
            a.message = "Board geometry seed reset with a new revision; no result attached.".into();
        }
        "rfic-open" => {
            let work = crate::rfic::Workspace::import(&a.rfic_document)?;
            a.rfic = crate::rfic::Session {
                workspace: work,
                ..Default::default()
            };
            a.rfic_store.blocked = false;
            a.rfic_store.error = None;
            a.message="Physical workspace admitted after complete regeneration and exact geometry/mapping comparison.".into();
        }
        "rfic-save" => {
            a.message =
                "Saving RFIC workspace to IndexedDB, including pending properties and view state."
                    .into()
        }
        "rfic-export" => export = Some(a.rfic.workspace.export()?),
        _ => return Err("Unknown RFIC action".into()),
    }
    if let Some(raw) = export {
        a.prepare_download(&raw, "rfic-physical-workspace.json")?;
        a.rfic_document = raw;
        a.message="Canonical RFIC physical workspace download prepared with exact regenerated geometry and independent view state.".into();
        a.render();
        if let Ok(Some(details)) = a.root.query_selector("details.document") {
            let _ = details.set_attribute("open", "");
        }
        return Ok(());
    }
    a.render();
    drop(a);
    if action != "rfic-validate" {
        queue_rfic_save(app);
    }
    Ok(())
}
fn queue_rfic_save(app: Shared) {
    {
        let mut a = app.borrow_mut();
        if !a.rfic_store.loaded || a.rfic_store.blocked {
            return;
        }
        a.rfic_store.requested = true;
        if a.rfic_store.active {
            return;
        }
        a.rfic_store.active = true;
        let _ = a.root.set_attribute("data-rfic-saving", "true");
    }
    spawn_local(async move {
        loop {
            let snapshot = {
                let mut a = app.borrow_mut();
                a.rfic_store.requested = false;
                a.rfic
                    .persist()
                    .map(|raw| (a.rfic_store.saved.clone(), raw))
            };
            let result = match snapshot {
                Ok((expected, raw)) => {
                    crate::browser_storage::write_for("rfic-physical", expected, raw.clone())
                        .await
                        .map(|()| raw)
                }
                Err(error) => Err(error),
            };
            let mut a = app.borrow_mut();
            match result {
                Ok(raw) => {
                    a.rfic_store.saved = Some(raw);
                    a.rfic_store.error = None;
                }
                Err(error) => {
                    a.rfic_store.error = Some(format!(
                        "RFIC changes were not saved: {error}. Export this tab's physical workspace to retain committed inputs."
                    ));
                    a.rfic_store.requested = false;
                }
            }
            if a.rfic_store.requested {
                continue;
            }
            a.rfic_store.active = false;
            let _ = a.root.set_attribute("data-rfic-saving", "false");
            if a.page == "rfic"
                && let Ok(Some(status)) = a.root.query_selector("[role=status]")
            {
                if let Some(error) = &a.rfic_store.error {
                    status.set_text_content(Some(error));
                    let _ = status.set_attribute("class", "notice error");
                } else if a.message.starts_with("Saving RFIC workspace") {
                    a.message="RFIC workspace saved to IndexedDB, including pending parameters and view state. No job requested.".into();
                    status.set_text_content(Some(&a.message));
                }
            }
            break;
        }
    });
}

fn handle_hemisphere(app: Shared, action: &str, target: &Element) -> Result<()> {
    let mut a = app.borrow_mut();
    if !a.lens_loaded {
        return Err("Opening saved lens workspaces; wait for browser storage".into());
    }
    if a.lens_restore_blocked {
        return Err("Saved lens session was refused; its original data is retained in browser storage and is not replaced".into());
    }
    a.error = false;
    let mut export = None;
    match action {
        "hemisphere-section" => {
            a.lens.hemisphere.section = target
                .get_attribute("data-section")
                .ok_or("Missing property section")?;
        }
        "hemisphere-model" => {
            a.lens.hemisphere.pane = "model".into();
        }
        "hemisphere-results" => {
            a.lens.hemisphere.pane = "results".into();
        }
        "hemisphere-validate" | "hemisphere-apply" => {
            a.lens.hemisphere.editable()?;
            if a.lens.hemisphere.pane == "results" {
                return Err("Select Editable design before applying draft properties".into());
            }
            let mut next = a.lens.hemisphere.workspace.clone();
            next.apply(&a.lens.hemisphere.pending)?;
            if action == "hemisphere-apply" {
                a.lens.hemisphere.workspace = next;
                a.lens.hemisphere.pending.clear();
                a.message="Hemisphere properties committed together after complete shared-contract validation. Previous scalar records retain their source owner.".into();
            } else {
                a.message="Pending hemisphere properties pass the shared Rust scene contract. No input was committed and no evaluator was requested.".into();
            }
        }
        "hemisphere-discard" => {
            a.lens.hemisphere.pending.clear();
            a.message = "Pending hemisphere properties discarded.".into();
        }
        "hemisphere-save" => {
            a.message="Saving lens workspace to IndexedDB, including both physical families and pending properties.".into();
        }
        "hemisphere-save-preset" => {
            a.lens.hemisphere.editable()?;
            if !a.lens.hemisphere.pending.is_empty() {
                return Err("Apply or discard pending properties before saving a named preset; the pending draft is retained".into());
            }
            a.lens
                .hemisphere
                .workspace
                .save_preset(&value("hemisphere-preset-name"))?;
            a.message="Named hemisphere preset saved with the committed phase and geometry. Recorded results keep their original owner.".into();
        }
        "hemisphere-preset" => {
            a.lens.hemisphere.editable()?;
            if !a.lens.hemisphere.pending.is_empty() {
                return Err("Apply or discard pending properties before switching presets; the pending draft is retained".into());
            }
            a.lens.hemisphere.workspace.select_preset(
                &target
                    .get_attribute("data-preset")
                    .ok_or("Missing preset")?,
            )?;
            a.lens.hemisphere.pane = "model".into();
            a.message="Hemisphere preset opened; prior named-preset edits retained. No evaluation requested.".into();
        }
        "hemisphere-open" => {
            a.lens.hemisphere.editable()?;
            let workspace = crate::hemisphere::Workspace::import(&a.hemisphere_document)?;
            a.lens.hemisphere = crate::hemisphere::Session {
                workspace,
                ..Default::default()
            };
            a.message="Hemisphere v2 document admitted. Scalar evidence retains its exact scene, candidate coefficients and probe locations.".into();
        }
        "hemisphere-export" => {
            export = Some((
                a.lens.hemisphere.workspace.export()?,
                "hemisphere-workspace.json",
            ));
        }
        "hemisphere-export-scene" => {
            export = Some((
                view::pretty(&a.lens.hemisphere.workspace.draft),
                "hemisphere-scene.json",
            ));
        }
        "hemisphere-export-csv" => {
            export = Some((
                crate::hemisphere::csv(&a.lens.hemisphere.workspace)?,
                "hemisphere-probes.csv",
            ));
        }
        "hemisphere-export-geometry" => {
            export = Some((
                crate::hemisphere::geometry_csv(
                    &a.lens.hemisphere.workspace,
                    a.lens.hemisphere.pane == "results",
                )?,
                "hemisphere-geometry-samples.csv",
            ));
        }
        _ => return Err("Unknown hemisphere action".into()),
    }
    let exporting = export.is_some();
    if let Some((raw, name)) = export {
        a.prepare_download(&raw, name)?;
        a.hemisphere_document = raw;
        a.message="Hemisphere download prepared from committed input or the original recorded scalar samples.".into();
    }
    a.render();
    if exporting
        && let Some(text) = doc().get_element_by_id("lens-document")
        && let Ok(Some(details)) = text.closest("details")
    {
        let _ = details.set_attribute("open", "");
    }
    drop(a);
    if !exporting {
        queue_lens_save(app);
    }
    Ok(())
}

/// A single drain owns writes; newer input replaces the next queued snapshot.
/// The transaction compares the exact previously saved state to protect other tabs.
fn queue_lens_save(app: Shared) {
    {
        let mut a = app.borrow_mut();
        if !a.lens_loaded || a.lens_restore_blocked {
            return;
        }
        a.lens_save_requested = true;
        if a.lens_save_active {
            return;
        }
        a.lens_save_active = true;
        let _ = a.root.set_attribute("data-lens-saving", "true");
    }
    spawn_local(async move {
        loop {
            let snapshot = {
                let mut a = app.borrow_mut();
                a.lens_save_requested = false;
                a.lens.persist().map(|raw| (a.lens_saved.clone(), raw))
            };
            let result = match snapshot {
                Ok((expected, raw)) => crate::browser_storage::write(expected, raw.clone())
                    .await
                    .map(|()| raw),
                Err(error) => Err(error),
            };
            let mut a = app.borrow_mut();
            match result {
                Ok(raw) => {
                    a.lens_saved = Some(raw);
                    a.lens_storage_error = None;
                }
                Err(error) => {
                    a.lens_storage_error = Some(format!(
                        "Lens changes were not saved: {error} Export this tab's workspace to retain committed inputs and recorded evidence."
                    ));
                    a.lens_save_requested = false;
                }
            }
            if a.lens_save_requested {
                continue;
            }
            a.lens_save_active = false;
            let _ = a.root.set_attribute("data-lens-saving", "false");
            if ["hemisphere", "procedural"].contains(&a.page.as_str())
                && let Ok(Some(status)) = a.root.query_selector("[role=status]")
            {
                if let Some(error) = &a.lens_storage_error {
                    status.set_text_content(Some(error));
                    let _ = status.set_attribute("class", "notice error");
                } else if a.message.starts_with("Saving lens workspace") {
                    a.message = "Lens workspace saved to IndexedDB, including pending properties and the recorded result. No job requested.".into();
                    status.set_text_content(Some(&a.message));
                }
            }
            break;
        }
    });
}

#[derive(Clone, PartialEq)]
struct Connection {
    base: String,
    token: String,
}
fn connection() -> Result<Connection> {
    let s = window()
        .session_storage()
        .map_err(|_| "Pairing storage unavailable")?
        .ok_or("Pairing storage unavailable")?;
    let base=s.get_item("metaclaw.configurator.active-base").map_err(|_|"Pairing read failed")?.ok_or("Pair this tab in the existing MetaClaw dashboard, then return to MetaHz Studio on the same origin")?;
    let url = web_sys::Url::new(&base).map_err(|_| "Invalid runtime address")?;
    if !["http:", "https:"].contains(&url.protocol().as_str())
        || !["localhost", "127.0.0.1", "[::1]"].contains(&url.hostname().as_str())
        || base != url.origin()
        || !url.username().is_empty()
        || !url.password().is_empty()
    {
        return Err("Paired runtime must be an exact loopback origin".into());
    }
    let token = s
        .get_item(&format!("metaclaw.configurator.token:{base}"))
        .map_err(|_| "Pairing read failed")?
        .filter(|s| !s.is_empty())
        .ok_or("Pairing expired; reconnect in the existing dashboard")?;
    Ok(Connection { base, token })
}
fn current(c: &Connection) -> Result<()> {
    if connection()? == *c {
        Ok(())
    } else {
        Err("Runtime pairing changed while the request was pending; response rejected".into())
    }
}
struct Failure {
    message: String,
    definitive: bool,
}
impl Failure {
    fn uncertain(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            definitive: false,
        }
    }
}
impl From<String> for Failure {
    fn from(message: String) -> Self {
        Self {
            message,
            definitive: true,
        }
    }
}

async fn fetch(
    c: &Connection,
    path: &str,
    body: Option<&Value>,
) -> std::result::Result<Value, Failure> {
    async{
        current(c)?;
        let init=RequestInit::new();init.set_method(if body.is_some(){"POST"}else{"GET"});init.set_mode(web_sys::RequestMode::Cors);
        init.set_credentials(web_sys::RequestCredentials::Omit);init.set_redirect(web_sys::RequestRedirect::Error);init.set_cache(web_sys::RequestCache::NoStore);
        if let Some(body)=body{let text=serde_json::to_string(body).map_err(|_|"Cannot serialize request")?;if text.len()>2*1024*1024{return Err(Failure::from("Request exceeds runtime body limit".to_string()));}init.set_body(&JsValue::from_str(&text));}
        let controller=web_sys::AbortController::new().map_err(|_|"Abort controller unavailable")?;init.set_signal(Some(&controller.signal()));
        let request=Request::new_with_str_and_init(&format!("{}{path}",c.base),&init).map_err(|_|"Cannot create request")?;
        for (k,v) in [("Accept","application/yaml"),("x-antenna-client-version","2"),("X-MetaClaw-Control-Token",c.token.as_str())]{request.headers().set(k,v).map_err(|_|"Request header refused")?;}
        if body.is_some(){request.headers().set("Content-Type","application/yaml").map_err(|_|"Content type refused")?;}
        let abort=Closure::<dyn FnMut()>::new(move||controller.abort());
        let deadline=if path=="/api/calc" && body.is_some_and(|b|b.get("query").is_some())
            || path=="/api/terminology/translate" && body.is_some_and(|b|b["model_assist"]==true) {180_000}else{20_000};
        let timer=window().set_timeout_with_callback_and_timeout_and_arguments_0(abort.as_ref().unchecked_ref(),deadline).map_err(|_|"Cannot set request deadline")?;
        let response=async{
            let raw=JsFuture::from(window().fetch_with_request(&request)).await.map_err(|_|Failure{message:"Request failed or timed out. A submitted solve may have been accepted; do not resubmit automatically.".into(),definitive:false})?;
            current(c).map_err(Failure::uncertain)?;let response=raw.dyn_into::<Response>().map_err(|_|Failure::uncertain("Invalid HTTP response"))?;
            let text=JsFuture::from(response.text().map_err(|_|Failure::uncertain("Cannot read response"))?).await.map_err(|_|Failure::uncertain("Response body interrupted"))?.as_string().ok_or_else(||Failure::uncertain("Non-text response"))?;
            current(c).map_err(Failure::uncertain)?;
            if !response.ok(){
                let detail=if text.len()<=64*1024 {model::decode(&text).ok().and_then(|v|v["error"].as_str().or_else(||v["message"].as_str()).map(|s|s.chars().take(1200).collect::<String>()))}else{None};
                return Err(Failure{message:format!("Runtime refused request (HTTP {}). {}",response.status(),detail.as_deref().unwrap_or("Inspect the runtime diagnostics; no fallback selected.")),definitive:(400..500).contains(&response.status())});
            }
            let media=response.headers().get("Content-Type").map_err(|_|Failure::uncertain("Response header absent"))?.unwrap_or_default();
            if !["application/yaml","application/json"].contains(&media.split(';').next().unwrap_or_default().trim()){return Err(Failure{message:"Runtime response is not an admitted YAML or JSON document".into(),definitive:false});}
            model::decode(&text).map_err(|message|Failure{message,definitive:false})
        }.await;
        window().clear_timeout_with_handle(timer);drop(abort);response
    }.await
}
impl From<&str> for Failure {
    fn from(message: &str) -> Self {
        Self::from(message.to_string())
    }
}
async fn api(path: &str, body: Option<&Value>) -> std::result::Result<Value, Failure> {
    let c = connection()?;
    let hello = fetch(&c, "/api/hello", None).await?;
    let cfg = &hello["configurator"];
    if hello["success"] != true
        || hello["product"] != "metaclaw"
        || hello["protocol"] != "metaclaw.configurator/1"
        || hello["contract"] != "metaclaw.webui-runtime/1"
        || cfg["paired"] != true
        || cfg["pairing_required"] != false
        || cfg["origin_allowed"] != true
        || cfg["multi_principal"] != false
        || !hello["capabilities"]
            .as_array()
            .is_some_and(|a| a.iter().any(|x| x == "antenna.workspace"))
    {
        return Err("Runtime identity, pairing, or antenna.workspace capability refused".into());
    }
    fetch(&c, path, body).await
}

async fn remote_action(app: Shared, action: &str, recovery_id: &str) {
    // A runtime restart replaces its token while this tab retains session storage.
    // Explicit Connect refreshes the same-origin token. Keep an explicitly paired
    // different runtime selected; never retry a possibly accepted solve here.
    let reconnect_local = match connection() {
        Ok(c) => window()
            .location()
            .origin()
            .is_ok_and(|origin| c.base == origin),
        Err(_) => true,
    };
    if action == "connect" && reconnect_local {
        {
            let mut a = app.borrow_mut();
            a.busy = true;
            a.error = false;
            a.message = "connect: awaiting the paired runtime".into();
            a.render();
        }
        let paired = async {
            let origin = window()
                .location()
                .origin()
                .map_err(|_| "Local origin unavailable")?;
            let address = web_sys::Url::new(&origin).map_err(|_| "Invalid local origin")?;
            if !["http:", "https:"].contains(&address.protocol().as_str())
                || !["localhost", "127.0.0.1", "[::1]"].contains(&address.hostname().as_str())
            {
                return Err("Pair this tab with the local runtime in the existing dashboard");
            }
            let init = RequestInit::new();
            init.set_method("POST");
            init.set_body(&JsValue::from_str("{}"));
            init.set_redirect(web_sys::RequestRedirect::Error);
            init.set_credentials(web_sys::RequestCredentials::Omit);
            let request = Request::new_with_str_and_init(&format!("{origin}/api/pair"), &init)
                .map_err(|_| "Pair request unavailable")?;
            request
                .headers()
                .set("Content-Type", "application/yaml")
                .map_err(|_| "Pair header unavailable")?;
            let response = JsFuture::from(window().fetch_with_request(&request))
                .await
                .map_err(|_| "MetaClaw runtime unavailable")?
                .dyn_into::<Response>()
                .map_err(|_| "Pair response invalid")?;
            if !response.ok() {
                return Err("Local runtime pairing refused");
            }
            let text = JsFuture::from(response.text().map_err(|_| "Pair response absent")?)
                .await
                .map_err(|_| "Pair response interrupted")?
                .as_string()
                .ok_or("Pair response invalid")?;
            let v = model::decode(&text).map_err(|_| "Pair response invalid")?;
            let token = v["token"]
                .as_str()
                .filter(|s| {
                    s.len() >= 64 && s.len() <= 256 && s.bytes().all(|c| c.is_ascii_alphanumeric())
                })
                .ok_or("Pair token invalid")?;
            if v["origin"] != origin {
                return Err("Pair origin differs");
            }
            let storage = window()
                .session_storage()
                .map_err(|_| "Pair storage unavailable")?
                .ok_or("Pair storage unavailable")?;
            storage
                .set_item("metaclaw.configurator.active-base", &origin)
                .map_err(|_| "Pair storage failed")?;
            storage
                .set_item(&format!("metaclaw.configurator.token:{origin}"), token)
                .map_err(|_| "Pair storage failed")?;
            Ok::<(), &str>(())
        }
        .await;
        app.borrow_mut().busy = false;
        if let Err(e) = paired {
            let mut a = app.borrow_mut();
            a.error = true;
            a.message = e.into();
            a.render();
            return;
        }
    }
    let owner = app.borrow().presets.owner();
    let preparation = (|| -> Result<(String, Option<Value>, Value, Option<String>)> {
        let mut a = app.borrow_mut();
        a.document = value("document");
        if a.restore_blocked {
            return Err("Resolve invalid browser state before runtime requests".into());
        }
        let request = a.workspace.request()?;
        let current_id = a
            .workspace
            .job
            .as_ref()
            .and_then(|j| j["id"].as_str())
            .map(str::to_string);
        let (path, body) = match action {
            "connect" => (format!("{}/catalog", model::API), None),
            "readiness" => {
                a.workspace.editable()?;
                (
                    format!("{}/readiness", model::API),
                    Some(
                        json!({"scene":request["scene"],"solver":request["solver"],"settings":request["settings"]}),
                    ),
                )
            }
            "evaluate" => {
                if a.flexible.native_busy() {
                    return Err("Finish or reconcile the Flexible antenna solve before starting another evaluation".into());
                }
                if a.presets.selected == crate::antenna_presets::METAMATERIAL {
                    return Err(
                        "Metamaterial evaluation belongs to its sole Start discovery owner".into(),
                    );
                }
                if a.presets.selected == crate::antenna_presets::METARAYBAN
                    && a.workspace.solver != "harp_v1"
                {
                    return Err("MetaRayBan evaluation requires HARP".into());
                }
                a.workspace.editable()?;
                if a.ready_request.as_ref() != Some(&request)
                    || a.readiness.as_ref().is_none_or(|r| r["ready"] != true)
                {
                    return Err("Readiness must match this exact request".into());
                }
                let frozen = matches!(a.workspace.settings["numerical_profile_id"].as_str(),
                    Some("harp-direct-surface-copper-60ghz-private-v1" | "harp-direct-surface-copper-60ghz-rust-private-v2"));
                let body = if frozen {
                    a.workspace.pending_evaluation_request_id = None;
                    a.workspace.pending_evaluation_input = None;
                    a.workspace.unknown_submission = true;
                    a.workspace.submitted = Some(request.clone());
                    request.clone()
                } else {
                    let readiness = a.readiness.clone().ok_or("Exact runtime readiness missing")?;
                    let mut bytes = [0u8;16];
                    window().crypto().map_err(|_| "Secure evaluation identity unavailable")?
                        .get_random_values_with_u8_array(&mut bytes).map_err(|_| "Secure evaluation identity failed")?;
                    let id = bytes.iter().map(|b|format!("{b:02x}")).collect();
                    a.workspace.begin_keyed_evaluation(id,&readiness)?
                };
                a.persist()?;
                (format!("{}/evaluations", model::API), Some(body))
            }
            "open-saved-job" => {
                a.workspace.editable()?;
                if a.presets.selected == crate::antenna_presets::METAMATERIAL {
                    return Err("Use Metamaterial discovery history for its saved results".into());
                }
                if !model::evaluation_request_id(recovery_id) {
                    return Err("Enter the exact 32-character lowercase saved job ID".into());
                }
                (format!("{}/jobs/{recovery_id}", model::API), None)
            }
            "refresh" => (
                format!(
                    "{}/jobs/{}",
                    model::API,
                    current_id.as_ref().ok_or("No owned job")?
                ),
                None,
            ),
            "cancel" => {
                if !a.workspace.active() {
                    return Err("No active owned job".into());
                }
                (
                    format!(
                        "{}/jobs/{}/cancel",
                        model::API,
                        current_id.as_ref().ok_or("No owned job")?
                    ),
                    Some(json!({})),
                )
            }
            "recover" => {
                if let Some(id) = &a.workspace.pending_evaluation_request_id {
                    if !a.workspace.unknown_submission || !model::evaluation_request_id(id) {
                        return Err("No uncertain saved evaluation identity".into());
                    }
                    (format!("{}/evaluation-requests/{id}", model::API), None)
                } else {
                if !a.workspace.unknown_submission
                    || recovery_id.len() != 32
                    || !recovery_id
                        .bytes()
                        .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
                {
                    return Err(
                        "An uncertain request and exact lowercase job ID are required".into(),
                    );
                }
                (format!("{}/jobs/{recovery_id}", model::API), None)
                }
            }
            "close-profile" => {
                if a.workspace.active() || a.workspace.unknown_submission {
                    return Err("Finish or reconcile owned job before session close".into());
                }
                let profile = a.workspace.settings["numerical_profile_id"]
                    .as_str()
                    .ok_or("No private profile selected")?;
                if ![
                    "harp-direct-surface-copper-60ghz-private-v1",
                    "harp-direct-surface-copper-60ghz-rust-private-v2",
                ]
                .contains(&profile)
                {
                    return Err("Unsupported profile close owner".into());
                }
                (
                    format!("{}/profiles/{profile}/close", model::API),
                    Some(json!({})),
                )
            }
            "fields" => {
                if a.workspace
                    .current_job()
                    .is_none_or(|j| j["status"] != "succeeded")
                {
                    return Err("A completed result bound to this scene is required".into());
                }
                (
                    format!(
                        "{}/jobs/{}/fields",
                        model::API,
                        current_id.as_ref().ok_or("native owner missing")?
                    ),
                    None,
                )
            }
            _ => return Err("Unsupported runtime action".into()),
        };
        a.busy = true;
        a.error = false;
        a.message = format!("{action}: awaiting the paired runtime");
        a.render();
        Ok((path, body, request, current_id))
    })();
    let (path, body, request, id) = match preparation {
        Ok(v) => v,
        Err(message) => {
            let mut a = app.borrow_mut();
            a.message = message;
            a.error = true;
            a.render();
            return;
        }
    };
    let named_preset = crate::antenna_presets::named(&app.borrow().presets.selected);
    if action == "evaluate" && named_preset {
        if let Err(error) = preset_storage::flush(&app).await {
            let mut a = app.borrow_mut(); a.busy = false; a.error = true; a.message = error; a.render(); return;
        }
    }
    let answer = api(&path, body.as_ref()).await;
    let mut a = app.borrow_mut();
    a.busy = false;
    if let Err(error) = owner.and_then(|owner| a.presets.check_owner(&owner)) {
        a.error = true;
        a.message = error;
        a.render();
        return;
    }
    let result = match answer {
        Err(e) => {
            if action == "evaluate" && e.definitive && a.workspace.pending_evaluation_request_id.is_none() {
                a.workspace.unknown_submission = false;
            }
            Err(e.message)
        }
        Ok(response) => {
            (|| -> Result<()> {
                match action {
                    "connect" => {
                        if response["schema"] != "metaclaw.antenna-solvers/1"
                            || !response["solvers"].is_array()
                        {
                            return Err("Invalid solver catalog".into());
                        }
                        a.catalog = Some(response);
                        a.message="Paired runtime catalog read. Readiness is checked separately for the selected scene.".into();
                    }
                    "readiness" => {
                        if a.workspace.request()? != request {
                            return Err("Scene changed during readiness".into());
                        }
                        let ready = model::validate_readiness(&response, &request)?;
                        a.readiness = Some(response);
                        a.ready_request = Some(request.clone());
                        a.message=if ready{"Runtime structural readiness accepted; evaluate remains an explicit action"}else{"Runtime refused this exact scene; see requirements"}.into();
                    }
                    "open-saved-job" => {
                        a.workspace.open_saved_result(recovery_id, response, &request)?;
                        a.field_view = None;
                        a.field_region = "0".into();
                        a.message = format!("Saved result {recovery_id} opened with its exact scene and settings. No solve or draft change.");
                    }
                    "evaluate" | "refresh" | "cancel" | "recover" => {
                        if action == "recover" && a.workspace.pending_evaluation_request_id.is_some() {
                            a.message = a.workspace.reconcile_evaluation_request(&response)?;
                            if a.workspace.job.is_some() { a.workspace.pane = "results".into(); }
                            return Ok(());
                        }
                        if action == "evaluate"
                            && let Some(id) = &a.workspace.pending_evaluation_request_id
                            && response["client_request_id"] != *id
                        {
                            return Err("Evaluation acknowledgement does not match the saved request identity".into());
                        }
                        let expected = if action == "evaluate" {
                            None
                        } else if action == "recover" {
                            Some(recovery_id)
                        } else {
                            id.as_deref()
                        };
                        a.workspace.accept_job(response, &request, expected)?;
                        if action == "evaluate" {
                            a.field_view = None;
                        }
                        a.workspace.pane = "results".into();
                        a.message="Owned job readback admitted. Refresh explicitly for updated progress; cancellation is not complete until the runtime reports a terminal state.".into();
                    }
                    "close-profile" => {
                        a.document = view::pretty(&response);
                        a.message="Profile close response retained in the text panel; inspect its explicit cleanup outcome.".into();
                    }
                    "fields" => {
                        let job = a.workspace.current_job().ok_or("job absent")?;
                        if response["schema"] == "metaclaw.rust-scene-field-view/1" {
                            crate::antenna_fields::validate_view(&response, job)?;
                            a.field_region = "0".into();
                        } else {
                            model::validate_field_view(&response, job)?;
                            a.field_region = "air_near".into();
                        }
                        a.field_view = Some(response);
                        a.message="Recorded E/H samples loaded from the completed owned artifact. No new solve or spatial interpolation.".into();
                    }
                    _ => return Err("Unexpected action".into()),
                }
                Ok(())
            })()
        }
    };
    if let Err(error) = result {
        a.error = true;
        a.message = error;
    }
    if let Err(error) = a.persist() {
        a.error = true;
        a.message = format!("{}; {error}", a.message);
    }
    a.render();
}
