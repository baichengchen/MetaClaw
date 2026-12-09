//! Rendering contracts only; these tests do not run or qualify a solver.
use metaclaw_studio::{
    amplifier, array4x4, circuit_t1, hemisphere, model::Workspace, procedural, view,
};

fn antenna(w: &Workspace) -> String {
    view::render(view::View {
        workspace: w,
        busy: false,
        message: "",
        error: false,
        readiness: None,
        catalog: None,
        object_section: "conductors",
        document: "",
        restore_blocked: false,
        field_view: None,
        field_region: "air_near",
        property_drafts: None,
    })
}
fn selected(html: &str, action: &str, expected: bool) {
    assert!(
        html.contains(&format!(
            "data-action=\"{action}\" aria-pressed=\"{expected}\""
        )),
        "Missing selected state for {action}"
    );
}

#[test]
fn antenna_tabs_and_camera_do_not_change_the_physical_scene() {
    let mut w = Workspace::default();
    let scene = w.scene.clone();
    for pane in ["model", "results"] {
        w.pane = pane.into();
        let html = antenna(&w);
        selected(&html, "model", pane == "model");
        selected(&html, "results", pane == "results");
    }
    w.pane = "model".into();
    let html = antenna(&w);
    assert!(html.contains("data-antenna-view"));
    assert!(html.contains("<span class=\"input-geometry-caption\">Input geometry"));
    assert!(html.contains("<desc>Input geometry"));
    assert!(!html.contains("font-size=\"13\">Input geometry"));
    assert!(html.contains("data-action=\"antenna-view-fit\""));
    let zoomed = view::camera_viewbox("0 0 760 430", "antenna-view-in").unwrap();
    assert_eq!(zoomed, "76 43 608 344");
    assert_eq!(
        view::camera_viewbox(&zoomed, "antenna-view-out").unwrap(),
        "0 0 760 430"
    );
    assert_eq!(
        view::camera_viewbox(&zoomed, "antenna-view-fit").unwrap(),
        "0 0 760 430"
    );
    for invalid in ["", "0 0 NaN 430", "0 0 -1 430", "0 0 1"] {
        assert!(view::camera_viewbox(invalid, "antenna-view-in").is_err());
    }
    assert!(view::camera_viewbox("0 0 760 430", "unknown").is_err());
    assert_eq!(w.scene, scene);
}

#[test]
fn hemisphere_and_cap_panes_expose_the_actual_selected_state() {
    let mut h = hemisphere::Session::default();
    let mut p = procedural::Session::default();
    for pane in ["model", "results"] {
        h.pane = pane.into();
        let html = hemisphere::render(&h, "", "", false);
        selected(&html, "hemisphere-model", pane == "model");
        selected(&html, "hemisphere-results", pane == "results");
    }
    for pane in ["draft", "result"] {
        p.workspace.view = pane.into();
        let html = procedural::render(&p, "", "", false, false, false, false);
        selected(&html, "cap-draft", pane == "draft");
        selected(&html, "cap-result", pane == "result");
    }
}

#[test]
fn rfic_panes_keep_camera_controls_before_the_canvas_and_preserve_geometry() {
    let mut a = array4x4::Session::default();
    let physical = a.work().physical().clone();
    for pane in ["copper", "circuit", "stack"] {
        a.pane = pane.into();
        let html = array4x4::view::render(&a, "", "", false, false);
        for candidate in ["copper", "circuit", "stack"] {
            selected(&html, &format!("array-{candidate}"), candidate == pane);
        }
        assert!(
            html.find("aria-label=\"View camera\"").unwrap()
                < html.find("class=\"array-view\"").unwrap()
        );
    }
    assert_eq!(a.work().physical(), &physical);
    let mut amp = amplifier::Session::default();
    for pane in ["core", "circuit", "stack", "candidate"] {
        amp.pane = pane.into();
        let html = amplifier::view::render(&amp, "", "", false, false);
        for candidate in ["core", "circuit", "stack", "candidate"] {
            selected(&html, &format!("amplifier-{candidate}"), candidate == pane);
        }
        assert!(
            html.find("aria-label=\"View camera\"").unwrap()
                < html.find("class=\"amplifier-scene\"").unwrap()
        );
    }
}

#[test]
fn circuit_draft_and_result_selection_is_explicit_even_without_a_result() {
    let mut s = circuit_t1::Session::default();
    for pane in ["draft", "result"] {
        s.pane = pane.into();
        let html = circuit_t1::view::render(&s, "", "", false, false, false, false);
        selected(&html, "t1-draft", pane == "draft");
        selected(&html, "t1-result", pane == "result");
    }
}
