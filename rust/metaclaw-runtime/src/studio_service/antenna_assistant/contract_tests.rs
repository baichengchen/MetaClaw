//! The shared assistant contract on the design-edit surface (WEB-042): the
//! design assistant only proposes. No model answers here: the one dispatch
//! below names a closed loopback port, so its call fails without a reply.
use super::*;
use crate::assistant_core::{self, Surface};

const ORIGIN: &str = "https://metahz.ai";

fn input(id: char, context: Value) -> Value {
    json!({"request_id":id.to_string().repeat(32),
        "messages":[{"role":"user","content":"Make the feed line 50 ohm."}],"context":context})
}
fn plain() -> Value {
    json!({"project":"MetaRayBan","feed":{"impedance_ohm":50},"result_state":"unsolved"})
}

#[test]
fn design_request_that_asks_for_acceptance_is_refused_before_any_model_call() {
    for scope in [Scope::Original, Scope::Rfic] {
        assert!(Request::parse_scoped(input('a', plain()), scope).is_ok());
        for (key, value) in [
            ("auto_apply", json!(true)),
            ("accept", json!(true)),
            ("apply_edits", json!([])),
            ("edits_accepted_by_assistant", json!(1)),
            ("options", json!({"auto_accept":true})),
        ] {
            let mut context = plain();
            context[key] = value;
            let error = Request::parse_scoped(input('a', context), scope)
                .err()
                .expect("the request must be refused")
                .to_string();
            assert!(error.contains("is refused"), "{key}: {error}");
            assert!(error.contains("the design assistant only proposes"), "{key}: {error}");
        }
        // The request itself has no such field either.
        let mut top = input('a', plain());
        top["accept"] = json!(true);
        assert!(Request::parse_scoped(top, scope).is_err());
    }
    // An editing catalog that asks for automatic acceptance is refused before the catalog is read.
    let context = json!({"editing":{"schema":edits::DESIGN_PROTOCOL,"auto_accept":true}});
    for scope in [Scope::Original, Scope::Rfic, Scope::UnitCell] {
        assert!(Request::parse_scoped(input('b', context.clone()), scope).is_err());
    }
}

#[test]
fn design_capabilities_state_the_shared_contract_for_every_scope() {
    let service = Service::default();
    for scope in [Scope::Original, Scope::Rfic, Scope::UnitCell] {
        let view = service.capabilities_scoped(Domain::Antenna, scope, None, None, ORIGIN, false);
        assert_eq!(view["edits_accepted_by_assistant"], 0);
        assert_eq!(view["read_only"], true);
        assert_eq!(view["geometry_mutations"], 0);
        assert_eq!(view["proposal_contract"], assistant_core::contract(Surface::Design));
        assert!(assistant_core::verify(Surface::Design, &view).is_ok());
    }
    // The same block, key for key, as the board assistant's.
    let keys = |v: Value| v.as_object().unwrap().keys().cloned().collect::<Vec<_>>();
    assert_eq!(
        keys(assistant_core::contract(Surface::Design)),
        keys(assistant_core::contract(Surface::Board))
    );
}

#[test]
fn design_request_record_carries_zero_accepted_edits_from_admission_to_its_end() {
    let selection = Selection {
        provider: "ollama".into(),
        model: "not-contacted".into(),
        base_url: "http://127.0.0.1:1".into(),
        remote: None,
    };
    let mut service = Service::default();
    let running = service
        .dispatch_scoped(Domain::Antenna, Scope::Rfic, input('c', plain()), selection, ORIGIN)
        .unwrap();
    assert_eq!(running["status"], "running");
    assert_eq!(running["edits_accepted_by_assistant"], 0);
    assert_eq!(running["proposal_contract"]["surface"], "design");
    let start = Instant::now();
    while service.active.is_some() {
        service.poll();
        assert!(start.elapsed() < Duration::from_secs(60));
        thread::sleep(Duration::from_millis(5));
    }
    let ended = service
        .get_scoped(Domain::Antenna, Scope::Rfic, &"c".repeat(32), ORIGIN)
        .unwrap();
    assert_ne!(ended["status"], "running");
    assert_eq!(ended["edit"], Value::Null);
    assert_eq!(ended["edits_accepted_by_assistant"], 0);
    assert_eq!(ended["geometry_mutations"], 0);
    assert!(assistant_core::verify(Surface::Design, &ended).is_ok());
}
