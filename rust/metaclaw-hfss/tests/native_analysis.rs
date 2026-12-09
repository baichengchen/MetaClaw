use metaclaw_contracts::{ApiError, ErrorCode};
use metaclaw_hfss::{
    Command, NativeStatus, Operation,
    native::{analysis::Admission, extract},
};
use serde_json::json;
fn command() -> Command {
    let mut c = Command::new(Operation::SolveFresh, "request", "solve", "session");
    c.payload_ref = Some("payload.json".into());
    c.expected_source_sha256 = Some("1".repeat(64));
    c.expected_model_sha256 = Some("2".repeat(64));
    c.output_scope_sha256 = Some("3".repeat(64));
    c
}
#[test]
fn analyze_admission_requires_explicit_authorization_owned_pid_and_bounded_setup() {
    let c = command();
    assert!(Admission::from_owned_command(&c, "Setup1", 42, false, 60, 30).is_err());
    assert!(Admission::from_owned_command(&c, "Setup1", 0, true, 60, 30).is_err());
    assert!(Admission::from_owned_command(&c, "Setup1", 42, true, 14401, 30).is_err());
    assert!(Admission::from_owned_command(&c, "Setup1", 42, true, 60, 0).is_err());
    assert!(Admission::from_owned_command(&c, "foreign/setup", 42, true, 60, 30).is_err());
    assert!(Admission::from_owned_command(&c, "Setup1", 42, true, 60, 30).is_ok());
    let mut wrong = c;
    wrong.operation = Operation::Extract;
    assert!(Admission::from_owned_command(&wrong, "Setup1", 42, true, 60, 30).is_err());
}
#[test]
fn extraction_failure_never_claims_unlaunched_after_dispatch() {
    let mut c = command();
    c.operation = Operation::Extract;
    let err = || ApiError::new(ErrorCode::NativeFailure, "fixture failure");
    assert_eq!(
        extract::failure(&c, None, false, err()).native_status,
        NativeStatus::NotRun
    );
    assert_eq!(
        extract::failure(&c, None, true, err()).native_status,
        NativeStatus::Unknown
    );
    let native = json!({"command":c,"cancellation_observed":true,"cleanup":{"vendor_quit_acknowledged":true,"owned_process_tree":{"active_job_processes":0,"child_exited":true}}});
    let r = extract::failure(&c, Some(&native), true, err());
    assert_eq!(r.native_status, NativeStatus::Cancelled);
    assert!(r.cleanup_assessment().cleanup_verified);
    assert!(r.artifacts.is_empty());
    assert!(r.original_solve_id.is_none());
}
