use super::*;
use std::sync::atomic::{AtomicU64, Ordering};
static SEQ: AtomicU64 = AtomicU64::new(0);
struct Fixture {
    root: PathBuf,
    journal: Journal,
    input: Input,
    authority: TestAuthority,
}
struct TestAuthority {
    empty: bool,
    abandoned: bool,
}
impl Authority for TestAuthority {
    fn empty_inventory(&self) -> Result<Value> {
        if self.empty {
            Ok(json!({"test_fixture":true,"aedt_family":[]}))
        } else {
            Err("Fixture inventory not empty".into())
        }
    }
    fn abandoned(&self) -> bool {
        self.abandoned
    }
}
fn acf(selected: &str) -> String {
    format!(
        "$begin 'DSOConfig'\nConfigName='{selected}'\nDesignType='HFSS'\n$begin 'DSOMachineInfo'\nMachineName='localhost'\nNumEngines=1\nNumCores=4\nIsEnabled=true\nRAMPercent=90\nNumJobCores=0\nNumGPUs=0\nUseAutoSettings=false\nNumVariationsToDistribute=1\n$end 'DSOMachineInfo'\n$end 'DSOConfig'\n"
    )
}
fn escaped(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('\'', "&apos;")
        .replace('"', "&quot;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('\r', "&#13;")
        .replace('\n', "&#10;")
}
fn xml(active: &str, selected: bool) -> Vec<u8> {
    format!("<?xml version='1.0' encoding='utf-8'?>\r\n<!-- retained -->\n<Registry><KEY ObjectName='Desktop'><KEYS><KEY ObjectName='ActiveDSOConfigurations'><VALUES><VALUE Other='keep' ObjectName='HFSS' Value='{}'/></VALUES></KEY><KEY ObjectName='DSOConfigurationsEx'><KEYS><KEY ObjectName='HFSS'><VALUES><VALUE ObjectName='Original' Value='original body'/>{}</VALUES></KEY></KEYS></KEY><KEY ObjectName='Unrelated'><VALUES><VALUE ObjectName='setting' Value='x'/></VALUES></KEY></KEYS></KEY></Registry>",escaped(active),if selected{format!("<VALUE ObjectName='p0sweep_test' Value='{}'/>",escaped(&acf("p0sweep_test")))}else{String::new()}).into_bytes()
}
impl Fixture {
    fn new() -> Self {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp/hfss-journal-tests")
            .join(format!(
                "{}-{}-{}",
                std::process::id(),
                now().unwrap(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            ));
        fs::create_dir_all(root.join("attempt")).unwrap();
        let root = fs::canonicalize(root).unwrap();
        let config = root.join("user.XML");
        fs::write(&config, xml("Original", false)).unwrap();
        let acf_file = root.join("attempt/selected.acf");
        fs::write(&acf_file, acf("p0sweep_test")).unwrap();
        fs::write(root.join("attempt/lease.json"), b"{\"owned_fixture\":true}").unwrap();
        fs::write(
            root.join("attempt/license.json"),
            b"{\"license_fixture\":true}",
        )
        .unwrap();
        let journal = Journal::open(&root.join("journal")).unwrap();
        let input = Input {
            transaction_id: "txn01".into(),
            attempt_root: root.join("attempt"),
            user_config: config,
            selected_config: "p0sweep_test".into(),
            source_binding: json!({"request":"frozen fixture","worker":"inert"}),
            acf_file,
        };
        Self {
            root,
            journal,
            input,
            authority: TestAuthority {
                empty: true,
                abandoned: false,
            },
        }
    }
    fn begin(&self) -> PathBuf {
        self.journal
            .begin_inner(&self.authority, self.input.clone())
            .unwrap()
    }
    fn arm(&self) {
        self.try_arm(&self.root.join("attempt/lease.json")).unwrap();
    }
    fn try_arm(&self, lease: &Path) -> Result<()> {
        self.journal.arm_inner(
            &self.authority,
            "txn01",
            lease,
            &self.root.join("attempt/license.json"),
            json!({"executable":"inert fixture","argv":[]}),
        )
    }
    fn active(&self) {
        fs::write(&self.input.user_config, xml("p0sweep_test", true)).unwrap();
    }
    fn reconcile(&self) -> Decision {
        self.journal
            .reconcile_inner(&self.authority, &self.input.user_config)
            .unwrap()
    }
    fn cleanup(self) {
        assert!(
            self.root.starts_with(
                fs::canonicalize(
                    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tmp/hfss-journal-tests")
                )
                .unwrap()
            )
        );
        fs::remove_dir_all(self.root).unwrap();
    }
}
#[test]
fn actual_atomic_recovery_changes_only_active_span_then_requires_fresh_invocation() {
    let f = Fixture::new();
    let p = f.begin();
    f.arm();
    f.active();
    let before = read(&f.input.user_config).unwrap();
    let expected = config::restore(&before, "p0sweep_test", "Original").unwrap();
    let result = f.reconcile();
    assert_eq!(result.status, "recovered");
    assert_eq!(result.mutated, Some(true));
    assert!(!result.launch_permitted);
    assert_eq!(read(&f.input.user_config).unwrap(), expected);
    assert_eq!(read(&p.join("recovery/before.XML")).unwrap(), before);
    assert!(
        config::parse(&expected, "p0sweep_test")
            .unwrap()
            .named
            .contains_key("p0sweep_test")
    );
    assert_eq!(f.reconcile().status, "clean");
    f.cleanup();
}
#[test]
fn restored_before_terminal_is_reconciled_without_mutation_or_launch() {
    let f = Fixture::new();
    f.begin();
    f.arm();
    fs::write(&f.input.user_config, xml("Original", true)).unwrap();
    let r = f.reconcile();
    assert_eq!(r.status, "already_restored");
    assert_eq!(r.mutated, Some(false));
    assert!(!r.launch_permitted);
    f.cleanup();
}
#[test]
fn interruption_after_publication_completes_terminal_from_exact_recovery_bytes() {
    let f = Fixture::new();
    let p = f.begin();
    f.arm();
    f.active();
    let r = p.join("recovery");
    fs::create_dir(&r).unwrap();
    let before = read(&f.input.user_config).unwrap();
    let after = config::restore(&before, "p0sweep_test", "Original").unwrap();
    write_new(&r.join("before.XML"), &before).unwrap();
    write_new(&r.join("after.XML"), &after).unwrap();
    fs::write(&f.input.user_config, &after).unwrap();
    let d = f.reconcile();
    assert_eq!(d.status, "already_restored");
    assert!(p.join("TERMINAL.json").exists());
    f.cleanup();
}
#[test]
fn unarmed_active_partial_recovery_and_altered_semantics_fail_without_mutation() {
    for kind in [
        "unarmed",
        "partial",
        "changed_previous",
        "changed_unrelated",
        "changed_selected",
        "corrupt_lease",
        "corrupt_license",
        "unknown_entry",
    ] {
        let f = Fixture::new();
        let p = f.begin();
        if kind != "unarmed" {
            f.arm();
        }
        f.active();
        match kind {
            "partial" => {
                fs::create_dir(p.join("recovery")).unwrap();
            }
            "changed_previous" | "changed_unrelated" | "changed_selected" => {
                let raw = String::from_utf8(read(&f.input.user_config).unwrap()).unwrap();
                let (from, to) = match kind {
                    "changed_previous" => ("original body", "different body"),
                    "changed_unrelated" => ("Value='x'", "Value='z'"),
                    _ => ("NumCores=4", "NumCores=8"),
                };
                fs::write(&f.input.user_config, raw.replace(from, to)).unwrap();
            }
            "corrupt_lease" => {
                fs::write(f.root.join("attempt/lease.json"), b"changed").unwrap();
            }
            "corrupt_license" => {
                fs::write(f.root.join("attempt/license.json"), b"changed").unwrap();
            }
            "unknown_entry" => {
                fs::write(p.join("strange.json"), b"{}").unwrap();
            }
            _ => (),
        }
        let before = read(&f.input.user_config).unwrap();
        let d = f.reconcile();
        assert_eq!(d.status, "blocked", "{kind}");
        assert!(!d.launch_permitted);
        assert_eq!(d.mutated, None);
        assert_eq!(read(&f.input.user_config).unwrap(), before);
        f.cleanup();
    }
}
#[test]
fn unsafe_authority_is_rejected_before_host_configuration_access() {
    let mut f = Fixture::new();
    f.authority.empty = false;
    assert!(
        f.journal
            .begin_inner(&f.authority, f.input.clone())
            .is_err()
    );
    assert!(
        f.journal
            .reconcile_inner(&f.authority, &f.root.join("missing.XML"))
            .is_err()
    );
    assert!(
        bounded_entries(&f.journal.root.join("transactions"))
            .unwrap()
            .is_empty()
    );
    f.cleanup();
}
#[test]
fn abandoned_mutex_never_arms_or_launches_on_its_reconciliation() {
    let mut f = Fixture::new();
    f.authority.abandoned = true;
    assert!(
        f.journal
            .begin_inner(&f.authority, f.input.clone())
            .is_err()
    );
    let r = f.reconcile();
    assert!(r.accepted_host_state && !r.launch_permitted);
    f.cleanup();
}
#[test]
fn partial_intent_legacy_transaction_and_unjournaled_active_are_blocking() {
    for kind in ["partial", "legacy", "unjournaled"] {
        let f = Fixture::new();
        if kind == "unjournaled" {
            f.active();
        } else {
            let p = f.journal.root.join("transactions/old");
            fs::create_dir(&p).unwrap();
            if kind == "legacy" {
                fs::write(p.join("intent.yaml"), b"schema: original-python-v2").unwrap();
            }
        }
        assert_eq!(f.reconcile().status, "blocked");
        assert!(
            f.journal
                .begin_inner(&f.authority, f.input.clone())
                .is_err()
        );
        f.cleanup();
    }
}
#[test]
fn identical_bytes_with_replaced_file_identity_cannot_arm() {
    let f = Fixture::new();
    f.begin();
    let raw = read(&f.input.user_config).unwrap();
    let alternate = f.root.join("replacement.XML");
    fs::write(&alternate, &raw).unwrap();
    fs::remove_file(&f.input.user_config).unwrap();
    fs::rename(alternate, &f.input.user_config).unwrap();
    assert!(
        f.try_arm(&f.root.join("attempt/lease.json"))
            .unwrap_err()
            .contains("identity")
    );
    f.cleanup();
}
#[test]
fn arm_rejects_external_lease_changed_acf_and_repeated_dispatch() {
    let f = Fixture::new();
    f.begin();
    let outside = f.root.join("other.json");
    fs::write(&outside, b"{}").unwrap();
    assert!(f.try_arm(&outside).is_err());
    fs::write(
        &f.input.acf_file,
        acf("p0sweep_test").replace("NumCores=4", "NumCores=8"),
    )
    .unwrap();
    assert!(f.try_arm(&f.root.join("attempt/lease.json")).is_err());
    fs::write(&f.input.acf_file, acf("p0sweep_test")).unwrap();
    f.arm();
    assert!(f.try_arm(&f.root.join("attempt/lease.json")).is_err());
    f.cleanup();
}
#[test]
fn terminal_corruption_and_invalid_transaction_paths_do_not_admit_new_work() {
    let f = Fixture::new();
    let p = f.begin();
    assert!(f.journal.load("../txn01").is_err());
    f.arm();
    f.reconcile();
    fs::write(p.join("TERMINAL.json"), b"{}").unwrap();
    assert_eq!(f.reconcile().status, "blocked");
    f.cleanup();
}
#[test]
fn complete_original_vendor_roster_case_insensitive() {
    for n in [
        "ansysedt.exe",
        "ansysedtsv.exe",
        "HF3D.EXE",
        "hfsscomengine.exe",
    ] {
        assert!(windows::is_vendor(n));
    }
    assert!(!windows::is_vendor("not_ansysedt.exe"));
}
