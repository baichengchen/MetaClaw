use metaclaw_hfss::native::resource_config::{parse, restore};

fn fixture() -> String {
    r#"<?xml version='1.0'?><!-- preserve -->
<REG><KEY ObjectName='Desktop'><KEYS>
<KEY ObjectName='ActiveDSOConfigurations'><VALUES><VALUE ObjectName='HFSS' Value='selected' Keep='yes'/></VALUES></KEY>
<KEY ObjectName='DSOConfigurationsEx'><KEYS><KEY ObjectName='HFSS'><VALUES>
<VALUE ObjectName='old &amp; &quot;quoted&quot; &apos;x&apos;' Value='old body'/><VALUE ObjectName='selected' Value='new&#10;body'/>
</VALUES></KEY></KEYS></KEY><KEY ObjectName='other'><VALUES><VALUE ObjectName='data' Value='untouched'/></VALUES></KEY>
</KEYS></KEY></REG>"#.into()
}
#[test]
fn repair_retains_exact_bytes_quote_entities_and_named_bodies() {
    let x = fixture();
    let previous = "old & \"quoted\" 'x'";
    let after = restore(x.as_bytes(), "selected", previous).unwrap();
    assert_eq!(
        String::from_utf8(after.clone()).unwrap(),
        x.replace(
            "Value='selected'",
            "Value='old &amp; \"quoted\" &apos;x&apos;'"
        )
    );
    let a = parse(x.as_bytes(), "selected").unwrap();
    let b = parse(&after, "selected").unwrap();
    assert_eq!(b.active, previous);
    assert_eq!(a.named, b.named);
    assert_eq!(a.unrelated, b.unrelated);
    assert_eq!(a.named["selected"], "new\nbody");
}
#[test]
fn rejects_ambiguous_missing_or_unsafe_xml() {
    let x = fixture();
    for y in [
        x.replace("ObjectName='Desktop'", "ObjectName='Other'"),
        x.replace("Value='selected'", "Value='missing'"),
        x.replace(
            "<VALUE ObjectName='selected' Value='new&#10;body'/>",
            "<VALUE ObjectName='selected' Value='one'/><VALUE ObjectName='selected' Value='two'/>",
        ),
        x.replace("<REG>", "<!DOCTYPE REG [<!ENTITY x 'bad'>]><REG>"),
        x.replace("<REG>", "<REG xmlns='urn:unexpected'>"),
        x.replace("Value='selected'", "Value='selected' Value='other'"),
    ] {
        assert!(parse(y.as_bytes(), "selected").is_err(), "{y}");
    }
    assert!(parse(b"\xff\xfe", "selected").is_err());
    assert!(restore(x.as_bytes(), "wrong", "old").is_err());
}
#[test]
fn significant_unrelated_changes_differ_but_added_selected_body_is_excluded() {
    let x = fixture();
    let a = parse(x.as_bytes(), "selected").unwrap();
    let y = x
        .replace("<VALUE ObjectName='selected' Value='new&#10;body'/>", "")
        .replace(
            "Value='selected'",
            "Value='old &amp; &quot;quoted&quot; &apos;x&apos;'",
        );
    assert_eq!(
        a.unrelated,
        parse(y.as_bytes(), "selected").unwrap().unrelated
    );
    let y = x.replace("Value='untouched'", "Value='changed'");
    assert_ne!(
        a.unrelated,
        parse(y.as_bytes(), "selected").unwrap().unrelated
    );
    let y = x.replace("<!-- preserve -->", "<!-- changed nonsemantic comment -->");
    assert_eq!(
        a.unrelated,
        parse(y.as_bytes(), "selected").unwrap().unrelated
    );
}

#[test]
#[ignore = "exports bounded synthetic fixtures for the original Python algorithm differential; no vendor"]
fn emit_original_resource_config_cases() {
    let x = fixture();
    let cases = vec![
        ("single_quote", x.clone()),
        ("double_quote", x.replace('\'', "\"")),
        ("crlf", x.replace('\n', "\r\n")),
        ("unicode", x.replace("untouched", "café λ 中文")),
        (
            "meaningful_text",
            x.replace(
                "<VALUES><VALUE ObjectName='data'",
                "<VALUES>before<VALUE ObjectName='data'",
            )
            .replace(
                "Value='untouched'/></VALUES>",
                "Value='untouched'/>after</VALUES>",
            ),
        ),
        (
            "comments",
            x.replace("Value='untouched'/>", "Value='untouched'/><!--same-->"),
        ),
        (
            "unrelated_active_name",
            x.replace("<REG>", "<REG><VALUE ObjectName='HFSS' Value='unrelated'/>"),
        ),
        (
            "attribute_whitespace",
            x.replace("Value='selected'", "Value \n = 'selected'"),
        ),
    ];
    let rows:Vec<_>=cases.into_iter().map(|(name,x)| {
        let c=parse(x.as_bytes(),"selected").unwrap();
        let repaired=restore(x.as_bytes(),"selected","old & \"quoted\" 'x'").unwrap();
        serde_json::json!({"name":name,"xml":x,"selected":"selected","previous":"old & \"quoted\" 'x'","active":c.active,"named":c.named,"projection":c.unrelated,"repaired":String::from_utf8(repaired).unwrap()})
    }).collect();
    let path = std::env::var("METACLAW_RESOURCE_CONFIG_CASES").expect("explicit output path");
    use std::io::Write;
    let mut out = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .unwrap();
    out.write_all(serde_json::to_string_pretty(&rows).unwrap().as_bytes())
        .unwrap();
    out.sync_all().unwrap();
}
