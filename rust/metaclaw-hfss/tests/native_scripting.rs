use metaclaw_hfss::native::scripting::{NativeValue, decode, encode_args};
use serde_json::{Value, json};
#[test]
fn vendor_argument_tokens() {
    assert_eq!(
        encode_args(&[json!("abc"), json!(true), json!([1, "é"])]).unwrap(),
        "3\n8:3,abc\n11:1\n27:2\n3:1\n8:2,é"
    );
    assert_eq!(encode_args(&[]).unwrap(), "");
}
#[test]
fn preserves_empty_scalar() {
    assert_eq!(decode("8:0,").unwrap(), NativeValue::Value(json!("")));
    assert_eq!(decode("0:").unwrap(), NativeValue::Value(Value::Null));
}
#[test]
fn parses_length_bound_newlines() {
    assert_eq!(
        decode("8:3,a\nb").unwrap(),
        NativeValue::Value(json!("a\nb"))
    );
}
#[test]
fn parses_object_roster() {
    assert_eq!(
        decode("9:3,0,2\n4,Name\n4,Quit").unwrap(),
        NativeValue::Object {
            id: 3,
            property_server: false,
            methods: vec!["Name".into(), "Quit".into()]
        }
    );
}
#[test]
fn parses_heterogeneous_array() {
    assert_eq!(
        decode("27:3\n8:3,abc\n5:1.25\n11:0").unwrap(),
        NativeValue::Value(json!(["abc", 1.25, false]))
    );
}
#[test]
fn parses_uniform_array() {
    assert_eq!(
        decode("27:2,5\n1.2\n3.4").unwrap(),
        NativeValue::Value(json!([1.2, 3.4]))
    );
}
#[test]
fn rejects_truncation_and_trailing() {
    for value in [
        "8:100,a",
        "8:1,é",
        "9:-1,0,0",
        "27:2\n3:1",
        "3:1ignored",
        "9:3,2,0",
        "99:0",
        "10:failure",
    ] {
        assert!(decode(value).is_err(), "{value}");
    }
}
#[test]
fn rejects_arbitrary_objects_nul() {
    assert!(encode_args(&[json!({"Analyze":true})]).is_err());
    assert!(encode_args(&[json!("bad\0value")]).is_err());
}
#[test]
fn roundtrip_bounded_values() {
    for value in [
        json!(false),
        json!(123),
        json!(-123),
        json!(1.125),
        json!("a\n,b:é"),
        json!([1, 2, ["x", true]]),
    ] {
        let args = encode_args(std::slice::from_ref(&value)).unwrap();
        let native = args.strip_prefix("1\n").unwrap();
        assert_eq!(decode(native).unwrap(), NativeValue::Value(value));
    }
}
