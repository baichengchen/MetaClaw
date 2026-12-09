//! Role-specific bounded JSON reader. The input limit is never widened for results.
use super::{Error, Result, invalid};
use serde::de::{self, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Number, Value};
use std::{fmt, path::Path};
#[derive(Clone, Copy)]
pub enum Role {
    Input,
    Result,
}
impl Role {
    pub fn limit(self) -> u64 {
        match self {
            Self::Input => 4 << 20,
            Self::Result => 256 << 20,
        }
    }
}
struct Unique(Value);
impl<'de> Deserialize<'de> for Unique {
    fn deserialize<D: Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Unique;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("finite JSON without duplicate keys")
            }
            fn visit_bool<E: de::Error>(self, v: bool) -> std::result::Result<Unique, E> {
                Ok(Unique(Value::Bool(v)))
            }
            fn visit_i64<E: de::Error>(self, v: i64) -> std::result::Result<Unique, E> {
                Ok(Unique(Value::Number(v.into())))
            }
            fn visit_u64<E: de::Error>(self, v: u64) -> std::result::Result<Unique, E> {
                Ok(Unique(Value::Number(v.into())))
            }
            fn visit_f64<E: de::Error>(self, v: f64) -> std::result::Result<Unique, E> {
                Number::from_f64(v)
                    .map(|n| Unique(Value::Number(n)))
                    .ok_or_else(|| E::custom("nonfinite JSON"))
            }
            fn visit_str<E: de::Error>(self, v: &str) -> std::result::Result<Unique, E> {
                Ok(Unique(Value::String(v.into())))
            }
            fn visit_string<E: de::Error>(self, v: String) -> std::result::Result<Unique, E> {
                Ok(Unique(Value::String(v)))
            }
            fn visit_none<E: de::Error>(self) -> std::result::Result<Unique, E> {
                Ok(Unique(Value::Null))
            }
            fn visit_unit<E: de::Error>(self) -> std::result::Result<Unique, E> {
                Ok(Unique(Value::Null))
            }
            fn visit_seq<A: SeqAccess<'de>>(
                self,
                mut a: A,
            ) -> std::result::Result<Unique, A::Error> {
                let mut v = Vec::new();
                while let Some(x) = a.next_element::<Unique>()? {
                    v.push(x.0);
                }
                Ok(Unique(Value::Array(v)))
            }
            fn visit_map<A: MapAccess<'de>>(
                self,
                mut a: A,
            ) -> std::result::Result<Unique, A::Error> {
                let mut v = Map::new();
                while let Some(key) = a.next_key::<String>()? {
                    if v.contains_key(&key) {
                        return Err(de::Error::custom("duplicate JSON key"));
                    }
                    v.insert(key, a.next_value::<Unique>()?.0);
                }
                Ok(Unique(Value::Object(v)))
            }
        }
        d.deserialize_any(V)
    }
}
pub fn decode(bytes: &[u8], role: Role) -> Result<Value> {
    if bytes.len() as u64 > role.limit() {
        return Err(Error::Budget);
    }
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    i += 2;
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
        } else if bytes[i] == b'-' || bytes[i].is_ascii_digit() {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_digit() || b".eE+-".contains(&bytes[i])) {
                i += 1;
            }
            let token = std::str::from_utf8(&bytes[start..i]).map_err(|_| invalid("JSON UTF8"))?;
            let v: f64 = token.parse().map_err(|_| invalid("JSON number"))?;
            let mantissa = token.split(['e', 'E']).next().unwrap_or("");
            if !v.is_finite() || (v == 0. && mantissa.bytes().any(|c| (b'1'..=b'9').contains(&c))) {
                return Err(Error::NonFinite);
            }
        } else {
            i += 1;
        }
    }
    let mut d = serde_json::Deserializer::from_slice(bytes);
    let v = Unique::deserialize(&mut d).map_err(|e| invalid(&e.to_string()))?;
    d.end().map_err(|e| invalid(&e.to_string()))?;
    Ok(v.0)
}
pub fn read(path: &Path, role: Role) -> Result<Value> {
    let size = std::fs::metadata(path)
        .map_err(|e| invalid(&format!("JSON I/O metadata: {e}")))?
        .len();
    if size > role.limit() {
        return Err(Error::Budget);
    }
    let bytes = std::fs::read(path).map_err(|e| invalid(&format!("JSON I/O read: {e}")))?;
    decode(&bytes, role)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roles_are_distinct_without_input_widening() {
        let mut bytes = vec![b' '; (4 << 20) + 1];
        bytes[0] = b'{';
        bytes[1] = b'}';
        assert!(matches!(decode(&bytes, Role::Input), Err(Error::Budget)));
        assert_eq!(decode(&bytes, Role::Result).unwrap(), serde_json::json!({}));
        assert_eq!(Role::Result.limit(), 256 << 20);
    }
    #[test]
    fn duplicates_nonfinite_underflow_refuse() {
        for s in [
            br#"{"a":1,"a":2}"#.as_slice(),
            br#"{"a":1e-999}"#,
            br#"{"a":1e999}"#,
        ] {
            assert!(decode(s, Role::Input).is_err());
        }
        assert!(decode(br#"{"s":"1e-999","zero":0e-999}"#, Role::Input).is_ok());
    }
    #[test]
    fn oversize_result_refuses_before_read() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tmp")
            .join(format!("bfq-role-bound-{}.json", std::process::id()));
        {
            let f = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
                .unwrap();
            f.set_len(Role::Result.limit() + 1).unwrap();
        }
        let result = read(&path, Role::Result);
        std::fs::remove_file(path).unwrap();
        assert!(matches!(result, Err(Error::Budget)));
    }
}
