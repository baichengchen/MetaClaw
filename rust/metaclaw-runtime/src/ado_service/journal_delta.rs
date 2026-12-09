//! Structural journal changes. Every changed value carries its exact prior
//! value or container shape; replay never guesses a missing base.
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{collections::BTreeMap, io::Write};

/// Count the exact bytes emitted by the same serde_json serializer used for
/// journal bounds, without allocating a second complete encoded record.
pub(super) fn serialized_size<T: Serialize + ?Sized>(value: &T) -> Result<u64, String> {
    struct Counter(u64);
    impl Write for Counter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0 = self
                .0
                .checked_add(bytes.len() as u64)
                .ok_or_else(|| std::io::Error::other("Journal serialized size overflow"))?;
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut counter = Counter(0);
    serde_json::to_writer(&mut counter, value).map_err(|e| e.to_string())?;
    Ok(counter.0)
}

#[derive(Default, Debug)]
pub(super) struct SizeChange {
    removed: u64,
    added: u64,
}
impl SizeChange {
    fn account(&mut self, removed: u64, added: u64) -> Result<(), String> {
        self.removed = self
            .removed
            .checked_add(removed)
            .ok_or("Journal removed size overflow")?;
        self.added = self
            .added
            .checked_add(added)
            .ok_or("Journal added size overflow")?;
        Ok(())
    }
    pub(super) fn total(self, before: u64) -> Result<u64, String> {
        before
            .checked_sub(self.removed)
            .and_then(|n| n.checked_add(self.added))
            .ok_or_else(|| "Journal reconstructed size overflow or underflow".into())
    }
}

pub(super) fn member_size(key: &str, value: &Value) -> Result<u64, String> {
    let key_size = serialized_size(key)?;
    let value_size = serialized_size(value)?;
    key_size
        .checked_add(1)
        .and_then(|n| n.checked_add(value_size))
        .ok_or_else(|| "Journal object member size overflow".into())
}

fn commas(length: usize) -> u64 {
    length.saturating_sub(1) as u64
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum Delta {
    Same,
    Replace {
        before: Value,
        after: Value,
    },
    Object {
        removed: BTreeMap<String, Value>,
        changed: BTreeMap<String, Delta>,
        added: BTreeMap<String, Value>,
    },
    Array {
        before_len: usize,
        changed: BTreeMap<String, Delta>,
        removed_tail: Vec<Value>,
        appended: Vec<Value>,
    },
}
impl Delta {
    pub(super) fn between(before: &Value, after: &Value) -> Self {
        if before == after {
            return Self::Same;
        }
        match (before, after) {
            (Value::Object(a), Value::Object(b)) => Self::Object {
                removed: a
                    .iter()
                    .filter(|(k, _)| !b.contains_key(*k))
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect(),
                changed: b
                    .iter()
                    .filter_map(|(k, v)| {
                        a.get(k)
                            .filter(|old| *old != v)
                            .map(|old| (k.clone(), Self::between(old, v)))
                    })
                    .collect(),
                added: b
                    .iter()
                    .filter(|(k, _)| !a.contains_key(*k))
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect(),
            },
            (Value::Array(a), Value::Array(b)) => Self::Array {
                before_len: a.len(),
                changed: a
                    .iter()
                    .zip(b)
                    .enumerate()
                    .filter(|(_, (a, b))| a != b)
                    .map(|(i, (a, b))| (i.to_string(), Self::between(a, b)))
                    .collect(),
                removed_tail: if b.len() < a.len() {
                    a[b.len()..].to_vec()
                } else {
                    vec![]
                },
                appended: if b.len() > a.len() {
                    b[a.len()..].to_vec()
                } else {
                    vec![]
                },
            },
            _ => Self::Replace {
                before: before.clone(),
                after: after.clone(),
            },
        }
    }
    pub(super) fn apply_counted(self, base: &mut Value) -> Result<SizeChange, String> {
        let mut change = SizeChange::default();
        self.apply_inner(base, &mut change)?;
        Ok(change)
    }
    fn apply_inner(self, base: &mut Value, size: &mut SizeChange) -> Result<(), String> {
        match self {
            Self::Same => {}
            Self::Replace { before, after } => {
                if *base != before {
                    return Err("Journal delta prior value differs".into());
                }
                // Value equality permits differently serialized floating zero
                // witnesses; count the bytes actually removed from the base.
                size.account(serialized_size(base)?, serialized_size(&after)?)?;
                *base = after;
            }
            Self::Object {
                removed,
                changed,
                added,
            } => {
                let object = base
                    .as_object_mut()
                    .ok_or("Journal delta object base differs")?;
                let original_length = object.len();
                for (key, value) in removed {
                    if object.get(&key) != Some(&value)
                        || changed.contains_key(&key)
                        || added.contains_key(&key)
                    {
                        return Err("Journal delta removal base differs".into());
                    }
                    size.account(
                        member_size(
                            &key,
                            object.get(&key).ok_or("Journal delta removed key absent")?,
                        )?,
                        0,
                    )?;
                    object.remove(&key);
                }
                for (key, delta) in changed {
                    if added.contains_key(&key) {
                        return Err("Journal delta duplicate object operation".into());
                    }
                    delta.apply_inner(
                        object
                            .get_mut(&key)
                            .ok_or("Journal delta changed key absent")?,
                        size,
                    )?;
                }
                for (key, value) in added {
                    size.account(0, member_size(&key, &value)?)?;
                    if object.insert(key, value).is_some() {
                        return Err("Journal delta added key already exists".into());
                    }
                }
                size.account(commas(original_length), commas(object.len()))?;
            }
            Self::Array {
                before_len,
                changed,
                removed_tail,
                appended,
            } => {
                let array = base
                    .as_array_mut()
                    .ok_or("Journal delta array base differs")?;
                if array.len() != before_len
                    || removed_tail.len() > before_len
                    || (!removed_tail.is_empty() && !appended.is_empty())
                {
                    return Err("Journal delta array shape differs".into());
                }
                let retained = before_len - removed_tail.len();
                if array[retained..] != removed_tail {
                    return Err("Journal delta removed tail differs".into());
                }
                for (key, delta) in changed {
                    let index = key
                        .parse::<usize>()
                        .map_err(|_| "Journal delta array index invalid")?;
                    if index.to_string() != key {
                        return Err("Journal delta array index is not canonical".into());
                    }
                    if index >= retained {
                        return Err("Journal delta array index outside retained base".into());
                    }
                    delta.apply_inner(&mut array[index], size)?;
                }
                for value in &array[retained..] {
                    size.account(serialized_size(value)?, 0)?;
                }
                for value in &appended {
                    size.account(0, serialized_size(value)?)?;
                }
                array.truncate(retained);
                array.extend(appended);
                size.account(commas(before_len), commas(array.len()))?;
            }
        }
        Ok(())
    }
}
