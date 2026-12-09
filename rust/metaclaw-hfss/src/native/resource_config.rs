//! Bounded readback and byte-preserving repair of AEDT's user configuration.
//! This module does not read a host file or grant permission to mutate one.
use roxmltree::{Document, Node, ParsingOptions};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, ops::Range};

pub const MAX_BYTES: usize = 16 * 1024 * 1024;
const MAX_DEPTH: usize = 128;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Projection {
    tag: String,
    attributes: BTreeMap<String, String>,
    text: Option<String>,
    tail: Option<String>,
    children: Vec<Projection>,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Configuration {
    pub active: String,
    pub named: BTreeMap<String, String>,
    pub unrelated: Projection,
    active_span: Range<usize>,
    quote: u8,
}
fn one<'a, 'input>(nodes: Vec<Node<'a, 'input>>, role: &str) -> Result<Node<'a, 'input>, String> {
    if nodes.len() != 1 {
        return Err(format!("Exactly one {role} required"));
    }
    Ok(nodes[0])
}
fn children<'a, 'input>(
    nodes: Vec<Node<'a, 'input>>,
    tag: &str,
    name: Option<&str>,
) -> Vec<Node<'a, 'input>> {
    nodes
        .into_iter()
        .flat_map(|n| n.children())
        .filter(|n| {
            n.has_tag_name(tag) && name.is_none_or(|v| n.attribute("ObjectName") == Some(v))
        })
        .collect()
}
fn significant(s: Option<&str>) -> Option<String> {
    s.filter(|s| !s.trim().is_empty()).map(str::to_owned)
}
fn projection(
    node: Node<'_, '_>,
    active: Node<'_, '_>,
    selected: Option<Node<'_, '_>>,
    depth: usize,
) -> Result<Projection, String> {
    if depth > MAX_DEPTH {
        return Err("User configuration nesting exceeds bound".into());
    }
    let mut attributes: BTreeMap<_, _> = node
        .attributes()
        .map(|a| (a.name().to_owned(), a.value().to_owned()))
        .collect();
    if node == active {
        attributes.insert("Value".into(), "__METAMAXWELL_ACTIVE_HFSS_CONFIG__".into());
    }
    // ElementTree's projection ignores comments/PI but retains meaningful text
    // and tail. Join adjacent text interrupted by comments for the same meaning.
    let leading: String = node
        .children()
        .take_while(|n| !n.is_element())
        .filter(|n| n.is_text())
        .filter_map(|n| n.text())
        .collect();
    let tail: String = node
        .next_siblings()
        .skip(1)
        .take_while(|n| !n.is_element())
        .filter(|n| n.is_text())
        .filter_map(|n| n.text())
        .collect();
    Ok(Projection {
        tag: node.tag_name().name().into(),
        attributes,
        text: significant(Some(&leading)),
        tail: significant(Some(&tail)),
        children: node
            .children()
            .filter(|n| n.is_element() && Some(*n) != selected)
            .map(|n| projection(n, active, selected, depth + 1))
            .collect::<Result<_, _>>()?,
    })
}
pub fn parse(bytes: &[u8], selected: &str) -> Result<Configuration, String> {
    if bytes.is_empty() || bytes.len() > MAX_BYTES {
        return Err("Bounded nonempty user configuration required".into());
    }
    let text = std::str::from_utf8(bytes).map_err(|_| "UTF-8 user configuration required")?;
    let doc = Document::parse_with_options(
        text,
        ParsingOptions {
            allow_dtd: false,
            nodes_limit: 100_000,
            ..Default::default()
        },
    )
    .map_err(|e| format!("Invalid user configuration XML: {e}"))?;
    if doc.descendants().any(|n| {
        n.is_element()
            && (n.tag_name().namespace().is_some()
                || n.attributes().any(|a| a.namespace().is_some()))
    }) {
        return Err("Namespaced user configuration is not admitted".into());
    }
    let desktop = one(
        doc.descendants()
            .filter(|n| n.has_tag_name("KEY") && n.attribute("ObjectName") == Some("Desktop"))
            .collect(),
        "Desktop key",
    )?;
    let active = one(
        children(
            children(
                children(
                    children(vec![desktop], "KEYS", None),
                    "KEY",
                    Some("ActiveDSOConfigurations"),
                ),
                "VALUES",
                None,
            ),
            "VALUE",
            Some("HFSS"),
        ),
        "active HFSS value",
    )?;
    let active_attr = active
        .attribute_node("Value")
        .ok_or("Active value attribute missing")?;
    let active_name = active_attr.value();
    if active_name.is_empty() || active_name.chars().any(char::is_control) {
        return Err("Invalid active configuration name".into());
    }
    let values = one(
        children(
            children(
                children(
                    children(vec![desktop], "KEYS", None),
                    "KEY",
                    Some("DSOConfigurationsEx"),
                ),
                "KEYS",
                None,
            ),
            "KEY",
            Some("HFSS"),
        ),
        "HFSS named collection",
    )?;
    let values = one(children(vec![values], "VALUES", None), "HFSS named values")?;
    let mut named = BTreeMap::new();
    let mut selected_node = None;
    for node in children(vec![values], "VALUE", None) {
        let name = node
            .attribute("ObjectName")
            .filter(|v| !v.is_empty())
            .ok_or("Named configuration name missing")?;
        let body = node
            .attribute("Value")
            .filter(|v| !v.is_empty())
            .ok_or("Named configuration body missing")?;
        if named.insert(name.into(), body.into()).is_some() {
            return Err("Duplicate named configuration".into());
        }
        if name == selected {
            selected_node = Some(node);
        }
    }
    if !named.contains_key(active_name) {
        return Err("Active configuration lacks named body".into());
    }
    let span = active_attr.range_value();
    let quote = *bytes
        .get(span.start.checked_sub(1).ok_or("Invalid active span")?)
        .ok_or("Invalid active span")?;
    if !b"\"'".contains(&quote) || bytes.get(span.end) != Some(&quote) {
        return Err("Active quote range differs".into());
    }
    Ok(Configuration {
        active: active_name.into(),
        named,
        unrelated: projection(doc.root_element(), active, selected_node, 0)?,
        active_span: span,
        quote,
    })
}

/// Change only the active Value attribute. Exact surrounding bytes, comments,
/// quoting, line endings, unrelated structure and every named body are retained.
pub fn restore(bytes: &[u8], selected: &str, previous: &str) -> Result<Vec<u8>, String> {
    let before = parse(bytes, selected)?;
    if before.active != selected
        || previous.is_empty()
        || previous.chars().any(char::is_control)
        || previous == selected
        || !before.named.contains_key(previous)
    {
        return Err(
            "Exact selected active and distinct retained previous configuration required".into(),
        );
    }
    let mut escaped = previous
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;");
    escaped = if before.quote == b'"' {
        escaped.replace('"', "&quot;")
    } else {
        escaped.replace('\'', "&apos;")
    };
    let mut output = Vec::with_capacity(bytes.len() + escaped.len());
    output.extend_from_slice(&bytes[..before.active_span.start]);
    output.extend_from_slice(escaped.as_bytes());
    output.extend_from_slice(&bytes[before.active_span.end..]);
    let after = parse(&output, selected)?;
    if after.active != previous
        || before.named != after.named
        || before.unrelated != after.unrelated
    {
        return Err("Byte repair changed protected configuration semantics".into());
    }
    Ok(output)
}
