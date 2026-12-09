//! Active v242 `aedt_scripting.Scripting` wire interface. The installed vendor
//! client's embedded protobuf descriptor and value codec define this protocol.
//! No client DLL is loaded and no Python runtime is used. Calls have a closed
//! method roster; uncertain calls are returned once and never retried.
use super::wire as w;
use prost::Message;
use serde_json::{Value, json};
use std::time::Duration;
use tonic::{Request, codegen::http::uri::PathAndQuery, transport::Channel};

#[derive(Clone, PartialEq, Message)]
pub struct ResultInfo {
    #[prost(bool, tag = "1")]
    pub success: bool,
    #[prost(string, tag = "2")]
    pub error: String,
}
#[derive(Clone, PartialEq, Message)]
pub struct VariantResult {
    #[prost(string, tag = "1")]
    pub value: String,
    #[prost(message, optional, tag = "2")]
    pub result: Option<ResultInfo>,
}
#[derive(Clone, PartialEq, Message)]
pub struct Invocation {
    #[prost(int64, tag = "1")]
    pub object: i64,
    #[prost(string, tag = "2")]
    pub method: String,
    #[prost(string, tag = "3")]
    pub args: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum NativeValue {
    Value(Value),
    Object {
        id: i64,
        property_server: bool,
        methods: Vec<String>,
    },
}
fn token<'a>(s: &mut &'a str, delimiter: char) -> Result<&'a str, String> {
    let (a, b) = s.split_once(delimiter).ok_or("Truncated native variant")?;
    *s = b;
    Ok(a)
}
fn numeric<'a>(s: &mut &'a str) -> Result<&'a str, String> {
    let n = s
        .find(|c: char| !matches!(c, '0'..='9' | '-' | '+' | '.' | 'e' | 'E'))
        .unwrap_or(s.len());
    if n == 0 {
        return Err("Missing native scalar".into());
    }
    let (a, b) = s.split_at(n);
    *s = b;
    Ok(a)
}
fn length_string(s: &mut &str) -> Result<String, String> {
    let n: usize = token(s, ',')?
        .parse()
        .map_err(|_| "Bad native string length")?;
    if n > 1024 * 1024 || !s.is_char_boundary(n) {
        return Err("Native string length exceeds boundary".into());
    }
    let (a, b) = s.split_at(n);
    *s = b;
    Ok(a.into())
}
fn parse_one(s: &mut &str, depth: usize) -> Result<NativeValue, String> {
    if depth > 32 {
        return Err("Native variant nesting exceeds bound".into());
    }
    let tag = token(s, ':')?;
    Ok(match tag {
        "0" => NativeValue::Value(Value::Null),
        "3" | "20" => NativeValue::Value(json!(
            numeric(s)?
                .parse::<i64>()
                .map_err(|_| "Bad native integer")?
        )),
        "5" => {
            let n = numeric(s)?.parse::<f64>().map_err(|_| "Bad native real")?;
            if !n.is_finite() {
                return Err("Nonfinite native scalar".into());
            }
            NativeValue::Value(json!(n))
        }
        "11" => {
            let b = numeric(s)?;
            NativeValue::Value(match b {
                "0" => json!(false),
                "1" | "-1" => json!(true),
                _ => return Err("Bad native boolean".into()),
            })
        }
        "8" => NativeValue::Value(json!(length_string(s)?)),
        "9" => {
            let id = numeric(s)?
                .parse::<i64>()
                .map_err(|_| "Bad native object ID")?;
            if id < 0 {
                return Err("Negative native object ID".into());
            }
            if s.is_empty() {
                return Err("Truncated native object".into());
            }
            *s = &s[1..];
            let flag = token(s, ',')?;
            let property_server = match flag {
                "0" => false,
                "1" => true,
                _ => return Err("Bad native object flag".into()),
            };
            let count: usize = numeric(s)?.parse().map_err(|_| "Bad method count")?;
            if count > 4096 {
                return Err("Oversized native method roster".into());
            }
            let mut methods = vec![];
            for _ in 0..count {
                if s.is_empty() {
                    return Err("Missing native method".into());
                }
                *s = &s[1..];
                methods.push(length_string(s)?);
            }
            NativeValue::Object {
                id,
                property_server,
                methods,
            }
        }
        "27" => {
            let count: usize = numeric(s)?.parse().map_err(|_| "Bad native array count")?;
            if count > 65536 {
                return Err("Oversized native array".into());
            }
            let mut uniform = None;
            if !s.is_empty() && !s.starts_with('\n') {
                *s = &s[1..];
                uniform = Some(numeric(s)?.to_string());
            }
            let mut vals = vec![];
            for _ in 0..count {
                if !s.starts_with('\n') {
                    return Err("Missing native array delimiter".into());
                }
                *s = &s[1..];
                let v = match uniform.as_deref() {
                    None | Some("12") => parse_one(s, depth + 1)?,
                    Some("8") => NativeValue::Value(json!(length_string(s)?)),
                    Some("3") => NativeValue::Value(json!(
                        numeric(s)?
                            .parse::<i64>()
                            .map_err(|_| "Bad array integer")?
                    )),
                    Some("5") => {
                        let f = numeric(s)?.parse::<f64>().map_err(|_| "Bad array real")?;
                        if !f.is_finite() {
                            return Err("Nonfinite array real".into());
                        }
                        NativeValue::Value(json!(f))
                    }
                    _ => return Err("Unsupported uniform native array".into()),
                };
                match v {
                    NativeValue::Value(x) => vals.push(x),
                    _ => return Err("Object arrays not admitted".into()),
                }
            }
            NativeValue::Value(Value::Array(vals))
        }
        "10" => return Err(format!("Vendor exception variant: {s}")),
        _ => return Err(format!("Unsupported native variant tag {tag}")),
    })
}
pub fn decode(s: &str) -> Result<NativeValue, String> {
    if s.len() > 1024 * 1024 {
        return Err("Oversized native variant".into());
    }
    let mut tail = s;
    let v = parse_one(&mut tail, 0)?;
    if !tail.is_empty() {
        return Err("Trailing native variant bytes".into());
    }
    Ok(v)
}
fn encode_one(v: &Value, depth: usize) -> Result<String, String> {
    if depth > 32 {
        return Err("Argument nesting exceeds bound".into());
    }
    Ok(match v {
        Value::Null => "0:".into(),
        Value::Bool(v) => format!("11:{}", u8::from(*v)),
        Value::String(v) => {
            if v.contains('\0') {
                return Err("NUL native argument refused".into());
            }
            format!("8:{},{}", v.len(), v)
        }
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                if i32::try_from(i).is_ok() {
                    format!("3:{i}")
                } else {
                    format!("20:{i}")
                }
            } else {
                format!("5:{}", n.as_f64().ok_or("Invalid native number")?)
            }
        }
        Value::Array(v) => format!("27:{}", encode_args_at(v, depth + 1)?),
        Value::Object(_) => return Err("Native dictionary arguments not admitted".into()),
    })
}
fn encode_args_at(args: &[Value], depth: usize) -> Result<String, String> {
    if args.len() > 65536 {
        return Err("Too many native arguments".into());
    }
    let mut out = if args.is_empty() {
        String::new()
    } else {
        args.len().to_string()
    };
    for arg in args {
        out.push('\n');
        out.push_str(&encode_one(arg, depth)?);
    }
    if out.len() > 1024 * 1024 {
        return Err("Native arguments exceed 1 MiB".into());
    }
    Ok(out)
}
pub fn encode_args(args: &[Value]) -> Result<String, String> {
    encode_args_at(args, 0)
}

/// The common supervisor writes this command only for its own worker. Check at
/// native RPC boundaries; an in-flight vendor call retains its declared timeout.
/// QuitApplication bypasses cancellation so release always remains reachable.
pub fn cancellation_requested() -> Result<bool, String> {
    let Some(path) = std::env::var_os("METACLAW_CANCEL_PATH") else {
        return Ok(false);
    };
    let path = std::path::PathBuf::from(path);
    let directory = std::env::var_os("METACLAW_WORKER_DIRECTORY")
        .map(std::path::PathBuf::from)
        .ok_or("Cancellation directory binding missing")?;
    if !directory.is_absolute() || path != directory.join("cancel.requested.json") {
        return Err("Cancellation path binding differs".into());
    }
    if !path.exists() {
        return Ok(false);
    }
    super::reject_links(&path)?;
    let data = std::fs::read(&path).map_err(|e| e.to_string())?;
    if data.len() > 4096 {
        return Err("Cancellation record exceeds bound".into());
    }
    let value: Value = serde_json::from_slice(&data).map_err(|e| e.to_string())?;
    let run_id =
        std::env::var("METACLAW_WORKER_RUN_ID").map_err(|_| "Cancellation run binding missing")?;
    if value["schema"] != "metaclaw.worker.cancel/1"
        || value["run_id"] != run_id
        || value["requested"] != true
    {
        return Err("Cancellation ownership record differs".into());
    }
    Ok(true)
}

pub trait Args {
    fn args(self) -> Result<Vec<Value>, String>;
}
/// Internal positional arguments for the closed method enum. No method names
/// arrive from a user payload or a script.
pub struct Positional(pub Vec<Value>);
impl Args for Positional {
    fn args(self) -> Result<Vec<Value>, String> {
        Ok(self.0)
    }
}
impl Args for w::Empty {
    fn args(self) -> Result<Vec<Value>, String> {
        Ok(vec![])
    }
}
impl Args for w::Text {
    fn args(self) -> Result<Vec<Value>, String> {
        Ok(vec![json!(self.value)])
    }
}
impl Args for w::InsertDesign {
    fn args(self) -> Result<Vec<Value>, String> {
        Ok(vec![
            json!(self.design_type),
            json!(self.name),
            json!(self.solution_type),
            json!(self.instance),
        ])
    }
}
impl Args for w::SaveAs {
    fn args(self) -> Result<Vec<Value>, String> {
        Ok(vec![json!(self.path), json!(self.overwrite)])
    }
}
impl Args for w::Parameters {
    fn args(self) -> Result<Vec<Value>, String> {
        Ok(vec![w::json_value(
            &self.parameters.ok_or("Missing parameters")?,
        )?])
    }
}
impl Args for w::CreateBox {
    fn args(self) -> Result<Vec<Value>, String> {
        Ok(vec![
            w::json_value(&self.parameters.ok_or("Missing parameters")?)?,
            w::json_value(&self.attributes.ok_or("Missing attributes")?)?,
        ])
    }
}
impl Args for w::Property {
    fn args(self) -> Result<Vec<Value>, String> {
        Ok(vec![
            json!(self.tab),
            json!(self.server),
            json!(self.property),
        ])
    }
}
impl Args for w::Properties {
    fn args(self) -> Result<Vec<Value>, String> {
        Ok(vec![json!(self.tab), json!(self.server)])
    }
}
impl Args for w::RegistryGet {
    fn args(self) -> Result<Vec<Value>, String> {
        Ok(vec![json!(self.keyname), json!(self.defaultvalue)])
    }
}
impl Args for w::RegistrySet {
    fn args(self) -> Result<Vec<Value>, String> {
        Ok(vec![json!(self.keyname), json!(self.val)])
    }
}
impl Args for w::ExportProfile {
    fn args(self) -> Result<Vec<Value>, String> {
        Ok(vec![
            json!(self.setup),
            json!(self.variation),
            json!(self.path),
            json!(self.overwrite),
        ])
    }
}
pub trait Output: Sized {
    fn convert(value: NativeValue, method: w::Method) -> Result<Self, String>;
}
impl Output for w::Empty {
    fn convert(value: NativeValue, _: w::Method) -> Result<Self, String> {
        if value == NativeValue::Value(Value::Null) {
            Ok(Self {})
        } else {
            Err("Expected native void result".into())
        }
    }
}
impl Output for w::Text {
    fn convert(value: NativeValue, _: w::Method) -> Result<Self, String> {
        match value {
            NativeValue::Value(Value::String(value)) => Ok(Self { value }),
            _ => Err("Expected native string result".into()),
        }
    }
}
impl Output for w::Integer {
    fn convert(value: NativeValue, _: w::Method) -> Result<Self, String> {
        match value {
            NativeValue::Value(v) => Ok(Self {
                value: i32::try_from(v.as_i64().ok_or("Expected native integer")?)
                    .map_err(|_| "Native integer overflow")?,
            }),
            _ => Err("Expected native integer".into()),
        }
    }
}
impl Output for w::Boolean {
    fn convert(value: NativeValue, _: w::Method) -> Result<Self, String> {
        match value {
            NativeValue::Value(Value::Bool(value)) => Ok(Self { value }),
            _ => Err("Expected native boolean".into()),
        }
    }
}
impl Output for w::Returned {
    fn convert(value: NativeValue, method: w::Method) -> Result<Self, String> {
        let kind = match value {
            NativeValue::Value(v) => w::variant::Kind::Array(w::value(v)?),
            NativeValue::Object { id, .. } => {
                let name = match method {
                    w::Method::NewProject | w::Method::OpenProject => "aedt.project.ProjectIDL",
                    w::Method::InsertDesign | w::Method::SetActiveDesign => {
                        "aedt.hfss.design.HfssDesignIDL"
                    }
                    w::Method::GetModule
                    | w::Method::DesignChildObject
                    | w::Method::NativeChildObject
                    | w::Method::GetDefinitionManager
                    | w::Method::GetManager => "aedt.module.Native",
                    w::Method::SetActiveEditor => "aedt.geometry3d.Geometry3DIDL",
                    _ => return Err("Unexpected native object return".into()),
                };
                w::variant::Kind::Service(w::Service {
                    name: name.into(),
                    context: Some(w::Context {
                        project: -1,
                        design: -1,
                        module: String::new(),
                        extra_id: id,
                        extra_name: String::new(),
                    }),
                })
            }
        };
        Ok(Self {
            value: Some(w::Variant { kind: Some(kind) }),
        })
    }
}

pub struct Client {
    channel: Channel,
    desktop: i64,
    pub calls: Vec<Value>,
}
impl Client {
    pub async fn connect_owned_loopback(port: u16) -> Result<Self, String> {
        let channel = Channel::from_shared(format!("http://127.0.0.1:{port}"))
            .map_err(|e| e.to_string())?
            .connect_timeout(Duration::from_secs(2))
            .timeout(Duration::from_secs(180))
            .connect()
            .await
            .map_err(|e| e.to_string())?;
        Ok(Self {
            channel,
            desktop: -1,
            calls: vec![],
        })
    }
    async fn rpc<I: Message + Default + Send + Sync + 'static>(
        &mut self,
        path: &'static str,
        input: I,
        method: &'static str,
    ) -> Result<NativeValue, String> {
        self.rpc_inner(path, input, method, false).await
    }
    async fn rpc_inner<I: Message + Default + Send + Sync + 'static>(
        &mut self,
        path: &'static str,
        input: I,
        method: &'static str,
        resource_restore: bool,
    ) -> Result<NativeValue, String> {
        if !matches!(
            method,
            "QuitApplication"
                | "GetScriptingObj"
                | "GetAppDesktop"
                | "GetProcessID"
                | "StopSimulations"
                | "AreThereSimulationsRunning"
        ) && !resource_restore
            && cancellation_requested()?
        {
            return Err("Native operation cancelled at an owned RPC boundary; no new vendor work dispatched".into());
        }
        let mut grpc = tonic::client::Grpc::new(self.channel.clone())
            .max_decoding_message_size(1024 * 1024)
            .max_encoding_message_size(1024 * 1024);
        grpc.ready().await.map_err(|e| e.to_string())?;
        let mut request = Request::new(input);
        let seconds = if matches!(method, "InsertDesign" | "SaveAs" | "OpenProject") {
            180
        } else {
            30
        };
        request.set_timeout(Duration::from_secs(seconds));
        if method == "OpenProject" {
            if let Some(directory) = std::env::var_os("METACLAW_WORKER_DIRECTORY") {
                let directory = std::path::PathBuf::from(directory);
                super::reject_links(&directory)?;
                metaclaw_runtime::atomic_json_new(&directory.join("native-open-project-dispatch.json"),&json!({"method":"OpenProject","rpc":path,"owned_worker_run_id":std::env::var("METACLAW_WORKER_RUN_ID").ok(),"state":"dispatching","completion_observed":false})).map_err(|e|e.to_string())?;
            }
        }
        let began = std::time::Instant::now();
        let response = grpc
            .unary(
                request,
                PathAndQuery::from_static(path),
                tonic_prost::ProstCodec::<I, VariantResult>::default(),
            )
            .await;
        let response = match response {
            Ok(r) => r.into_inner(),
            Err(e) => {
                self.calls.push(json!({"rpc":path,"method":method,"seconds":began.elapsed().as_secs_f64(),"timeout_seconds":seconds,"transport_error":e.to_string(),"completion":"unknown","retried":false}));
                return Err(format!("{path}/{method}: {e}; uncertain, not retried"));
            }
        };
        self.calls.push(json!({"rpc":path,"method":method,"seconds":began.elapsed().as_secs_f64(),"timeout_seconds":seconds,"raw_variant":response.value,"success":response.result.as_ref().map(|x|x.success),"error":response.result.as_ref().map(|x|&x.error)}));
        let info = response.result.ok_or("Missing native result status")?;
        if !info.success || !info.error.is_empty() {
            return Err(format!("Native RPC refused: {}", info.error));
        }
        decode(&response.value)
    }
    pub async fn bind_desktop(&mut self) -> Result<(), String> {
        let app = self
            .rpc(
                "/aedt_scripting.Scripting/GetScriptingObj",
                w::Empty {},
                "GetScriptingObj",
            )
            .await?;
        let id = match app {
            NativeValue::Object { id, .. } => id,
            _ => return Err("Scripting app object missing".into()),
        };
        let desktop = self
            .rpc(
                "/aedt_scripting.Scripting/InvokeMethod",
                Invocation {
                    object: id,
                    method: "GetAppDesktop".into(),
                    args: String::new(),
                },
                "GetAppDesktop",
            )
            .await?;
        self.desktop = match desktop {
            NativeValue::Object { id, .. } => id,
            _ => return Err("Desktop object missing".into()),
        };
        Ok(())
    }
    pub async fn call<I: Args, O: Output>(
        &mut self,
        service: &w::Service,
        method: w::Method,
        input: I,
    ) -> Result<O, String> {
        if self.desktop < 0 {
            return Err("Native desktop not bound".into());
        }
        if !method.path().starts_with(&format!("/{}/", service.name)) {
            return Err("Native service/context mismatch".into());
        }
        let id = if service.name == "aedt.desktop.DesktopIDL" {
            self.desktop
        } else {
            service
                .context
                .as_ref()
                .ok_or("Missing owned context")?
                .extra_id
        };
        if id < 0 {
            return Err("Invalid native object".into());
        }
        let name = method
            .path()
            .rsplit('/')
            .next()
            .ok_or("Missing closed method")?;
        let result = self
            .rpc(
                "/aedt_scripting.Scripting/InvokeMethod",
                Invocation {
                    object: id,
                    method: name.into(),
                    args: encode_args(&input.args()?)?,
                },
                name,
            )
            .await?;
        O::convert(result, method)
    }
    /// Cancellation cannot prevent restoring the bound prior active config.
    /// This is crate-private and has no arbitrary method/key escape hatch.
    pub(crate) async fn restore_resource_registry(
        &mut self,
        previous: &str,
    ) -> Result<String, String> {
        if self.desktop < 0
            || previous.is_empty()
            || previous.len() > 4096
            || previous.contains('\0')
            || previous.starts_with("p0sweep_")
        {
            return Err("Bound prior nonreserved HFSS resource configuration required".into());
        }
        let result = self
            .rpc_inner(
                "/aedt_scripting.Scripting/InvokeMethod",
                Invocation {
                    object: self.desktop,
                    method: "SetRegistryString".into(),
                    args: encode_args(&[
                        json!(super::resource_control::ACTIVE_KEY),
                        json!(previous),
                    ])?,
                },
                "SetRegistryString",
                true,
            )
            .await;
        let set = result.and_then(|v| w::Empty::convert(v, w::Method::SetRegistryString));
        // Read even after an uncertain set: retain both the transport outcome
        // and observed state; never retry the mutation.
        let read = self
            .rpc_inner(
                "/aedt_scripting.Scripting/InvokeMethod",
                Invocation {
                    object: self.desktop,
                    method: "GetRegistryString".into(),
                    args: encode_args(&[json!(super::resource_control::ACTIVE_KEY), json!("")])?,
                },
                "GetRegistryString",
                true,
            )
            .await
            .and_then(|v| w::Text::convert(v, w::Method::GetRegistryString));
        match (set, read) {
            (Ok(_), Ok(v)) if v.value == previous => Ok(v.value),
            (a, b) => Err(format!(
                "Resource restore outcome: set={a:?}; readback={b:?}; expected={previous:?}"
            )),
        }
    }
}
