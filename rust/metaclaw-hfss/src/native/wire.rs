//! Typed subset transcribed from the locally installed AEDT v242 protobuf
//! interfaces. Field numbers and service metadata come from
//! Win64/gRPCFiles/API/aedt/{lib,desktop,project,hfss/design,geometry3d}.
//! No Python runtime, generated script, reflection or arbitrary method dispatch.
use prost::Message;
use serde_json::{Value, json};
use std::time::Duration;
use tonic::{Request, codegen::http::uri::PathAndQuery, transport::Channel};

#[derive(Clone, PartialEq, Message)]
pub struct Empty {}
#[derive(Clone, PartialEq, Message)]
pub struct Text {
    #[prost(string, tag = "1")]
    pub value: String,
}
#[derive(Clone, PartialEq, Message)]
pub struct Integer {
    #[prost(int32, tag = "1")]
    pub value: i32,
}
#[derive(Clone, PartialEq, Message)]
pub struct Boolean {
    #[prost(bool, tag = "1")]
    pub value: bool,
}
#[derive(Clone, PartialEq, Message)]
pub struct Context {
    #[prost(int32, tag = "1")]
    pub project: i32,
    #[prost(int32, tag = "2")]
    pub design: i32,
    #[prost(string, tag = "3")]
    pub module: String,
    #[prost(int64, tag = "4")]
    pub extra_id: i64,
    #[prost(string, tag = "5")]
    pub extra_name: String,
}
#[derive(Clone, PartialEq, Message)]
pub struct Service {
    #[prost(string, tag = "1")]
    pub name: String,
    #[prost(message, optional, tag = "2")]
    pub context: Option<Context>,
}
#[derive(Clone, PartialEq, Message)]
pub struct Services {
    #[prost(message, repeated, tag = "1")]
    pub values: Vec<Service>,
}
#[derive(Clone, PartialEq, Message)]
pub struct AnValue {
    #[prost(oneof = "an_value::Kind", tags = "1,2,3,4,5,6")]
    pub kind: Option<an_value::Kind>,
}
pub mod an_value {
    #[derive(Clone, PartialEq, prost::Oneof)]
    pub enum Kind {
        #[prost(int32, tag = "1")]
        Null(i32),
        #[prost(double, tag = "2")]
        Number(f64),
        #[prost(string, tag = "3")]
        Text(String),
        #[prost(bool, tag = "4")]
        Bool(bool),
        #[prost(message, tag = "5")]
        List(super::AnList),
        #[prost(int32, tag = "6")]
        Integer(i32),
    }
}
#[derive(Clone, PartialEq, Message)]
pub struct AnList {
    #[prost(message, repeated, tag = "1")]
    pub values: Vec<AnValue>,
}
#[derive(Clone, PartialEq, Message)]
pub struct Variant {
    #[prost(oneof = "variant::Kind", tags = "1,2,3")]
    pub kind: Option<variant::Kind>,
}
pub mod variant {
    #[derive(Clone, PartialEq, prost::Oneof)]
    pub enum Kind {
        #[prost(message, tag = "1")]
        Array(super::AnValue),
        #[prost(message, tag = "2")]
        Service(super::Service),
        #[prost(message, tag = "3")]
        Services(super::Services),
    }
}
#[derive(Clone, PartialEq, Message)]
pub struct Returned {
    #[prost(message, optional, tag = "1")]
    pub value: Option<Variant>,
}
#[derive(Clone, PartialEq, Message)]
pub struct InsertDesign {
    #[prost(string, tag = "1")]
    pub design_type: String,
    #[prost(string, tag = "2")]
    pub name: String,
    #[prost(string, tag = "3")]
    pub solution_type: String,
    #[prost(string, tag = "4")]
    pub instance: String,
}
#[derive(Clone, PartialEq, Message)]
pub struct SaveAs {
    #[prost(string, tag = "1")]
    pub path: String,
    #[prost(int32, tag = "2")]
    pub overwrite: i32,
    #[prost(string, tag = "3")]
    pub external_action: String,
    #[prost(message, optional, tag = "4")]
    pub overrides: Option<AnValue>,
}
#[derive(Clone, PartialEq, Message)]
pub struct Parameters {
    #[prost(message, optional, tag = "1")]
    pub parameters: Option<AnValue>,
}
#[derive(Clone, PartialEq, Message)]
pub struct CreateBox {
    #[prost(message, optional, tag = "1")]
    pub parameters: Option<AnValue>,
    #[prost(message, optional, tag = "2")]
    pub attributes: Option<AnValue>,
}
#[derive(Clone, PartialEq, Message)]
pub struct Property {
    #[prost(string, tag = "1")]
    pub tab: String,
    #[prost(string, tag = "2")]
    pub server: String,
    #[prost(string, tag = "3")]
    pub property: String,
}
#[derive(Clone, PartialEq, Message)]
pub struct Properties {
    #[prost(string, tag = "1")]
    pub tab: String,
    #[prost(string, tag = "2")]
    pub server: String,
}
/// Installed v242 DesktopIDL registry argument layouts.
#[derive(Clone, PartialEq, Message)]
pub struct RegistryGet {
    #[prost(string, tag = "1")]
    pub keyname: String,
    #[prost(string, tag = "2")]
    pub defaultvalue: String,
}
#[derive(Clone, PartialEq, Message)]
pub struct RegistrySet {
    #[prost(string, tag = "1")]
    pub keyname: String,
    #[prost(string, tag = "2")]
    pub val: String,
}
/// v242 HfssDesignIDL.ExportProfileInputParams, from the installed protobuf.
#[derive(Clone, PartialEq, Message)]
pub struct ExportProfile {
    #[prost(string, tag = "1")]
    pub setup: String,
    #[prost(string, tag = "2")]
    pub variation: String,
    #[prost(string, tag = "3")]
    pub path: String,
    #[prost(int32, tag = "4")]
    pub overwrite: i32,
}

pub fn text(value: impl Into<String>) -> Text {
    Text {
        value: value.into(),
    }
}
pub fn value(input: Value) -> Result<AnValue, String> {
    use an_value::Kind;
    Ok(AnValue {
        kind: Some(match input {
            Value::Null => Kind::Null(0),
            Value::Bool(x) => Kind::Bool(x),
            Value::String(x) => Kind::Text(x),
            Value::Number(x) => Kind::Number(x.as_f64().ok_or("Unrepresentable numeric variant")?),
            Value::Array(x) => Kind::List(AnList {
                values: x.into_iter().map(value).collect::<Result<_, _>>()?,
            }),
            Value::Object(_) => return Err("Objects are not AEDT positional variants".into()),
        }),
    })
}
pub fn json_value(input: &AnValue) -> Result<Value, String> {
    use an_value::Kind;
    Ok(
        match input.kind.as_ref().ok_or("Missing native variant type")? {
            Kind::Null(_) => Value::Null,
            Kind::Bool(x) => json!(x),
            Kind::Text(x) => json!(x),
            Kind::Number(x) if x.is_finite() => json!(x),
            Kind::Number(_) => return Err("Nonfinite native readback".into()),
            Kind::Integer(x) => json!(x),
            Kind::List(x) => {
                Value::Array(x.values.iter().map(json_value).collect::<Result<_, _>>()?)
            }
        },
    )
}
impl Returned {
    pub fn service(self, expected: &str) -> Result<Service, String> {
        match self.value.and_then(|v| v.kind) {
            Some(variant::Kind::Service(s)) if s.name == expected && s.context.is_some() => Ok(s),
            _ => Err(format!(
                "Native service identity differs: expected {expected}"
            )),
        }
    }
    pub fn array(self) -> Result<Value, String> {
        match self.value.and_then(|v| v.kind) {
            Some(variant::Kind::Array(v)) => json_value(&v),
            _ => Err("Native array readback required".into()),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Method {
    GetRegistryString,
    SetRegistryString,
    SetRegistryFromFile,
    ExportProfile,
    Analyze,
    AreThereSimulationsRunning,
    StopSimulations,
    GetNominalVariation,
    ListVariations,
    HasMesh,
    HasFields,
    HasMatrixData,
    DeleteFullVariation,
    DeleteFieldVariation,
    GetEdgeIDsFromObject,
    GetEdgePositionAtNormalizedParameter,
    AddMaterial,
    CreateRectangle,
    CreateSphere,
    CreateCylinder,
    Scale,
    ChangeProperty,
    GetVariables,
    GetVariableValue,
    Rotate,
    Move,
    GetVertexIDsFromObject,
    GetVertexIDsFromFace,
    CreateEntityList,
    GetEntityListIDByName,
    Delete,
    GetVertexPosition,
    Unite,
    GetObjectVolume,
    GetFaceIDs,
    GetFaceCenter,
    GetFaceArea,
    GetObjectIDByName,
    GetBoundaryAssignment,
    AssignLumpedPort,
    AssignFloquetPort,
    AssignLatticePair,
    AssignRadiation,
    AssignPerfectE,
    CreateOpenRegion,
    AssignLengthOp,
    InsertSetup,
    InsertFrequencySweep,
    InsertInfiniteSphereSetup,
    EditSources,
    GetBodyNamesByPosition,

    DesignChildObject,
    DesignChildNames,
    NativeChildObject,
    NativeChildNames,
    NativePropNames,
    NativePropValue,
    GetDefinitionManager,
    GetManager,
    MaterialData,
    GetAllSources,
    GetAllSourceModes,
    GetAllSourceMagnitudes,
    GetAllSourcePhases,
    GetIncludePortPostProcessing,
    ExportNetworkData,
    CalcStack,
    EnterQty,
    CalcOp,
    EnterSurf,
    EnterVol,
    CalculatorWrite,
    ExportToFile,
    GetAllReportNames,
    CreateReport,
    DeleteReports,
    ExportOnGrid,
    DoesNamedExpressionExists,
    AddNamedExpression,
    DeleteNamedExpr,
    CopyNamedExprToStack,
    OpenProject,
    SetActiveDesign,
    GetSolutionType,
    GetModule,
    GetSetups,
    GetExcitations,
    GetBoundaries,
    GetVersion,
    GetProcessId,
    NewProject,
    CloseProject,
    QuitApplication,
    InsertDesign,
    ProjectName,
    SaveAs,
    Save,
    SetActiveEditor,
    SetModelUnits,
    CreateBox,
    GetObjectsInGroup,
    GetObjectBoundingBox,
    GetModelUnits,
    GetPropertyValue,
    GetProperties,
}
impl Method {
    pub fn path(self) -> &'static str {
        match self {
            Self::GetRegistryString => "/aedt.desktop.DesktopIDL/GetRegistryString",
            Self::SetRegistryString => "/aedt.desktop.DesktopIDL/SetRegistryString",
            Self::SetRegistryFromFile => "/aedt.desktop.DesktopIDL/SetRegistryFromFile",
            Self::ExportProfile => "/aedt.hfss.design.HfssDesignIDL/ExportProfile",
            Self::Analyze => "/aedt.hfss.design.HfssDesignIDL/Analyze",
            Self::AreThereSimulationsRunning => {
                "/aedt.desktop.DesktopIDL/AreThereSimulationsRunning"
            }
            Self::StopSimulations => "/aedt.desktop.DesktopIDL/StopSimulations",
            Self::GetNominalVariation => "/aedt.hfss.design.HfssDesignIDL/GetNominalVariation",
            Self::ListVariations => "/aedt.module.Native/ListVariations",
            Self::HasMesh => "/aedt.module.Native/HasMesh",
            Self::HasFields => "/aedt.module.Native/HasFields",
            Self::HasMatrixData => "/aedt.module.Native/HasMatrixData",
            Self::DeleteFullVariation => "/aedt.hfss.design.HfssDesignIDL/DeleteFullVariation",
            Self::DeleteFieldVariation => "/aedt.hfss.design.HfssDesignIDL/DeleteFieldVariation",
            Self::GetEdgeIDsFromObject => "/aedt.geometry3d.Geometry3DIDL/GetEdgeIDsFromObject",
            Self::GetEdgePositionAtNormalizedParameter => {
                "/aedt.geometry3d.Geometry3DIDL/GetEdgePositionAtNormalizedParameter"
            }
            Self::DesignChildObject => "/aedt.hfss.design.HfssDesignIDL/GetChildObject",
            Self::DesignChildNames => "/aedt.hfss.design.HfssDesignIDL/GetChildNames",
            Self::NativeChildObject => "/aedt.module.Native/GetChildObject",
            Self::NativeChildNames => "/aedt.module.Native/GetChildNames",
            Self::NativePropNames => "/aedt.module.Native/GetPropNames",
            Self::NativePropValue => "/aedt.module.Native/GetPropValue",
            Self::GetDefinitionManager => "/aedt.project.ProjectIDL/GetDefinitionManager",
            Self::GetManager => "/aedt.module.Native/GetManager",
            Self::AddMaterial => "/aedt.module.Native/AddMaterial",
            Self::Rotate => "/aedt.geometry3d.Geometry3DIDL/Rotate",
            Self::Move => "/aedt.geometry3d.Geometry3DIDL/Move",
            Self::GetVertexIDsFromObject => "/aedt.geometry3d.Geometry3DIDL/GetVertexIDsFromObject",
            Self::GetVertexIDsFromFace => "/aedt.geometry3d.Geometry3DIDL/GetVertexIDsFromFace",
            Self::CreateEntityList => "/aedt.geometry3d.Geometry3DIDL/CreateEntityList",
            Self::GetEntityListIDByName => "/aedt.geometry3d.Geometry3DIDL/GetEntityListIDByName",
            Self::Delete => "/aedt.geometry3d.Geometry3DIDL/Delete",
            Self::GetVertexPosition => "/aedt.geometry3d.Geometry3DIDL/GetVertexPosition",
            Self::CreateRectangle => "/aedt.geometry3d.Geometry3DIDL/CreateRectangle",
            Self::Unite => "/aedt.geometry3d.Geometry3DIDL/Unite",
            Self::GetObjectVolume => "/aedt.geometry3d.Geometry3DIDL/GetObjectVolume",
            Self::GetFaceIDs => "/aedt.geometry3d.Geometry3DIDL/GetFaceIDs",
            Self::GetFaceCenter => "/aedt.geometry3d.Geometry3DIDL/GetFaceCenter",
            Self::GetFaceArea => "/aedt.geometry3d.Geometry3DIDL/GetFaceArea",
            Self::GetObjectIDByName => "/aedt.geometry3d.Geometry3DIDL/GetObjectIDByName",
            Self::GetBoundaryAssignment => "/aedt.module.Native/GetBoundaryAssignment",
            Self::AssignLumpedPort => "/aedt.module.Native/AssignLumpedPort",
            Self::AssignFloquetPort => "/aedt.module.Native/AssignFloquetPort",
            Self::AssignLatticePair => "/aedt.module.Native/AssignLatticePair",
            Self::AssignRadiation => "/aedt.module.Native/AssignRadiation",
            Self::AssignPerfectE => "/aedt.module.Native/AssignPerfectE",
            Self::CreateOpenRegion => "/aedt.module.Native/CreateOpenRegion",
            Self::InsertInfiniteSphereSetup => "/aedt.module.Native/InsertInfiniteSphereSetup",
            Self::AssignLengthOp => "/aedt.module.Native/AssignLengthOp",
            Self::InsertSetup => "/aedt.module.Native/InsertSetup",
            Self::InsertFrequencySweep => "/aedt.module.Native/InsertFrequencySweep",
            Self::EditSources => "/aedt.module.Native/EditSources",
            Self::GetBodyNamesByPosition => "/aedt.geometry3d.Geometry3DIDL/GetBodyNamesByPosition",
            Self::MaterialData => "/aedt.module.Native/GetData",
            Self::GetAllSources => "/aedt.module.Native/GetAllSources",
            Self::GetAllSourceModes => "/aedt.module.Native/GetAllSourceModes",
            Self::GetAllSourceMagnitudes => "/aedt.module.Native/GetAllSourceMagnitudes",
            Self::GetAllSourcePhases => "/aedt.module.Native/GetAllSourcePhases",
            Self::GetIncludePortPostProcessing => {
                "/aedt.module.Native/GetIncludePortPostProcessing"
            }
            Self::ExportNetworkData => "/aedt.module.Native/ExportNetworkData",
            Self::CalcStack => "/aedt.module.Native/CalcStack",
            Self::EnterQty => "/aedt.module.Native/EnterQty",
            Self::CalcOp => "/aedt.module.Native/CalcOp",
            Self::EnterSurf => "/aedt.module.Native/EnterSurf",
            Self::EnterVol => "/aedt.module.Native/EnterVol",
            Self::CalculatorWrite => "/aedt.module.Native/CalculatorWrite",
            Self::ExportToFile => "/aedt.module.Native/ExportToFile",
            Self::GetAllReportNames => "/aedt.module.Native/GetAllReportNames",
            Self::CreateReport => "/aedt.module.Native/CreateReport",
            Self::DeleteReports => "/aedt.module.Native/DeleteReports",
            Self::ExportOnGrid => "/aedt.module.Native/ExportOnGrid",
            Self::DoesNamedExpressionExists => "/aedt.module.Native/DoesNamedExpressionExists",
            Self::AddNamedExpression => "/aedt.module.Native/AddNamedExpression",
            Self::DeleteNamedExpr => "/aedt.module.Native/DeleteNamedExpr",
            Self::CopyNamedExprToStack => "/aedt.module.Native/CopyNamedExprToStack",
            Self::OpenProject => "/aedt.desktop.DesktopIDL/OpenProject",
            Self::SetActiveDesign => "/aedt.project.ProjectIDL/SetActiveDesign",
            Self::GetSolutionType => "/aedt.hfss.design.HfssDesignIDL/GetSolutionType",
            Self::GetModule => "/aedt.hfss.design.HfssDesignIDL/GetModule",
            Self::GetSetups => "/aedt.module.Native/GetSetups",
            Self::GetExcitations => "/aedt.module.Native/GetExcitations",
            Self::GetBoundaries => "/aedt.module.Native/GetBoundaries",
            Self::GetVersion => "/aedt.desktop.DesktopIDL/GetVersion",
            Self::GetProcessId => "/aedt.desktop.DesktopIDL/GetProcessID",
            Self::NewProject => "/aedt.desktop.DesktopIDL/NewProject",
            Self::CloseProject => "/aedt.desktop.DesktopIDL/CloseProject",
            Self::QuitApplication => "/aedt.desktop.DesktopIDL/QuitApplication",
            Self::InsertDesign => "/aedt.project.ProjectIDL/InsertDesign",
            Self::ProjectName => "/aedt.project.ProjectIDL/GetName",
            Self::SaveAs => "/aedt.project.ProjectIDL/SaveAs",
            Self::Save => "/aedt.project.ProjectIDL/Save",
            Self::SetActiveEditor => "/aedt.hfss.design.HfssDesignIDL/SetActiveEditor",
            Self::SetModelUnits => "/aedt.geometry3d.Geometry3DIDL/SetModelUnits",
            Self::CreateBox => "/aedt.geometry3d.Geometry3DIDL/CreateBox",
            Self::CreateSphere => "/aedt.geometry3d.Geometry3DIDL/CreateSphere",
            Self::CreateCylinder => "/aedt.geometry3d.Geometry3DIDL/CreateCylinder",
            Self::Scale => "/aedt.geometry3d.Geometry3DIDL/Scale",
            Self::ChangeProperty => "/aedt.hfss.design.HfssDesignIDL/ChangeProperty",
            Self::GetVariables => "/aedt.hfss.design.HfssDesignIDL/GetVariables",
            Self::GetVariableValue => "/aedt.hfss.design.HfssDesignIDL/GetVariableValue",
            Self::GetObjectsInGroup => "/aedt.geometry3d.Geometry3DIDL/GetObjectsInGroup",
            Self::GetObjectBoundingBox => "/aedt.geometry3d.Geometry3DIDL/GetObjectBoundingBox",
            Self::GetModelUnits => "/aedt.geometry3d.Geometry3DIDL/GetModelUnits",
            Self::GetPropertyValue => "/aedt.geometry3d.Geometry3DIDL/GetPropertyValue",
            Self::GetProperties => "/aedt.geometry3d.Geometry3DIDL/GetProperties",
        }
    }
}

pub fn desktop() -> Service {
    Service {
        name: "aedt.desktop.DesktopIDL".into(),
        context: Some(Context {
            project: -1,
            design: -1,
            module: String::new(),
            extra_id: -1,
            extra_name: String::new(),
        }),
    }
}

pub struct Client {
    channel: Channel,
}
impl Client {
    /// The caller must create the endpoint process itself and bind GetProcessID
    /// before any model operation. No host/address input or attach route exists.
    pub async fn connect_owned_loopback(port: u16) -> Result<Self, String> {
        if port == 0 {
            return Err("Nonzero owned port required".into());
        }
        let endpoint = Channel::from_shared(format!("http://127.0.0.1:{port}"))
            .map_err(|e| e.to_string())?
            .connect_timeout(Duration::from_secs(2))
            .timeout(Duration::from_secs(30));
        Ok(Self {
            channel: endpoint.connect().await.map_err(|e| e.to_string())?,
        })
    }
    pub async fn call<I, O>(
        &mut self,
        service: &Service,
        method: Method,
        input: I,
    ) -> Result<O, String>
    where
        I: Message + Default + Send + Sync + 'static,
        O: Message + Default + Send + Sync + 'static,
    {
        if !method.path().starts_with(&format!("/{}/", service.name)) {
            return Err("RPC service/context mismatch".into());
        }
        let ctx = service
            .context
            .as_ref()
            .ok_or("Native service context missing")?;
        let mut request = Request::new(input);
        request.set_timeout(Duration::from_secs(30));
        for (key, val) in [
            ("projectid", ctx.project.to_string()),
            ("designid", ctx.design.to_string()),
            ("modulename", ctx.module.clone()),
            ("contextid", ctx.extra_id.to_string()),
            ("contextname", ctx.extra_name.clone()),
        ] {
            request
                .metadata_mut()
                .insert(key, val.parse().map_err(|_| "Invalid native metadata")?);
        }
        let mut grpc = tonic::client::Grpc::new(self.channel.clone())
            .max_decoding_message_size(1024 * 1024)
            .max_encoding_message_size(1024 * 1024);
        grpc.ready().await.map_err(|e| e.to_string())?;
        let response = grpc
            .unary(
                request,
                PathAndQuery::from_static(method.path()),
                tonic_prost::ProstCodec::<I, O>::default(),
            )
            .await
            .map_err(|e| {
                format!(
                    "{}: {e}; native completion is uncertain; no automatic retry",
                    method.path()
                )
            })?;
        Ok(response.into_inner())
    }
}
