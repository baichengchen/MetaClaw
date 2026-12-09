"""No-launch preparation-only mode, source, output and persistence regressions."""
from copy import deepcopy
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import model_preparation_em as em


def periodic_spec(count=6):
    pairs=[(0,0),(0,-1),(0,1)]
    modes=[{"m":m,"n":n,"polarization":p,"cutoff_ghz":0 if m==n==0 else 36.8,
            "propagating_at_85ghz":True} for m,n in pairs for p in ("TE","TM")]
    assert len(modes)==count
    return {"model_kind":"two_sided_unbacked_periodic_screen","modes_per_port":modes,
            "retained_mode_count_per_port":len(modes),"geometry":{"lx_mm":4.7,"ly_mm":8.14},
            "ports":{"P1_z_mm":2.35,"P2_z_mm":-2.35,"deembed_distance_mm":1.85,
                     "renormalize_to_50ohm":False,"fundamental_basis":"fixed global X/Y E on both sides"},
            "frequency":{"pilot_ghz":81,"band_ghz":[77,85],"step_ghz":.1,"extra_samples_ghz":[]},
            "study":{"max_delta_s":.01,"minimum_passes":2,"minimum_converged_passes":2,"maximum_passes":12},
            "incident_columns":["P1_X00","P1_Y00","P2_X00","P2_Y00"],"outputs":[],
            "authorizations":{"fabricate":False,"mount":False,"powered_spin":False,"fly":False,"rf_effectiveness_claim":False}}


def finite_spec():
    sources=[]
    for axis in range(3):
        for sign in (-1,1):
            for polarization in range(3):
                if polarization==axis:continue
                k=[0,0,0];k[axis]=sign
                e=[0,0,0];e[polarization]=1
                sources.append({"id":f"K{axis}_{sign}_E{polarization}","propagation_vector":k,
                                "electric_polarization":e,"peak_electric_field_v_m":1,
                                "phase_origin_mm":[0,0,0],"excite_independently":True})
    return {"model_kind":"finite_assembled_guard_scattering","excitations":sources,
            "study":{"adaptive_criterion":"MaxDeltaE","target":.005,"minimum_passes":2,
                     "minimum_converged_passes":2,"maximum_passes":12},
            "frequency":{"pilot_ghz":81},"outputs":["complex scattered E/H","co/cross monostatic RCS"],
            "interior_field_sampling":{"field_contract":"complex full-vector total E/H"}}


def property_value(arguments,name):
    return arguments[arguments.index(name+":=")+1]


def test_explicit_floquet_mode_table_and_no_fifty_ohm_default():
    spec=periodic_spec()
    args=em.floquet_port_arguments(spec,"P1",21)
    assert property_value(args,"Faces")==[21]
    assert property_value(args,"NumModes")==6
    assert property_value(args,"RenormalizeAllTerminals") is False
    assert property_value(args,"UseScanAngles") is True
    assert property_value(args,"Phi")==property_value(args,"Theta")=="0deg"
    assert property_value(args,"ReporterFilter")==[True]*6
    table=next(x for x in args if isinstance(x,list) and x[0]=="NAME:ModesList")
    assert len(table)==7
    for i,(mode,requested) in enumerate(zip(table[1:],spec["modes_per_port"]),1):
        assert property_value(mode,"ModeNumber")==i
        assert (property_value(mode,"IndexM"),property_value(mode,"IndexN"),property_value(mode,"PolarizationState"))==(requested["m"],requested["n"],requested["polarization"])
        assert property_value(mode,"AffectsRefinement") is (i<=2)
    assert "50ohm" not in repr(args)


def test_assign_and_edit_call_distinct_real_native_signatures():
    calls=[]
    boundary=SimpleNamespace(AssignFloquetPort=lambda args:calls.append(("assign",args)),
                             EditFloquetPort=lambda name,args:calls.append(("edit",name,args)))
    hfss=SimpleNamespace(oboundary=boundary)
    em.assign_explicit_floquet_port(hfss,periodic_spec(),"P2",33)
    em.edit_explicit_floquet_port(hfss,periodic_spec(),"P2",33)
    assert [call[0] for call in calls]==["assign","edit"]
    assert "Faces:=" in calls[0][1]
    assert calls[1][1]=="P2" and "Faces:=" not in calls[1][2]


@pytest.mark.parametrize("mutation",["count_only","truncated","duplicate","wrong_polarization","noninteger","first_order","fifty_ohm"])
def test_invalid_mode_requests_refuse_before_native_call(mutation):
    spec=periodic_spec()
    if mutation=="count_only":del spec["modes_per_port"]
    elif mutation=="truncated":spec["modes_per_port"].pop()
    elif mutation=="duplicate":spec["modes_per_port"][-1]=deepcopy(spec["modes_per_port"][0])
    elif mutation=="wrong_polarization":spec["modes_per_port"][2]["polarization"]="X"
    elif mutation=="noninteger":spec["modes_per_port"][2]["m"]=True
    elif mutation=="first_order":spec["modes_per_port"][0],spec["modes_per_port"][1]=spec["modes_per_port"][1],spec["modes_per_port"][0]
    elif mutation=="fifty_ohm":spec["ports"]["renormalize_to_50ohm"]=True
    with pytest.raises(ValueError):em.floquet_port_arguments(spec,"P1",5)


def test_lattice_vectors_keep_shape_dependent_rectangular_pitches():
    spec=periodic_spec();spec["geometry"].update(lx_mm=4.7,ly_mm=6.2)
    args=em.floquet_port_arguments(spec,"P2",5)
    a=next(x for x in args if isinstance(x,list) and x[0]=="NAME:LatticeAVector")
    b=next(x for x in args if isinstance(x,list) and x[0]=="NAME:LatticeBVector")
    assert property_value(a,"Start")==["-2.35mm","-3.1mm","-2.35mm"]
    assert property_value(a,"End")==["2.35mm","-3.1mm","-2.35mm"]
    assert property_value(b,"End")==["-2.35mm","3.1mm","-2.35mm"]


def test_four_columns_keep_all_outgoing_orders_and_no_rhs_reduction_claim():
    plan=em.output_plan(periodic_spec())
    assert plan["kind"]=="bounded_four_incident_columns"
    assert len(plan["columns"])==4
    assert all(len(column["expressions"])==12 for column in plan["columns"])
    assert plan["retained_complex_coefficient_count"]==48
    assert plan["native_rhs_reduction_proven"] is False
    assert plan["entire_all_mode_incident_matrix"] is False
    assert plan["forbidden_channels_retained"] is True
    assert plan["basis_phase_calibration_pending"] is True


def test_finite_source_conditioning_preserves_independence_and_field_type():
    spec=finite_spec();source=spec["excitations"][5]["id"]
    args=em.source_conditioning_arguments(spec,source,field_type="ScatteredFields")
    assert property_value(args[0],"FieldType")=="ScatteredFields"
    assert len(args)==13
    assert [property_value(item,"Name") for item in args[1:]]==[s["id"] for s in spec["excitations"]]
    assert [property_value(item,"Magnitude") for item in args[1:]]==["0V_per_meter"]*5+["1V_per_meter"]+["0V_per_meter"]*6
    assert all(property_value(item,"Phase")=="0deg" for item in args[1:])


@pytest.mark.parametrize("change",["source_context","field_type","nonunit","longitudinal","amplitude","origin","gain","duplicate_source"])
def test_finite_source_or_output_substitutions_refuse(change):
    spec=finite_spec()
    if change=="source_context":
        with pytest.raises(ValueError):em.source_conditioning_arguments(spec,"wrong",field_type="TotalFields")
        return
    if change=="field_type":
        with pytest.raises(ValueError):em.source_conditioning_arguments(spec,spec["excitations"][0]["id"],field_type="Mag_E")
        return
    if change=="nonunit":spec["excitations"][0]["propagation_vector"][0]=-2
    elif change=="longitudinal":spec["excitations"][0]["electric_polarization"]=[1,0,0]
    elif change=="amplitude":spec["excitations"][0]["peak_electric_field_v_m"]=2
    elif change=="origin":spec["excitations"][0]["phase_origin_mm"]=[0,0,1]
    elif change=="gain":spec["outputs"]=["RealizedGainTotal"]
    elif change=="duplicate_source":spec["excitations"][-1]["id"]=spec["excitations"][0]["id"]
    with pytest.raises(ValueError):em.output_plan(spec)


def test_finite_plan_full_complex_vector_total_vs_scattered_and_rcs_units():
    plan=em.output_plan(finite_spec())
    assert len(plan["complex_components"])==12
    assert plan["full_vector_phasor_e_magnitude"]=="ComplexMag_E"
    assert plan["phase_sampled_magnitude_allowed"] is False
    assert plan["rcs"]["linear_unit"]=="m^2"
    assert plan["rcs"]["dbsm"]=="10*log10(sigma/(1m^2))"
    assert all(s["scattered_field_type"]=="ScatteredFields" and s["interior_field_type"]=="TotalFields" for s in plan["sources"])


def test_finite_setup_has_only_max_delta_e_not_fabricated_feed_s11():
    properties=em.setup_properties(finite_spec())
    assert properties["MaxDeltaE"]==.005 and "MaxDeltaS" not in properties
    assert [properties[x] for x in ("MinimumPasses","MinimumConvergedPasses","MaximumPasses")]==[2,2,12]


def test_native_saved_parser_preserves_repeated_mode_order_and_source_entries(tmp_path):
    path=tmp_path/"model.aedt"
    path.write_text("""$begin 'AnsoftProject'
$begin 'HFSSModel'
$begin 'BoundarySetup'
$begin 'Boundaries'
$begin 'P1'
NumModes=2
$begin 'ModesList'
$begin 'Mode'
IndexM=0
IndexN=0
PolarizationState='TE'
$end 'Mode'
$begin 'Mode'
IndexM=0
IndexN=0
PolarizationState='TM'
$end 'Mode'
$end 'ModesList'
$end 'P1'
$end 'Boundaries'
$end 'BoundarySetup'
$begin 'Solutions'
FieldType='TotalFields'
SourceEntry(ID=1, Index=0, Terminal=false, Terminated=false, Magnitude='1', Phase='0deg')
SourceEntry(ID=2, Index=0, Terminal=false, Terminated=false, Magnitude='0', Phase='0deg')
$end 'Solutions'
$end 'HFSSModel'
$end 'AnsoftProject'
""")
    tree=em.saved_blocks(path)
    table=em._descendants(tree,"ModesList")[0]["children"]
    assert [x["values"]["PolarizationState"] for x in table]==["TE","TM"]
    solution=em._descendants(tree,"Solutions")[0]
    assert [x["fields"]["Magnitude"] for x in solution["calls"]]==["1","0"]
    assert all(x["fields"]["Terminal"] is False for x in solution["calls"])


def test_saved_boundary_duplicate_and_incomplete_blocks_refuse(tmp_path):
    path=tmp_path/"model.aedt"
    path.write_text("$begin 'AnsoftProject'\n$begin 'BoundarySetup'\nNumModes=2\nNumModes=4\n$end 'BoundarySetup'\n$end 'AnsoftProject'\n")
    with pytest.raises(ValueError,match="Duplicate"):em.saved_blocks(path)
    path.write_text("$begin 'AnsoftProject'\n$begin 'BoundarySetup'\nNumModes=2\n")
    with pytest.raises(ValueError,match="Incomplete"):em.saved_blocks(path)


def test_preparation_em_has_no_solver_launch_or_analysis_calls():
    import ast
    import inspect
    tree=ast.parse(inspect.getsource(em))
    calls={node.func.attr for node in ast.walk(tree) if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute)}
    assert not calls.intersection({"analyze","analyze_setup","Analyze","AnalyzeAll","AnalyzeSetup","generate_mesh","solve"})
    assert not any(isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in {"Hfss","Desktop"} for node in ast.walk(tree))


def multimode_payload():
    spec=periodic_spec()
    payload={"schema":"metaclaw.hfss.multimode-columns/1","entire_all_mode_incident_matrix":False,
             "phase_convention":"exp(+j*omega*t)","normalization":"native_power_wave_modal_impedance",
             "native_input_columns":["P1:1","P1:2","P2:1","P2:2"],
             "native_outgoing_modes":[f"{port}:{mode}" for port in ("P1","P2") for mode in range(1,7)],
             "frequencies_ghz":[81],"coefficients_re_im":[[[[0.,0.] for _ in range(4)] for _ in range(12)]],
             "evanescent_convention":"native_generalized_modal_field_amplitude_not_real_power"}
    return spec,payload


def test_bounded_multimode_partial_column_validation():
    spec,payload=multimode_payload()
    payload["coefficients_re_im"][0][6][0]=[.6,.8]
    result=em.validate_multimode_columns(spec,payload)
    assert result["complex_coefficient_count"]==48
    assert result["power_summaries"][0]["total_outgoing_propagating_power"]==[1.,0.,0.,0.]
    assert result["native_to_global_basis_qualified"] is False


@pytest.mark.parametrize("mutation",["full_matrix_claim","missing_outgoing","duplicate_outgoing","wrong_input","nan","shape","phase","evanescent_power","grazing"])
def test_bounded_modal_export_failures(mutation):
    spec,payload=multimode_payload()
    if mutation=="full_matrix_claim":payload["entire_all_mode_incident_matrix"]=True
    elif mutation=="missing_outgoing":payload["native_outgoing_modes"].pop()
    elif mutation=="duplicate_outgoing":payload["native_outgoing_modes"][-1]=payload["native_outgoing_modes"][0]
    elif mutation=="wrong_input":payload["native_input_columns"][-1]="P2:3"
    elif mutation=="nan":payload["coefficients_re_im"][0][0][0][0]=float("nan")
    elif mutation=="shape":payload["coefficients_re_im"][0][0].pop()
    elif mutation=="phase":payload["phase_convention"]="exp(-j*omega*t)"
    elif mutation=="evanescent_power":payload["evanescent_convention"]="evanescent_power_wave"
    elif mutation=="grazing":payload["frequencies_ghz"]=[36.8]
    with pytest.raises(ValueError):em.validate_multimode_columns(spec,payload)


def scattering_payload():
    spec=finite_spec();plan=em.output_plan(spec)
    rows=[]
    for source in plan["sources"]:
        rows.append({"id":source["id"],"propagation_vector":source["propagation_vector"],
                     "electric_polarization":source["electric_polarization"],"phase_origin_mm":[0,0,0],"phase_deg":0,
                     "all_other_sources_zero":True,"scattered_field_type":"ScatteredFields","interior_field_type":"TotalFields",
                     "scattered_fields":{channel:[0.] for channel in plan["complex_components"]},
                     "interior_total_fields":{channel:[1.] for channel in plan["complex_components"]},
                     "rcs":{kind:{"linear_m2":.01,"dbsm":-20.} for kind in ("total","co","cross")}})
    return spec,{"schema":"metaclaw.hfss.scattering-export/1","phase_convention":"exp(+j*omega*t)",
                 "rcs_linear_unit":"m^2","rcs_log_unit":"dBsm","peak_incident_e_v_m":1,"sources":rows}


def test_scattering_export_all_sources_components_and_absolute_rcs():
    spec,payload=scattering_payload()
    result=em.validate_scattering_export(spec,payload)
    assert result["source_count"]==12 and result["complex_vector_sample_count"]==24


@pytest.mark.parametrize("mutation",["gain","wrong_context","phase","mixed_source","lost_h","wrong_field_type","normalized_rcs","twenty_log","null_clip"])
def test_scattering_export_context_and_rcs_failures(mutation):
    spec,payload=scattering_payload();row=payload["sources"][0]
    if mutation=="gain":row["rcs"]={"gain":row["rcs"]["total"]}
    elif mutation=="wrong_context":row["electric_polarization"]=[0,0,1]
    elif mutation=="phase":row["phase_deg"]=90
    elif mutation=="mixed_source":row["all_other_sources_zero"]=False
    elif mutation=="lost_h":del row["interior_total_fields"]["HzRe"]
    elif mutation=="wrong_field_type":row["interior_field_type"]="ScatteredFields"
    elif mutation=="normalized_rcs":payload["rcs_linear_unit"]="lambda^2"
    elif mutation=="twenty_log":row["rcs"]["total"]["dbsm"]=-40
    elif mutation=="null_clip":row["rcs"]["total"]={"linear_m2":0,"dbsm":-120}
    with pytest.raises(ValueError):em.validate_scattering_export(spec,payload)


def test_native_output_variable_parser_preserves_formula_commas_and_context(tmp_path):
    path=tmp_path/"output.aedt"
    path.write_text("""$begin 'AnsoftProject'
$begin 'OutputVariables'
R_P1_TE00(ID=0, 'if(Freq>0GHz,mag(S(P1:1,P1:1))^2,0)', 1, '', 2, '', 3, 0, 2, 0, false, false, -1, 1, 0, 1, 1, '', 0, 0)
$end 'OutputVariables'
$end 'AnsoftProject'
""")
    rows=em.saved_output_variable_rows(em.saved_blocks(path))
    assert rows["R_P1_TE00"]["expression"]=="if(Freq>0GHz,mag(S(P1:1,P1:1))^2,0)"
    assert rows["R_P1_TE00"]["native_context"]==[1,"",2,"",3,0,2,0,False,False,-1,1,0,1,1,"",0,0]


def block(name,values=None,children=None,calls=None):
    return {"name":name,"values":values or {},"children":children or [],"calls":calls or []}


def synthetic_saved_report():
    expression="re(S(P2:6,P1:1))"
    context=block("DESIGN_SOLUTION_SIM_VALUE_CONTEXT",{"SolutionID":17},[
        block("REPORT_TYPE_SIM_VALUE_CONTEXT",{"ReportType":0},calls=[{"name":"SimValueContext","args":[3,0,2,0,False,False,-1,1,0,1,1,"",0,0]}])])
    trace=block("TraceDef",children=[block("DesignSolnDefn",children=[context]),
                block("Components",children=[block("TraceComponentDefinition",{"Expr":"Freq"}),block("TraceComponentDefinition",{"Expr":expression})]),
                block("PointsetDefinition",children=[block("SubsweepDefParamsContainer",children=[
                    block("0",{"SweepVariableName":"Freq","SubsweepChoiceType":"All"})])])])
    tree=block("root",children=[block("SolutionManager",children=[block("SimSetup",{"Name":"Pilot81"},[
          block("Solution",{"Name":"Band77_85","ID":17})])]),
          block("ReportManager",children=[block("Reports",children=[block("Conversion_P1_TE00",{"ReportName":"Conversion_P1_TE00"},[trace])])])])
    receipt={"native_reports":[{"name":"Conversion_P1_TE00","expressions":[expression],"source_id":"P1_TE00"}]}
    return tree,receipt,trace,context


def test_saved_native_report_expression_solution_frequency_and_context():
    tree,receipt,_,_=synthetic_saved_report()
    result=em.verify_saved_reports(tree,periodic_spec(),receipt)
    assert result["verified"] and result["reports"][0]["ordered_expression_count"]==1


@pytest.mark.parametrize("mutation",["expression","setup","frequency_family","native_context","report_type"])
def test_saved_native_report_semantic_corruption_refuses(mutation):
    tree,receipt,trace,context=synthetic_saved_report()
    if mutation=="expression":em._one(trace,"Components")["children"][1]["values"]["Expr"]="GainTotal"
    elif mutation=="setup":context["values"]["SolutionID"]=11
    elif mutation=="frequency_family":em._one(em._one(trace,"PointsetDefinition"),"SubsweepDefParamsContainer")["children"][0]["values"]["SubsweepChoiceType"]="Selected"
    elif mutation=="native_context":context["children"][0]["calls"][0]["args"][-1]=1
    elif mutation=="report_type":context["children"][0]["values"]["ReportType"]=2
    with pytest.raises(ValueError):em.verify_saved_reports(tree,periodic_spec(),receipt)


def test_native_field_operation_parser_retains_h_vector_name_and_order(tmp_path):
    path=tmp_path/"fields.aedt"
    path.write_text("""$begin 'AnsoftProject'
$begin 'FieldsReporter'
$begin 'FieldsCalculator'
$begin 'Named_Expression'
Name('Prep_HxIm')
ExpressionID(10007)
NameOfExpression('<Hx,Hy,Hz>')
Operation('ScalarX')
Operation('Imag')
$end 'Named_Expression'
$end 'FieldsCalculator'
$end 'FieldsReporter'
$end 'AnsoftProject'
""")
    tree=em.saved_blocks(path)
    row=em._descendants(tree,"Named_Expression")[0]
    assert em._call_arguments(row,"NameOfExpression")==[["<Hx,Hy,Hz>"]]
    assert em._call_arguments(row,"Operation")==[["ScalarX"],["Imag"]]


def test_binary_native_geometry_attachment_is_not_parsed_as_em_text(tmp_path):
    path=tmp_path/"attached.aedt"
    path.write_bytes(b"$begin 'AnsoftProject'\n$end 'AnsoftProject'\n$begin 'x_b'\n\xff\x00\x01\x02\n")
    tree=em.saved_blocks(path)
    assert [row["name"] for row in tree["children"]]==["AnsoftProject"]


def test_empty_and_pec_absorption_zero_keeps_watts_before_power_normalization(monkeypatch):
    """A zero absorption integral is W, so its normalized fraction is unitless."""
    class NativeDefinitionSink:
        def __init__(self):
            self.variables={}
            self.odesign=SimpleNamespace(GetModule=lambda name:SimpleNamespace(DoesNamedExpressionExists=lambda name:name=="ComplexMag_E"))
            self.modeler=SimpleNamespace(create_rectangle=lambda *args,**kwargs:SimpleNamespace(name=kwargs["name"],is_model=True))
            self.ooutput_variable=SimpleNamespace(CreateOutputVariable=lambda *args:None)
        def __setitem__(self,name,value):self.variables[name]=value
    native=NativeDefinitionSink()
    monkeypatch.setattr(em,"_named_expression",lambda hfss,name,operations:{"name":name,"operations":[[method,list(args)] for method,args in operations]})
    definitions=em.prepare_physical_output_definitions(native,periodic_spec(),[],[])
    total=next(row for row in definitions["material_absorption_expressions"] if row["name"]=="Prep_TotalMaterialAbsorption")
    assert native.variables["Prep_ZeroAbsorbedPower"]=="0W"
    assert total["operations"]==[["EnterScalarFunc",["Prep_ZeroAbsorbedPower"]]]
    fraction=next(row for row in definitions["material_absorption_expressions"] if row["name"]=="Prep_VolumeAbsorptionFraction")
    assert fraction["operations"]==[["CopyNamedExprToStack",["Prep_TotalMaterialAbsorption"]],
                                    ["EnterScalarFunc",["Prep_IncidentPower"]],["CalcOp",["/"]]]
    assert native.variables["Prep_IncidentPower"]=="1W"


def large_roster_spec(count):
    spec=periodic_spec()
    spec["modes_per_port"]=[{"m":m,"n":0,"polarization":polarization,"cutoff_ghz":float(m)}
                             for m in range(count//2) for polarization in ("TE","TM")]
    spec["retained_mode_count_per_port"]=count
    return spec


def test_v242_native_hard_cap_keeps_full_canonical_roster_and_geometry_draft_admitted():
    spec=large_roster_spec(650)
    before=deepcopy(spec)
    assessment=em.assess_v242_em_support(spec)
    assert assessment["geometry_preparation_allowed"] is True
    assert assessment["complete_em_setup_supported"] is False
    assert assessment["unsupported_features"][0]["native_limit"]==100
    assert assessment["unsupported_features"][0]["requested"]==650
    assert len(em.validate_mode_roster(spec))==650 and spec==before
    assert em.output_plan(spec)["retained_complex_coefficient_count"]==5200


@pytest.mark.parametrize("count",[114,182,374,650])
def test_v242_unsupported_rosters_never_reach_assign_or_edit(count):
    calls=[]
    hfss=SimpleNamespace(oboundary=SimpleNamespace(AssignFloquetPort=lambda *args:calls.append(args),EditFloquetPort=lambda *args:calls.append(args)))
    with pytest.raises(em.UnsupportedNativePreparation) as error:em.assign_explicit_floquet_port(hfss,large_roster_spec(count),"P1",33)
    assert error.value.assessment["requested_floquet_modes_per_port"]==count
    with pytest.raises(em.UnsupportedNativePreparation):em.edit_explicit_floquet_port(hfss,large_roster_spec(count),"P1",33)
    assert calls==[]


def test_v242_inclusive_one_hundred_mode_limit_is_not_silently_lowered():
    spec=large_roster_spec(100)
    assert em.require_v242_em_support(spec)["complete_em_setup_supported"] is True
    assert property_value(em.floquet_port_arguments(spec,"P1",11),"NumModes")==100


@pytest.mark.parametrize("corruption",[None,"quantity","missing_volume_value","wrong_target_id","wrong_object"])
def test_saved_v242_volume_loss_requires_exact_quantity_volume_restriction_and_native_id(corruption):
    recipe={"name":"Prep_MaterialAbsorption0","operations":[["EnterQty",["VolumeLossDensity"]],
             ["EnterVol",["ScreenSolid"]],["CalcOp",["Integrate"]]]}
    calls=[{"name":"Name","args":[recipe["name"]]},{"name":"ExpressionID","args":[10025]},
           {"name":"NameOfExpression","args":["VolumeLossDensity"]},{"name":"EnterVolume","args":["ScreenSolid",6]},
           {"name":"Operation","args":["VolumeValue"]},{"name":"Operation","args":["Integrate"]}]
    if corruption=="quantity":calls[2]["args"]=["Mag_E"]
    elif corruption=="missing_volume_value":calls.pop(4)
    elif corruption=="wrong_target_id":calls[3]["args"][1]=7
    elif corruption=="wrong_object":calls[3]["args"][0]="AnotherSolid"
    tree=block("root",children=[block("FieldsReporter",children=[block("FieldsCalculator",children=[block("Named_Expression",calls=calls)])])])
    receipt={"native_field_definitions":[],"native_physical_output_definitions":{"material_absorption_expressions":[recipe]}}
    native=SimpleNamespace(modeler=SimpleNamespace(oeditor=SimpleNamespace(GetObjectIDByName=lambda name:6)))
    if corruption is None:
        result=em.verify_saved_field_definitions(tree,receipt,hfss=native)
        assert result["verified"] and result["definitions"][0]["native_operation_stack"][-2:]==[("Operation",["VolumeValue"]),("Operation",["Integrate"])]
    else:
        with pytest.raises(ValueError):em.verify_saved_field_definitions(tree,receipt,hfss=native)


@pytest.mark.parametrize("model,inside,expected",[(False,False,False),("false","False",False),(True,True,True),("true"," TRUE ",True)])
def test_native_object_flags_read_literal_booleans_without_pyaedt_object_cache(model,inside,expected):
    calls=[]
    values={"Model":model,"Solve Inside":inside,"Material":'"mh81_pending_tpu_geometry_only"'}
    def get_property(tab,name,property_):
        calls.append((tab,name,property_));return values[property_]
    class FreshBrokenObject:
        @property
        def is_model(self):raise AssertionError("PyAEDT cached getter must not be used")
        @property
        def solve_inside(self):raise AssertionError("PyAEDT cached getter must not be used")
    class NativeModeler:
        oeditor=SimpleNamespace(GetPropertyValue=get_property,GetProperties=lambda *args:["Model","Material","Solve Inside"])
        def __getitem__(self,name):return FreshBrokenObject()
    result=em.native_object_flags(SimpleNamespace(modeler=NativeModeler()),"PendingTPU")
    assert result["model"] is result["solve_inside"] is expected
    assert result["material"]=="mh81_pending_tpu_geometry_only" and result["wrapper_cache_used"] is False
    assert calls==[("Geometry3DAttributeTab","PendingTPU","Model"),("Geometry3DAttributeTab","PendingTPU","Material"),
                   ("Geometry3DAttributeTab","PendingTPU","Solve Inside")]


@pytest.mark.parametrize("invalid",[None,0,1,"",[],"unknown"])
def test_native_object_flags_reject_unknown_boolean_readbacks(invalid):
    native=SimpleNamespace(modeler=SimpleNamespace(oeditor=SimpleNamespace(GetPropertyValue=lambda *args:invalid)))
    with pytest.raises(ValueError):em.native_object_flags(native,"Geometry")


def test_nonmodel_sampling_sheet_does_not_require_unsupported_solve_inside_property():
    def get_property(tab,name,property_):
        if property_=="Solve Inside":raise AssertionError("Sheet has no Solve Inside property")
        return False if property_=="Model" else '"mh81_air"'
    native=SimpleNamespace(modeler=SimpleNamespace(oeditor=SimpleNamespace(GetPropertyValue=get_property,GetProperties=lambda *args:["Model","Material"])))
    result=em.native_object_flags(native,"PrepFluxTop",include_solve_inside=False)
    assert result["model"] is False and "solve_inside" not in result


def test_nonmodel_solid_hidden_attributes_remain_unknown_and_are_excluded_from_mesh_and_loss():
    calls=[]
    def get_property(tab,name,property_):
        calls.append((name,property_))
        if name=="PendingTPU":
            assert property_=="Model","v242 nonmodel solid hides Material and Solve Inside"
            return False
        return {"Model":True,"Material":'"mh81_conductive_pla"',"Solve Inside":True}[property_]
    class NativeModeler:
        oeditor=SimpleNamespace(GetPropertyValue=get_property,GetProperties=lambda *args:["Name","Model"])
        def __getitem__(self,name):raise AssertionError("Wrapper attribute or temporary Model promotion is forbidden")
    native=SimpleNamespace(modeler=NativeModeler())
    flags,modeled=em._modeled_geometry_flags(native,["Screen","PendingTPU"])
    assert modeled==["Screen"]
    assert flags["PendingTPU"]["material"] is flags["PendingTPU"]["solve_inside"] is None
    assert flags["PendingTPU"]["property_getter_available"]=={"material":False,"solve_inside":False}
    assert flags["Screen"]["material"]=="mh81_conductive_pla" and flags["Screen"]["solve_inside"] is True
    assert calls==[("Screen","Model"),("Screen","Material"),("Screen","Solve Inside"),("PendingTPU","Model")]


def test_modeled_material_getter_failures_remain_strict():
    def get_property(tab,name,property_):
        if property_=="Model":return True
        raise RuntimeError("Native modeled material unavailable")
    native=SimpleNamespace(modeler=SimpleNamespace(oeditor=SimpleNamespace(GetPropertyValue=get_property)))
    with pytest.raises(RuntimeError,match="modeled material"):em.native_object_flags(native,"PreparationAir")


@pytest.mark.parametrize("material",[None,False,"",'""'])
def test_modeled_material_unavailable_values_never_become_invented_names(material):
    native=SimpleNamespace(modeler=SimpleNamespace(oeditor=SimpleNamespace(
        GetPropertyValue=lambda tab,name,property_:True if property_=="Model" else material)))
    with pytest.raises(ValueError,match="material getter"):em.native_object_flags(native,"PreparationAir")


@pytest.mark.parametrize("exposed",[True,False])
def test_sampling_material_uses_actual_property_roster_and_saved_native_identity(exposed):
    calls=[]
    def get_property(tab,name,property_):
        calls.append(property_)
        if property_=="Material":
            assert exposed,"Absent sheet Material property must not be queried"
            return '"mh81_air"'
        assert property_=="Model"
        return False
    editor=SimpleNamespace(GetProperties=lambda tab,name:["Model"]+(["Material"] if exposed else []),
                           GetObjectIDByName=lambda name:446,GetPropertyValue=get_property)
    native=SimpleNamespace(modeler=SimpleNamespace(oeditor=editor))
    tree=block("root",children=[block("GeometryPart",children=[
        block("Attributes",{"Name":"PrepFluxTop","Flags":"NonModel#","MaterialValue":'"mh81_air"'}),
        block("Operations",children=[block("Operation",{"ParentPartID":446},[
            block("OperationIdentity",{"BodyID":446})]),block("Operation",{"ParentPartID":446},[
            block("OperationIdentity",{"BodyID":-1})])])])])
    flags=em.native_object_flags(native,"PrepFluxTop",include_solve_inside=False,include_material=False)
    result=em.readback_sampling_material(native,tree,"PrepFluxTop")
    assert flags["model"] is False and result["material"]=="mh81_air"
    assert result["native_object_id"]==446 and result["material_getter_available"] is exposed
    assert calls==(["Model","Material"] if exposed else ["Model"])


@pytest.mark.parametrize("corruption",["native_id","creation_id","final_id","modeled","missing_material","material_disagrees"])
def test_sampling_saved_material_never_defaults_or_uses_unbound_part(corruption):
    attributes=block("Attributes",{"Name":"PrepFluxTop","Flags":"NonModel#","MaterialValue":'"mh81_air"'})
    creation=block("Operation",{"ParentPartID":446},[block("OperationIdentity",{"BodyID":446})])
    final=block("Operation",{"ParentPartID":446})
    tree=block("root",children=[block("GeometryPart",children=[attributes,block("Operations",children=[creation,final])])])
    if corruption=="creation_id":creation["children"][0]["values"]["BodyID"]=445
    elif corruption=="final_id":final["values"]["ParentPartID"]=445
    elif corruption=="modeled":attributes["values"]["Flags"]=""
    elif corruption=="missing_material":attributes["values"].pop("MaterialValue")
    editor=SimpleNamespace(GetProperties=lambda *args:["Model","Material"],
                           GetObjectIDByName=lambda name:445 if corruption=="native_id" else 446,
                           GetPropertyValue=lambda *args:'"pec"' if corruption=="material_disagrees" else '"mh81_air"')
    with pytest.raises(ValueError):em.readback_sampling_material(SimpleNamespace(modeler=SimpleNamespace(oeditor=editor)),tree,"PrepFluxTop")


def test_finite_source_contexts_are_enabled_before_source_aware_report_use_without_invented_port_modes():
    calls=[];enabled=[]
    def set_contexts(values):calls.append(("set",list(values)));enabled[:]=values
    def get_contexts():calls.append(("get",));return list(reversed(enabled))
    native=SimpleNamespace(osolution=SimpleNamespace(SetSourceContexts=set_contexts,GetSourceContexts=get_contexts))
    spec=finite_spec();result=em.enable_finite_source_contexts(native,spec)
    expected=[source["id"] for source in spec["excitations"]]
    assert calls==[("set",expected),("get",)] and all(":" not in value for value in enabled)
    assert result["independently_verified"] and result["plane_wave_mode_suffix_invented"] is False


@pytest.mark.parametrize("corruption",["missing","duplicate","wrong_source","invented_port_mode"])
def test_native_enabled_source_context_roster_corruption_refuses(corruption):
    spec=finite_spec();actual=[source["id"] for source in spec["excitations"]]
    if corruption=="missing":actual.pop()
    elif corruption=="duplicate":actual[-1]=actual[0]
    elif corruption=="wrong_source":actual[-1]="unrelated_source"
    elif corruption=="invented_port_mode":actual=[value+":1" for value in actual]
    native=SimpleNamespace(osolution=SimpleNamespace(SetSourceContexts=lambda values:None,GetSourceContexts=lambda:actual))
    with pytest.raises(ValueError):em.enable_finite_source_contexts(native,spec)


def test_saved_finite_context_parser_retains_only_documented_repeated_source_rows(tmp_path):
    path=tmp_path/"contexts.aedt"
    path.write_text("""$begin 'AnsoftProject'
$begin 'Solutions'
$begin 'Contexts'
NextUniqueID=3
Source(1, 31, 0)
Source(2, 32, 0)
$end 'Contexts'
$end 'Solutions'
$end 'AnsoftProject'
""")
    tree=em.saved_blocks(path)
    context=em._descendants(tree,"Contexts")[0]
    assert em._call_arguments(context,"Source")==[[1,31,0],[2,32,0]]
    assert "Source" not in context["values"]


@pytest.mark.parametrize("replacement",["Source(1, 32, 0)","Source(2, 31, 0)","Source(2, 32, 1)","Source(2, 32)","Source(2, '32', 0)"])
def test_saved_finite_context_duplicate_or_non_plane_wave_rows_refuse(tmp_path,replacement):
    path=tmp_path/"contexts.aedt"
    path.write_text("$begin 'AnsoftProject'\n$begin 'Solutions'\n$begin 'Contexts'\nSource(1, 31, 0)\n"+replacement+
                    "\n$end 'Contexts'\n$end 'Solutions'\n$end 'AnsoftProject'\n")
    with pytest.raises(ValueError):em.saved_blocks(path)


def test_saved_source_array_duplicates_outside_exact_solutions_contexts_still_refuse(tmp_path):
    path=tmp_path/"contexts.aedt"
    path.write_text("$begin 'AnsoftProject'\n$begin 'BoundarySetup'\n$begin 'Contexts'\nSource(1,31,0)\nSource(2,32,0)\n"
                    "$end 'Contexts'\n$end 'BoundarySetup'\n$end 'AnsoftProject'\n")
    with pytest.raises(ValueError,match="Duplicate native saved array"):em.saved_blocks(path)


def synthetic_finite_saved_reports():
    spec=finite_spec();boundaries=[];source_rows=[];reports=[];dependencies=[];planned=[];output_calls=[]
    for index,source in enumerate(spec["excitations"]):
        context_id=51+index;boundary_id=31+index
        boundaries.append(block(source["id"],{"ID":boundary_id,"BoundType":"Plane Incident Wave"}))
        source_rows.append({"name":"Source","args":[context_id,boundary_id,0]})
        native=[0,0,2,0,False,False,1,1,0,1,1,"",0,0,"SourceContext",True,'"[src]'+str(context_id)+'"']
        native_raw=", ".join("false" if value is False else "true" if value is True else repr(value) for value in native)
        for quantity_index,quantity in enumerate(("rEX","rEY","rEZ","RCSTotal")):
            prefix="1, 235, true" if quantity=="RCSTotal" else "2, 67, false"
            dependencies.append({"name":"SimValue","raw":repr(quantity)+", "+prefix+", SimValueID="+str(index*4+quantity_index+1)+", "+native_raw})
        context=block("DESIGN_SOLUTION_SIM_VALUE_CONTEXT",{"SolutionID":17},[
            block("REPORT_TYPE_SIM_VALUE_CONTEXT",{"ReportType":3},calls=[{"name":"SimValueContext","args":native}])])
        families=[block("0",{"SweepVariableName":"Freq","SubsweepChoiceType":"All"})]
        for name,value in (("Theta",math.pi/2),("Phi",0)):
            families.append(block(name,{"SweepVariableName":name,"SubsweepChoiceType":"Selected","ParameterType":"DoubleParam","Units":"deg"},
                                  calls=[{"name":"ColumnValues","args":[value]}]))
        trace=block("TraceDef",children=[block("DesignSolnDefn",children=[context]),
            block("Components",children=[block("TraceComponentDefinition",{"Expr":"Freq"}),block("TraceComponentDefinition",{"Expr":"RCSTotal"})]),
            block("PointsetDefinition",children=[block("SubsweepDefParamsContainer",children=families)])])
        report_name="Backscatter_"+source["id"]
        reports.append(block(report_name,{"ReportName":report_name},[trace]))
        variable="ScatCo_"+source["id"];expression="2*sqrt(pi)*rEY/(1V_per_meter)"
        planned.append({"name":report_name,"source_id":source["id"],"expressions":["RCSTotal"],
                        "families":["Freq:=",["All"],"Theta:=",["90deg"],"Phi:=",["0deg"]],
                        "output_variables":{variable:expression}})
        output_calls.append({"name":variable,"raw":"ID="+str(index)+", '"+expression+"', 2, '', 2, '', 3, 0, 2, 0, false, false, -1, 1, 0, 1, 1, '', 0, 0"})
    solution=block("Solution",{"Name":"Band77_85","ID":17},[block("SimDataExtractor",calls=dependencies)])
    tree=block("root",children=[block("BoundarySetup",children=[block("Boundaries",children=boundaries)]),
        block("Solutions",children=[block("Contexts",{"NextUniqueID":63},calls=source_rows)]),
        block("FarFieldSetups",children=[block("ScatteringSphere",{"ID":1,"Type":"Infinite Sphere","CSDefinition":"Theta-Phi",
              "Polarization":"Linear","UseCustomRadiationSurface":False,"UseLocalCS":False})]),
        block("SolutionManager",children=[block("SimSetup",{"Name":"Pilot81"},[solution])]),
        block("ReportManager",children=[block("Reports",children=reports)]),block("OutputVariables",calls=output_calls)])
    receipt={"native_reports":planned,"native_physical_output_definitions":{
        "schema":"metaclaw.hfss.native-physical-output-definitions/1","variables":{},"sampling_objects":[],"output_variables":{}}}
    return tree,spec,receipt


def test_saved_finite_reports_resolve_source_boundary_and_sphere_ids_without_order_inference():
    tree,spec,receipt=synthetic_finite_saved_reports()
    result=em.verify_saved_reports(tree,spec,receipt)
    assert result["verified"] and result["saved_finite_source_contexts"]["dependency_count"]==48
    row=result["saved_finite_source_contexts"]["sources"][spec["excitations"][0]["id"]]
    assert row=={"context_id":51,"boundary_id":31,"mode_index":0,"native_reference":'"[src]51"'}


@pytest.mark.parametrize("corruption",["boundary","context","mode","missing_source","report_type","report_source","dependency_source",
                                         "dependency_quantity","missing_dependency","sphere","angle","degrees_not_radians"])
def test_saved_finite_report_source_scattering_and_angular_corruption_refuses(corruption):
    tree,spec,receipt=synthetic_finite_saved_reports()
    contexts=em._descendants(tree,"Contexts")[0]
    report=em._descendants(tree,"REPORT_TYPE_SIM_VALUE_CONTEXT")[0]
    dependencies=em._descendants(tree,"SimDataExtractor")[0]["calls"]
    if corruption=="boundary":contexts["calls"][0]["args"][1]=999
    elif corruption=="context":contexts["calls"][1]["args"][0]=51
    elif corruption=="mode":contexts["calls"][0]["args"][2]=1
    elif corruption=="missing_source":contexts["calls"].pop()
    elif corruption=="report_type":report["values"]["ReportType"]=2
    elif corruption=="report_source":report["calls"][0]["args"][-1]='"[src]52"'
    elif corruption=="dependency_source":dependencies[0]["raw"]=dependencies[0]["raw"].replace('[src]51','[src]52')
    elif corruption=="dependency_quantity":dependencies[0]["raw"]=dependencies[0]["raw"].replace('rEX','GainTotal')
    elif corruption=="missing_dependency":dependencies.pop()
    elif corruption=="sphere":em._descendants(tree,"ScatteringSphere")[0]["values"]["UseLocalCS"]=True
    else:
        angle=em._descendants(tree,"SubsweepDefParamsContainer")[0]["children"][1]
        angle["calls"][0]["args"][0]=0 if corruption=="angle" else 90
    with pytest.raises(ValueError):em.verify_saved_reports(tree,spec,receipt)


def test_generic_output_equation_inherits_verified_report_source_without_claiming_intrinsic_selection():
    tree,spec,receipt=synthetic_finite_saved_reports()
    names=[call["name"] for call in em._descendants(tree,"OutputVariables")[0]["calls"]]
    native=SimpleNamespace(ooutput_variable=SimpleNamespace(GetOutputVariables=lambda:names))
    result=em.verify_physical_output_definitions(native,tree,spec,receipt)
    row=result["output_equations"][0]
    assert row["equation_has_intrinsic_source_selection"] is False and row["source_evaluation_bound_by_saved_report"] is True
    assert row["native_source_binding"]["context_id"]==51 and row["source_context_verified"] is True
