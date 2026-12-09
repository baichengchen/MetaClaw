"""Stored v1 hollow-cube builder output captured from the current tree on 2026-09-22 (UC-002 lane).

Not a test module: it holds the byte-identity expectation for ``test_unit_cell_builders.py``. The resource-policy
identity fields (policy_sha256, policy_byte_count) are excluded from the serialized text because they come from a
shared asset outside this lane; the policy id and uri stay inside the serialized text.
"""
EXPECTED_V1 = [
 {
  "created_at": "2026-09-22T00:00:00+00:00",
  "dimensions": {
   "edge_mm": 1.9467042727272728,
   "pitch_mm": 2.3360451272727274,
   "port_offset_mm": 0.9733521363636364,
   "units": "mm",
   "void_mm": 0.9733521363636364,
   "wall_mm": 0.4866760681818182,
   "wavelength_mm": 3.8934085454545455
  },
  "geometry_ir": [
   {
    "center": [
     0,
     0,
     0.2433380340909091
    ],
    "eps_r": 2.55,
    "material": "PLA",
    "name": "wall_0",
    "op": "box",
    "size": [
     1.9467042727272728,
     1.9467042727272728,
     0.4866760681818182
    ]
   },
   {
    "center": [
     0,
     0,
     1.7033662386363637
    ],
    "eps_r": 2.55,
    "material": "PLA",
    "name": "wall_1",
    "op": "box",
    "size": [
     1.9467042727272728,
     1.9467042727272728,
     0.4866760681818182
    ]
   },
   {
    "center": [
     -0.7300141022727273,
     0,
     0.9733521363636364
    ],
    "eps_r": 2.55,
    "material": "PLA",
    "name": "wall_2",
    "op": "box",
    "size": [
     0.4866760681818182,
     1.9467042727272728,
     0.9733521363636364
    ]
   },
   {
    "center": [
     0.7300141022727273,
     0,
     0.9733521363636364
    ],
    "eps_r": 2.55,
    "material": "PLA",
    "name": "wall_3",
    "op": "box",
    "size": [
     0.4866760681818182,
     1.9467042727272728,
     0.9733521363636364
    ]
   },
   {
    "center": [
     0,
     -0.7300141022727273,
     0.9733521363636364
    ],
    "eps_r": 2.55,
    "material": "PLA",
    "name": "wall_4",
    "op": "box",
    "size": [
     0.9733521363636364,
     0.4866760681818182,
     0.9733521363636364
    ]
   },
   {
    "center": [
     0,
     0.7300141022727273,
     0.9733521363636364
    ],
    "eps_r": 2.55,
    "material": "PLA",
    "name": "wall_5",
    "op": "box",
    "size": [
     0.9733521363636364,
     0.4866760681818182,
     0.9733521363636364
    ]
   },
   {
    "material": "PEC",
    "op": "ground_plane",
    "size": [
     2.3360451272727274,
     2.3360451272727274
    ],
    "thickness": 0,
    "z": 0
   }
  ],
  "request": {
   "edge_lambda": 0.5,
   "eps_r": 2.55,
   "frequency_ghz": 77,
   "loss_tangent": 0.01,
   "material_name": "PLA",
   "pitch_lambda": 0.6,
   "sweep_points": 9,
   "void_lambda": 0.25
  },
  "request_sha256": "1923f4990928013a0a28995fef58323100366bc6aeff3ab0646cc803d538f34a",
  "serialized_without_policy_identity": "{\"adapter_policy\":{\"accuracy_mode\":\"engineering\",\"allow_surrogates\":false,\"preferred_targets\":[\"hfss\"],\"require_loss_report\":true},\"boundaries\":[{\"id\":\"pec_ground\",\"kind\":\"pec\",\"properties\":{\"assignment\":\"object\"},\"target\":\"ground\"},{\"id\":\"periodic_xy\",\"kind\":\"periodic\",\"properties\":{\"axes\":[\"x\",\"y\"],\"phase_delay\":\"UseScanAngle\",\"phase_delay_param1\":\"0deg\",\"phase_delay_param2\":\"0deg\"},\"target\":\"domain\"}],\"excitations\":[{\"frame\":\"world\",\"frequency\":{\"unit\":\"GHz\",\"value\":77.0},\"id\":\"P1\",\"kind\":\"floquet_port\",\"polarization\":\"TE\",\"waveform\":{\"deembed_distance\":{\"unit\":\"mm\",\"value\":0.9733521363636364},\"location\":\"top\",\"modes\":2,\"port_offset\":{\"unit\":\"mm\",\"value\":0.9733521363636364},\"renormalize\":false}}],\"frames\":[{\"id\":\"world\",\"parent\":null,\"transform\":{\"rotation\":{\"kind\":\"euler_xyz\",\"value\":[0.0,0.0,0.0]},\"scale\":[1.0,1.0,1.0],\"translation\":[0.0,0.0,0.0]}},{\"id\":\"frame_dielectric_wall_0\",\"parent\":\"world\",\"transform\":{\"rotation\":{\"kind\":\"euler_xyz\",\"value\":[0.0,0.0,0.0]},\"scale\":[1.0,1.0,1.0],\"translation\":[0.0,0.0,0.2433380340909091]}},{\"id\":\"frame_dielectric_wall_1\",\"parent\":\"world\",\"transform\":{\"rotation\":{\"kind\":\"euler_xyz\",\"value\":[0.0,0.0,0.0]},\"scale\":[1.0,1.0,1.0],\"translation\":[0.0,0.0,1.7033662386363637]}},{\"id\":\"frame_dielectric_wall_2\",\"parent\":\"world\",\"transform\":{\"rotation\":{\"kind\":\"euler_xyz\",\"value\":[0.0,0.0,0.0]},\"scale\":[1.0,1.0,1.0],\"translation\":[-0.7300141022727273,0.0,0.9733521363636364]}},{\"id\":\"frame_dielectric_wall_3\",\"parent\":\"world\",\"transform\":{\"rotation\":{\"kind\":\"euler_xyz\",\"value\":[0.0,0.0,0.0]},\"scale\":[1.0,1.0,1.0],\"translation\":[0.7300141022727273,0.0,0.9733521363636364]}},{\"id\":\"frame_dielectric_wall_4\",\"parent\":\"world\",\"transform\":{\"rotation\":{\"kind\":\"euler_xyz\",\"value\":[0.0,0.0,0.0]},\"scale\":[1.0,1.0,1.0],\"translation\":[0.0,-0.7300141022727273,0.9733521363636364]}},{\"id\":\"frame_dielectric_wall_5\",\"parent\":\"world\",\"transform\":{\"rotation\":{\"kind\":\"euler_xyz\",\"value\":[0.0,0.0,0.0]},\"scale\":[1.0,1.0,1.0],\"translation\":[0.0,0.7300141022727273,0.9733521363636364]}},{\"id\":\"frame_ground\",\"parent\":\"world\",\"transform\":{\"rotation\":{\"kind\":\"euler_xyz\",\"value\":[0.0,0.0,0.0]},\"scale\":[1.0,1.0,1.0],\"translation\":[0.0,0.0,0.0]}}],\"materials\":[{\"aliases\":[\"PLA\"],\"backend_names\":{},\"composition\":[],\"domains\":{\"em\":{\"conductivity\":{\"kind\":\"constant\",\"source_ref\":\"source_user\",\"unit\":\"S/m\",\"value\":0.0},\"loss_tangent\":{\"kind\":\"constant\",\"source_ref\":\"source_user\",\"value\":0.01},\"relative_permeability\":{\"kind\":\"constant\",\"source_ref\":\"source_user\",\"value\":1.0},\"relative_permittivity\":{\"kind\":\"constant\",\"source_ref\":\"source_user\",\"value\":2.55}}},\"id\":\"mat_pla\",\"name\":\"PLA\",\"provenance\":[{\"id\":\"source_user\",\"kind\":\"user\",\"label\":\"Explicit design material constants; not measured or vendor certified\"}]}],\"metadata\":{\"canonical_design\":{\"kind\":\"hollow_cube_unit_cell\",\"request\":{\"edge_lambda\":0.5,\"eps_r\":2.55,\"frequency_ghz\":77,\"loss_tangent\":0.01,\"material_name\":\"PLA\",\"pitch_lambda\":0.6,\"sweep_points\":9,\"void_lambda\":0.25},\"request_encoding\":\"metaclaw.hfss-native-yaml/3\",\"request_sha256\":\"1923f4990928013a0a28995fef58323100366bc6aeff3ab0646cc803d538f34a\"},\"created_at\":\"2026-09-22T00:00:00+00:00\",\"id\":\"design_1923f4990928013a0a28995f\",\"intent\":{\"audience\":\"unknown\",\"metrics\":[],\"summary\":\"Ground-backed periodic hollow dielectric cube; explicit material assumptions; normal-incidence two-mode Floquet S11\",\"task_type\":\"custom\"},\"source_refs\":[{\"id\":\"source_user\",\"kind\":\"user\",\"label\":\"Explicit design request 1923f4990928013a0a28995fef58323100366bc6aeff3ab0646cc803d538f34a\"}]},\"nodes\":[{\"frame\":\"frame_dielectric_wall_0\",\"geometry\":{\"kind\":\"box\",\"parameters\":{\"size\":[1.9467042727272728,1.9467042727272728,0.4866760681818182]}},\"id\":\"dielectric_wall_0\",\"kind\":\"object\",\"label\":\"dielectric_wall_0\",\"material_slots\":[{\"material_id\":\"mat_pla\",\"slot\":\"body\"}],\"semantic_tags\":[]},{\"frame\":\"frame_dielectric_wall_1\",\"geometry\":{\"kind\":\"box\",\"parameters\":{\"size\":[1.9467042727272728,1.9467042727272728,0.4866760681818182]}},\"id\":\"dielectric_wall_1\",\"kind\":\"object\",\"label\":\"dielectric_wall_1\",\"material_slots\":[{\"material_id\":\"mat_pla\",\"slot\":\"body\"}],\"semantic_tags\":[]},{\"frame\":\"frame_dielectric_wall_2\",\"geometry\":{\"kind\":\"box\",\"parameters\":{\"size\":[0.4866760681818182,1.9467042727272728,0.9733521363636364]}},\"id\":\"dielectric_wall_2\",\"kind\":\"object\",\"label\":\"dielectric_wall_2\",\"material_slots\":[{\"material_id\":\"mat_pla\",\"slot\":\"body\"}],\"semantic_tags\":[]},{\"frame\":\"frame_dielectric_wall_3\",\"geometry\":{\"kind\":\"box\",\"parameters\":{\"size\":[0.4866760681818182,1.9467042727272728,0.9733521363636364]}},\"id\":\"dielectric_wall_3\",\"kind\":\"object\",\"label\":\"dielectric_wall_3\",\"material_slots\":[{\"material_id\":\"mat_pla\",\"slot\":\"body\"}],\"semantic_tags\":[]},{\"frame\":\"frame_dielectric_wall_4\",\"geometry\":{\"kind\":\"box\",\"parameters\":{\"size\":[0.9733521363636364,0.4866760681818182,0.9733521363636364]}},\"id\":\"dielectric_wall_4\",\"kind\":\"object\",\"label\":\"dielectric_wall_4\",\"material_slots\":[{\"material_id\":\"mat_pla\",\"slot\":\"body\"}],\"semantic_tags\":[]},{\"frame\":\"frame_dielectric_wall_5\",\"geometry\":{\"kind\":\"box\",\"parameters\":{\"size\":[0.9733521363636364,0.4866760681818182,0.9733521363636364]}},\"id\":\"dielectric_wall_5\",\"kind\":\"object\",\"label\":\"dielectric_wall_5\",\"material_slots\":[{\"material_id\":\"mat_pla\",\"slot\":\"body\"}],\"semantic_tags\":[]},{\"frame\":\"frame_ground\",\"geometry\":{\"kind\":\"plane\",\"parameters\":{\"orientation\":\"XY\",\"size\":[2.3360451272727274,2.3360451272727274]}},\"id\":\"ground\",\"kind\":\"object\",\"label\":\"ground\",\"material_slots\":[],\"semantic_tags\":[]}],\"relations\":[],\"schema\":{\"name\":\"metaclaw.simir\",\"version\":\"0.1\"},\"sensors\":[],\"studies\":[{\"frequency\":{\"unit\":\"GHz\",\"value\":77.0},\"id\":\"study_design\",\"kind\":\"fem_frequency_domain\",\"mesh\":{\"local_refinements\":[{\"id\":\"mesh_wall_0\",\"max_cell_size\":{\"unit\":\"mm\",\"value\":0.2433380340909091},\"target\":\"dielectric_wall_0\"},{\"id\":\"mesh_wall_1\",\"max_cell_size\":{\"unit\":\"mm\",\"value\":0.2433380340909091},\"target\":\"dielectric_wall_1\"},{\"id\":\"mesh_wall_2\",\"max_cell_size\":{\"unit\":\"mm\",\"value\":0.2433380340909091},\"target\":\"dielectric_wall_2\"},{\"id\":\"mesh_wall_3\",\"max_cell_size\":{\"unit\":\"mm\",\"value\":0.2433380340909091},\"target\":\"dielectric_wall_3\"},{\"id\":\"mesh_wall_4\",\"max_cell_size\":{\"unit\":\"mm\",\"value\":0.2433380340909091},\"target\":\"dielectric_wall_4\"},{\"id\":\"mesh_wall_5\",\"max_cell_size\":{\"unit\":\"mm\",\"value\":0.2433380340909091},\"target\":\"dielectric_wall_5\"}],\"resolution\":\"adaptive\"},\"outputs\":[{\"format\":\"touchstone\",\"kind\":\"s_parameters\",\"properties\":{\"sweep\":\"DesignSweep\"},\"target\":\"full_network\"},{\"format\":\"csv\",\"kind\":\"s_parameters\",\"properties\":{\"expression\":\"dB(S(1,1))\",\"report_name\":\"Design_S11\",\"setup_sweep\":\"DesignSweep\"},\"target\":\"S11\"}],\"solver_hints\":{\"evidence_policy\":{\"basis_order\":1,\"current_adapter_applies_setup_policy\":true,\"max_delta_s\":0.02,\"maximum_passes\":12,\"minimum_converged_passes\":2,\"minimum_passes\":2,\"percent_refinement\":30},\"hfss_solution_type\":\"modal\",\"resource_policy\":{\"policy_id\":\"hfss-acquisition-resource-ramp-v1\",\"policy_uri\":\"python/simulation/adapters/assets/resource-policy-v1.yaml\",\"requested_cores\":4,\"requested_gpus\":0,\"requested_tasks\":1,\"require_configuration_restoration\":true,\"require_vendor_actual_equals_requested\":true}},\"sweeps\":[{\"name\":\"DesignSweep\",\"points\":9,\"start\":{\"unit\":\"GHz\",\"value\":69.3},\"stop\":{\"unit\":\"GHz\",\"value\":84.7},\"sweep_type\":\"Discrete\"}],\"target_nodes\":[\"dielectric_wall_0\",\"dielectric_wall_1\",\"dielectric_wall_2\",\"dielectric_wall_3\",\"dielectric_wall_4\",\"dielectric_wall_5\",\"ground\"]}],\"units\":{\"angle\":\"deg\",\"frequency\":\"GHz\",\"length\":\"mm\",\"temperature\":\"K\",\"time\":\"ns\"}}",
  "simir_sha256": "d4de732283c0a2d7fd06340f26d17772d701ca70fc3d2a1b03b1de2ef110037d"
 },
 {
  "created_at": "2026-09-22T00:00:00+00:00",
  "dimensions": {
   "edge_mm": 1.9467042727272728,
   "pitch_mm": 2.3360451272727274,
   "port_offset_mm": 0.9733521363636364,
   "units": "mm",
   "void_mm": 0.9733521363636364,
   "wall_mm": 0.4866760681818182,
   "wavelength_mm": 3.8934085454545455
  },
  "geometry_ir": [
   {
    "center": [
     0,
     0,
     0.2433380340909091
    ],
    "eps_r": 2.55,
    "material": "PLA",
    "name": "wall_0",
    "op": "box",
    "size": [
     1.9467042727272728,
     1.9467042727272728,
     0.4866760681818182
    ]
   },
   {
    "center": [
     0,
     0,
     1.7033662386363637
    ],
    "eps_r": 2.55,
    "material": "PLA",
    "name": "wall_1",
    "op": "box",
    "size": [
     1.9467042727272728,
     1.9467042727272728,
     0.4866760681818182
    ]
   },
   {
    "center": [
     -0.7300141022727273,
     0,
     0.9733521363636364
    ],
    "eps_r": 2.55,
    "material": "PLA",
    "name": "wall_2",
    "op": "box",
    "size": [
     0.4866760681818182,
     1.9467042727272728,
     0.9733521363636364
    ]
   },
   {
    "center": [
     0.7300141022727273,
     0,
     0.9733521363636364
    ],
    "eps_r": 2.55,
    "material": "PLA",
    "name": "wall_3",
    "op": "box",
    "size": [
     0.4866760681818182,
     1.9467042727272728,
     0.9733521363636364
    ]
   },
   {
    "center": [
     0,
     -0.7300141022727273,
     0.9733521363636364
    ],
    "eps_r": 2.55,
    "material": "PLA",
    "name": "wall_4",
    "op": "box",
    "size": [
     0.9733521363636364,
     0.4866760681818182,
     0.9733521363636364
    ]
   },
   {
    "center": [
     0,
     0.7300141022727273,
     0.9733521363636364
    ],
    "eps_r": 2.55,
    "material": "PLA",
    "name": "wall_5",
    "op": "box",
    "size": [
     0.9733521363636364,
     0.4866760681818182,
     0.9733521363636364
    ]
   },
   {
    "material": "PEC",
    "op": "ground_plane",
    "size": [
     2.3360451272727274,
     2.3360451272727274
    ],
    "thickness": 0,
    "z": 0
   }
  ],
  "request": {
   "edge_lambda": 0.5,
   "eps_r": 2.55,
   "frequency_ghz": 77,
   "loss_tangent": 0.01,
   "material_name": "PLA",
   "pitch_lambda": 0.6,
   "void_lambda": 0.25
  },
  "request_sha256": "dfb8d258bb757bae463ebfc334d3f09c547bf125facef705fff5fe529ea93d22",
  "serialized_without_policy_identity": "{\"adapter_policy\":{\"accuracy_mode\":\"engineering\",\"allow_surrogates\":false,\"preferred_targets\":[\"hfss\"],\"require_loss_report\":true},\"boundaries\":[{\"id\":\"pec_ground\",\"kind\":\"pec\",\"properties\":{\"assignment\":\"object\"},\"target\":\"ground\"},{\"id\":\"periodic_xy\",\"kind\":\"periodic\",\"properties\":{\"axes\":[\"x\",\"y\"],\"phase_delay\":\"UseScanAngle\",\"phase_delay_param1\":\"0deg\",\"phase_delay_param2\":\"0deg\"},\"target\":\"domain\"}],\"excitations\":[{\"frame\":\"world\",\"frequency\":{\"unit\":\"GHz\",\"value\":77.0},\"id\":\"P1\",\"kind\":\"floquet_port\",\"polarization\":\"TE\",\"waveform\":{\"deembed_distance\":{\"unit\":\"mm\",\"value\":0.9733521363636364},\"location\":\"top\",\"modes\":2,\"port_offset\":{\"unit\":\"mm\",\"value\":0.9733521363636364},\"renormalize\":false}}],\"frames\":[{\"id\":\"world\",\"parent\":null,\"transform\":{\"rotation\":{\"kind\":\"euler_xyz\",\"value\":[0.0,0.0,0.0]},\"scale\":[1.0,1.0,1.0],\"translation\":[0.0,0.0,0.0]}},{\"id\":\"frame_dielectric_wall_0\",\"parent\":\"world\",\"transform\":{\"rotation\":{\"kind\":\"euler_xyz\",\"value\":[0.0,0.0,0.0]},\"scale\":[1.0,1.0,1.0],\"translation\":[0.0,0.0,0.2433380340909091]}},{\"id\":\"frame_dielectric_wall_1\",\"parent\":\"world\",\"transform\":{\"rotation\":{\"kind\":\"euler_xyz\",\"value\":[0.0,0.0,0.0]},\"scale\":[1.0,1.0,1.0],\"translation\":[0.0,0.0,1.7033662386363637]}},{\"id\":\"frame_dielectric_wall_2\",\"parent\":\"world\",\"transform\":{\"rotation\":{\"kind\":\"euler_xyz\",\"value\":[0.0,0.0,0.0]},\"scale\":[1.0,1.0,1.0],\"translation\":[-0.7300141022727273,0.0,0.9733521363636364]}},{\"id\":\"frame_dielectric_wall_3\",\"parent\":\"world\",\"transform\":{\"rotation\":{\"kind\":\"euler_xyz\",\"value\":[0.0,0.0,0.0]},\"scale\":[1.0,1.0,1.0],\"translation\":[0.7300141022727273,0.0,0.9733521363636364]}},{\"id\":\"frame_dielectric_wall_4\",\"parent\":\"world\",\"transform\":{\"rotation\":{\"kind\":\"euler_xyz\",\"value\":[0.0,0.0,0.0]},\"scale\":[1.0,1.0,1.0],\"translation\":[0.0,-0.7300141022727273,0.9733521363636364]}},{\"id\":\"frame_dielectric_wall_5\",\"parent\":\"world\",\"transform\":{\"rotation\":{\"kind\":\"euler_xyz\",\"value\":[0.0,0.0,0.0]},\"scale\":[1.0,1.0,1.0],\"translation\":[0.0,0.7300141022727273,0.9733521363636364]}},{\"id\":\"frame_ground\",\"parent\":\"world\",\"transform\":{\"rotation\":{\"kind\":\"euler_xyz\",\"value\":[0.0,0.0,0.0]},\"scale\":[1.0,1.0,1.0],\"translation\":[0.0,0.0,0.0]}}],\"materials\":[{\"aliases\":[\"PLA\"],\"backend_names\":{},\"composition\":[],\"domains\":{\"em\":{\"conductivity\":{\"kind\":\"constant\",\"source_ref\":\"source_user\",\"unit\":\"S/m\",\"value\":0.0},\"loss_tangent\":{\"kind\":\"constant\",\"source_ref\":\"source_user\",\"value\":0.01},\"relative_permeability\":{\"kind\":\"constant\",\"source_ref\":\"source_user\",\"value\":1.0},\"relative_permittivity\":{\"kind\":\"constant\",\"source_ref\":\"source_user\",\"value\":2.55}}},\"id\":\"mat_pla\",\"name\":\"PLA\",\"provenance\":[{\"id\":\"source_user\",\"kind\":\"user\",\"label\":\"Explicit design material constants; not measured or vendor certified\"}]}],\"metadata\":{\"canonical_design\":{\"kind\":\"hollow_cube_unit_cell\",\"request\":{\"edge_lambda\":0.5,\"eps_r\":2.55,\"frequency_ghz\":77,\"loss_tangent\":0.01,\"material_name\":\"PLA\",\"pitch_lambda\":0.6,\"sweep_points\":21,\"void_lambda\":0.25},\"request_encoding\":\"metaclaw.hfss-native-yaml/3\",\"request_sha256\":\"dfb8d258bb757bae463ebfc334d3f09c547bf125facef705fff5fe529ea93d22\"},\"created_at\":\"2026-09-22T00:00:00+00:00\",\"id\":\"design_dfb8d258bb757bae463ebfc3\",\"intent\":{\"audience\":\"unknown\",\"metrics\":[],\"summary\":\"Ground-backed periodic hollow dielectric cube; explicit material assumptions; normal-incidence two-mode Floquet S11\",\"task_type\":\"custom\"},\"source_refs\":[{\"id\":\"source_user\",\"kind\":\"user\",\"label\":\"Explicit design request dfb8d258bb757bae463ebfc334d3f09c547bf125facef705fff5fe529ea93d22\"}]},\"nodes\":[{\"frame\":\"frame_dielectric_wall_0\",\"geometry\":{\"kind\":\"box\",\"parameters\":{\"size\":[1.9467042727272728,1.9467042727272728,0.4866760681818182]}},\"id\":\"dielectric_wall_0\",\"kind\":\"object\",\"label\":\"dielectric_wall_0\",\"material_slots\":[{\"material_id\":\"mat_pla\",\"slot\":\"body\"}],\"semantic_tags\":[]},{\"frame\":\"frame_dielectric_wall_1\",\"geometry\":{\"kind\":\"box\",\"parameters\":{\"size\":[1.9467042727272728,1.9467042727272728,0.4866760681818182]}},\"id\":\"dielectric_wall_1\",\"kind\":\"object\",\"label\":\"dielectric_wall_1\",\"material_slots\":[{\"material_id\":\"mat_pla\",\"slot\":\"body\"}],\"semantic_tags\":[]},{\"frame\":\"frame_dielectric_wall_2\",\"geometry\":{\"kind\":\"box\",\"parameters\":{\"size\":[0.4866760681818182,1.9467042727272728,0.9733521363636364]}},\"id\":\"dielectric_wall_2\",\"kind\":\"object\",\"label\":\"dielectric_wall_2\",\"material_slots\":[{\"material_id\":\"mat_pla\",\"slot\":\"body\"}],\"semantic_tags\":[]},{\"frame\":\"frame_dielectric_wall_3\",\"geometry\":{\"kind\":\"box\",\"parameters\":{\"size\":[0.4866760681818182,1.9467042727272728,0.9733521363636364]}},\"id\":\"dielectric_wall_3\",\"kind\":\"object\",\"label\":\"dielectric_wall_3\",\"material_slots\":[{\"material_id\":\"mat_pla\",\"slot\":\"body\"}],\"semantic_tags\":[]},{\"frame\":\"frame_dielectric_wall_4\",\"geometry\":{\"kind\":\"box\",\"parameters\":{\"size\":[0.9733521363636364,0.4866760681818182,0.9733521363636364]}},\"id\":\"dielectric_wall_4\",\"kind\":\"object\",\"label\":\"dielectric_wall_4\",\"material_slots\":[{\"material_id\":\"mat_pla\",\"slot\":\"body\"}],\"semantic_tags\":[]},{\"frame\":\"frame_dielectric_wall_5\",\"geometry\":{\"kind\":\"box\",\"parameters\":{\"size\":[0.9733521363636364,0.4866760681818182,0.9733521363636364]}},\"id\":\"dielectric_wall_5\",\"kind\":\"object\",\"label\":\"dielectric_wall_5\",\"material_slots\":[{\"material_id\":\"mat_pla\",\"slot\":\"body\"}],\"semantic_tags\":[]},{\"frame\":\"frame_ground\",\"geometry\":{\"kind\":\"plane\",\"parameters\":{\"orientation\":\"XY\",\"size\":[2.3360451272727274,2.3360451272727274]}},\"id\":\"ground\",\"kind\":\"object\",\"label\":\"ground\",\"material_slots\":[],\"semantic_tags\":[]}],\"relations\":[],\"schema\":{\"name\":\"metaclaw.simir\",\"version\":\"0.1\"},\"sensors\":[],\"studies\":[{\"frequency\":{\"unit\":\"GHz\",\"value\":77.0},\"id\":\"study_design\",\"kind\":\"fem_frequency_domain\",\"mesh\":{\"local_refinements\":[{\"id\":\"mesh_wall_0\",\"max_cell_size\":{\"unit\":\"mm\",\"value\":0.2433380340909091},\"target\":\"dielectric_wall_0\"},{\"id\":\"mesh_wall_1\",\"max_cell_size\":{\"unit\":\"mm\",\"value\":0.2433380340909091},\"target\":\"dielectric_wall_1\"},{\"id\":\"mesh_wall_2\",\"max_cell_size\":{\"unit\":\"mm\",\"value\":0.2433380340909091},\"target\":\"dielectric_wall_2\"},{\"id\":\"mesh_wall_3\",\"max_cell_size\":{\"unit\":\"mm\",\"value\":0.2433380340909091},\"target\":\"dielectric_wall_3\"},{\"id\":\"mesh_wall_4\",\"max_cell_size\":{\"unit\":\"mm\",\"value\":0.2433380340909091},\"target\":\"dielectric_wall_4\"},{\"id\":\"mesh_wall_5\",\"max_cell_size\":{\"unit\":\"mm\",\"value\":0.2433380340909091},\"target\":\"dielectric_wall_5\"}],\"resolution\":\"adaptive\"},\"outputs\":[{\"format\":\"touchstone\",\"kind\":\"s_parameters\",\"properties\":{\"sweep\":\"DesignSweep\"},\"target\":\"full_network\"},{\"format\":\"csv\",\"kind\":\"s_parameters\",\"properties\":{\"expression\":\"dB(S(1,1))\",\"report_name\":\"Design_S11\",\"setup_sweep\":\"DesignSweep\"},\"target\":\"S11\"}],\"solver_hints\":{\"evidence_policy\":{\"basis_order\":1,\"current_adapter_applies_setup_policy\":true,\"max_delta_s\":0.02,\"maximum_passes\":12,\"minimum_converged_passes\":2,\"minimum_passes\":2,\"percent_refinement\":30},\"hfss_solution_type\":\"modal\",\"resource_policy\":{\"policy_id\":\"hfss-acquisition-resource-ramp-v1\",\"policy_uri\":\"python/simulation/adapters/assets/resource-policy-v1.yaml\",\"requested_cores\":4,\"requested_gpus\":0,\"requested_tasks\":1,\"require_configuration_restoration\":true,\"require_vendor_actual_equals_requested\":true}},\"sweeps\":[{\"name\":\"DesignSweep\",\"points\":21,\"start\":{\"unit\":\"GHz\",\"value\":69.3},\"stop\":{\"unit\":\"GHz\",\"value\":84.7},\"sweep_type\":\"Discrete\"}],\"target_nodes\":[\"dielectric_wall_0\",\"dielectric_wall_1\",\"dielectric_wall_2\",\"dielectric_wall_3\",\"dielectric_wall_4\",\"dielectric_wall_5\",\"ground\"]}],\"units\":{\"angle\":\"deg\",\"frequency\":\"GHz\",\"length\":\"mm\",\"temperature\":\"K\",\"time\":\"ns\"}}",
  "simir_sha256": "f5fa5ca331114b54acc5b1ff20aded93e806116df0014520712a1ee8c7fd85a5"
 },
 {
  "created_at": "2026-09-22T00:00:00+00:00",
  "dimensions": {
   "edge_mm": 4.2827494,
   "pitch_mm": 5.35343675,
   "port_offset_mm": 2.676718375,
   "units": "mm",
   "void_mm": 2.1413747,
   "wall_mm": 1.07068735,
   "wavelength_mm": 10.7068735
  },
  "geometry_ir": [
   {
    "center": [
     0,
     0,
     0.535343675
    ],
    "eps_r": 3.55,
    "material": "RO4003C",
    "name": "wall_0",
    "op": "box",
    "size": [
     4.2827494,
     4.2827494,
     1.07068735
    ]
   },
   {
    "center": [
     0,
     0,
     3.747405725
    ],
    "eps_r": 3.55,
    "material": "RO4003C",
    "name": "wall_1",
    "op": "box",
    "size": [
     4.2827494,
     4.2827494,
     1.07068735
    ]
   },
   {
    "center": [
     -1.606031025,
     0,
     2.1413747
    ],
    "eps_r": 3.55,
    "material": "RO4003C",
    "name": "wall_2",
    "op": "box",
    "size": [
     1.07068735,
     4.2827494,
     2.1413747
    ]
   },
   {
    "center": [
     1.606031025,
     0,
     2.1413747
    ],
    "eps_r": 3.55,
    "material": "RO4003C",
    "name": "wall_3",
    "op": "box",
    "size": [
     1.07068735,
     4.2827494,
     2.1413747
    ]
   },
   {
    "center": [
     0,
     -1.606031025,
     2.1413747
    ],
    "eps_r": 3.55,
    "material": "RO4003C",
    "name": "wall_4",
    "op": "box",
    "size": [
     2.1413747,
     1.07068735,
     2.1413747
    ]
   },
   {
    "center": [
     0,
     1.606031025,
     2.1413747
    ],
    "eps_r": 3.55,
    "material": "RO4003C",
    "name": "wall_5",
    "op": "box",
    "size": [
     2.1413747,
     1.07068735,
     2.1413747
    ]
   },
   {
    "material": "PEC",
    "op": "ground_plane",
    "size": [
     5.35343675,
     5.35343675
    ],
    "thickness": 0,
    "z": 0
   }
  ],
  "request": {
   "edge_lambda": 0.4,
   "eps_r": 3.55,
   "frequency_ghz": 28,
   "loss_tangent": 0.0027,
   "material_name": "RO4003C",
   "pitch_lambda": 0.5,
   "sweep_points": 21,
   "void_lambda": 0.2
  },
  "request_sha256": "b527adf75edb7589167d19dcd1d754501fb77df13858d4b6834f038eceed6c98",
  "serialized_without_policy_identity": "{\"adapter_policy\":{\"accuracy_mode\":\"engineering\",\"allow_surrogates\":false,\"preferred_targets\":[\"hfss\"],\"require_loss_report\":true},\"boundaries\":[{\"id\":\"pec_ground\",\"kind\":\"pec\",\"properties\":{\"assignment\":\"object\"},\"target\":\"ground\"},{\"id\":\"periodic_xy\",\"kind\":\"periodic\",\"properties\":{\"axes\":[\"x\",\"y\"],\"phase_delay\":\"UseScanAngle\",\"phase_delay_param1\":\"0deg\",\"phase_delay_param2\":\"0deg\"},\"target\":\"domain\"}],\"excitations\":[{\"frame\":\"world\",\"frequency\":{\"unit\":\"GHz\",\"value\":28.0},\"id\":\"P1\",\"kind\":\"floquet_port\",\"polarization\":\"TE\",\"waveform\":{\"deembed_distance\":{\"unit\":\"mm\",\"value\":2.676718375},\"location\":\"top\",\"modes\":2,\"port_offset\":{\"unit\":\"mm\",\"value\":2.676718375},\"renormalize\":false}}],\"frames\":[{\"id\":\"world\",\"parent\":null,\"transform\":{\"rotation\":{\"kind\":\"euler_xyz\",\"value\":[0.0,0.0,0.0]},\"scale\":[1.0,1.0,1.0],\"translation\":[0.0,0.0,0.0]}},{\"id\":\"frame_dielectric_wall_0\",\"parent\":\"world\",\"transform\":{\"rotation\":{\"kind\":\"euler_xyz\",\"value\":[0.0,0.0,0.0]},\"scale\":[1.0,1.0,1.0],\"translation\":[0.0,0.0,0.535343675]}},{\"id\":\"frame_dielectric_wall_1\",\"parent\":\"world\",\"transform\":{\"rotation\":{\"kind\":\"euler_xyz\",\"value\":[0.0,0.0,0.0]},\"scale\":[1.0,1.0,1.0],\"translation\":[0.0,0.0,3.747405725]}},{\"id\":\"frame_dielectric_wall_2\",\"parent\":\"world\",\"transform\":{\"rotation\":{\"kind\":\"euler_xyz\",\"value\":[0.0,0.0,0.0]},\"scale\":[1.0,1.0,1.0],\"translation\":[-1.606031025,0.0,2.1413747]}},{\"id\":\"frame_dielectric_wall_3\",\"parent\":\"world\",\"transform\":{\"rotation\":{\"kind\":\"euler_xyz\",\"value\":[0.0,0.0,0.0]},\"scale\":[1.0,1.0,1.0],\"translation\":[1.606031025,0.0,2.1413747]}},{\"id\":\"frame_dielectric_wall_4\",\"parent\":\"world\",\"transform\":{\"rotation\":{\"kind\":\"euler_xyz\",\"value\":[0.0,0.0,0.0]},\"scale\":[1.0,1.0,1.0],\"translation\":[0.0,-1.606031025,2.1413747]}},{\"id\":\"frame_dielectric_wall_5\",\"parent\":\"world\",\"transform\":{\"rotation\":{\"kind\":\"euler_xyz\",\"value\":[0.0,0.0,0.0]},\"scale\":[1.0,1.0,1.0],\"translation\":[0.0,1.606031025,2.1413747]}},{\"id\":\"frame_ground\",\"parent\":\"world\",\"transform\":{\"rotation\":{\"kind\":\"euler_xyz\",\"value\":[0.0,0.0,0.0]},\"scale\":[1.0,1.0,1.0],\"translation\":[0.0,0.0,0.0]}}],\"materials\":[{\"aliases\":[\"RO4003C\"],\"backend_names\":{},\"composition\":[],\"domains\":{\"em\":{\"conductivity\":{\"kind\":\"constant\",\"source_ref\":\"source_user\",\"unit\":\"S/m\",\"value\":0.0},\"loss_tangent\":{\"kind\":\"constant\",\"source_ref\":\"source_user\",\"value\":0.0027},\"relative_permeability\":{\"kind\":\"constant\",\"source_ref\":\"source_user\",\"value\":1.0},\"relative_permittivity\":{\"kind\":\"constant\",\"source_ref\":\"source_user\",\"value\":3.55}}},\"id\":\"mat_ro4003c\",\"name\":\"RO4003C\",\"provenance\":[{\"id\":\"source_user\",\"kind\":\"user\",\"label\":\"Explicit design material constants; not measured or vendor certified\"}]}],\"metadata\":{\"canonical_design\":{\"kind\":\"hollow_cube_unit_cell\",\"request\":{\"edge_lambda\":0.4,\"eps_r\":3.55,\"frequency_ghz\":28,\"loss_tangent\":0.0027,\"material_name\":\"RO4003C\",\"pitch_lambda\":0.5,\"sweep_points\":21,\"void_lambda\":0.2},\"request_encoding\":\"metaclaw.hfss-native-yaml/3\",\"request_sha256\":\"b527adf75edb7589167d19dcd1d754501fb77df13858d4b6834f038eceed6c98\"},\"created_at\":\"2026-09-22T00:00:00+00:00\",\"id\":\"design_b527adf75edb7589167d19dc\",\"intent\":{\"audience\":\"unknown\",\"metrics\":[],\"summary\":\"Ground-backed periodic hollow dielectric cube; explicit material assumptions; normal-incidence two-mode Floquet S11\",\"task_type\":\"custom\"},\"source_refs\":[{\"id\":\"source_user\",\"kind\":\"user\",\"label\":\"Explicit design request b527adf75edb7589167d19dcd1d754501fb77df13858d4b6834f038eceed6c98\"}]},\"nodes\":[{\"frame\":\"frame_dielectric_wall_0\",\"geometry\":{\"kind\":\"box\",\"parameters\":{\"size\":[4.2827494,4.2827494,1.07068735]}},\"id\":\"dielectric_wall_0\",\"kind\":\"object\",\"label\":\"dielectric_wall_0\",\"material_slots\":[{\"material_id\":\"mat_ro4003c\",\"slot\":\"body\"}],\"semantic_tags\":[]},{\"frame\":\"frame_dielectric_wall_1\",\"geometry\":{\"kind\":\"box\",\"parameters\":{\"size\":[4.2827494,4.2827494,1.07068735]}},\"id\":\"dielectric_wall_1\",\"kind\":\"object\",\"label\":\"dielectric_wall_1\",\"material_slots\":[{\"material_id\":\"mat_ro4003c\",\"slot\":\"body\"}],\"semantic_tags\":[]},{\"frame\":\"frame_dielectric_wall_2\",\"geometry\":{\"kind\":\"box\",\"parameters\":{\"size\":[1.07068735,4.2827494,2.1413747]}},\"id\":\"dielectric_wall_2\",\"kind\":\"object\",\"label\":\"dielectric_wall_2\",\"material_slots\":[{\"material_id\":\"mat_ro4003c\",\"slot\":\"body\"}],\"semantic_tags\":[]},{\"frame\":\"frame_dielectric_wall_3\",\"geometry\":{\"kind\":\"box\",\"parameters\":{\"size\":[1.07068735,4.2827494,2.1413747]}},\"id\":\"dielectric_wall_3\",\"kind\":\"object\",\"label\":\"dielectric_wall_3\",\"material_slots\":[{\"material_id\":\"mat_ro4003c\",\"slot\":\"body\"}],\"semantic_tags\":[]},{\"frame\":\"frame_dielectric_wall_4\",\"geometry\":{\"kind\":\"box\",\"parameters\":{\"size\":[2.1413747,1.07068735,2.1413747]}},\"id\":\"dielectric_wall_4\",\"kind\":\"object\",\"label\":\"dielectric_wall_4\",\"material_slots\":[{\"material_id\":\"mat_ro4003c\",\"slot\":\"body\"}],\"semantic_tags\":[]},{\"frame\":\"frame_dielectric_wall_5\",\"geometry\":{\"kind\":\"box\",\"parameters\":{\"size\":[2.1413747,1.07068735,2.1413747]}},\"id\":\"dielectric_wall_5\",\"kind\":\"object\",\"label\":\"dielectric_wall_5\",\"material_slots\":[{\"material_id\":\"mat_ro4003c\",\"slot\":\"body\"}],\"semantic_tags\":[]},{\"frame\":\"frame_ground\",\"geometry\":{\"kind\":\"plane\",\"parameters\":{\"orientation\":\"XY\",\"size\":[5.35343675,5.35343675]}},\"id\":\"ground\",\"kind\":\"object\",\"label\":\"ground\",\"material_slots\":[],\"semantic_tags\":[]}],\"relations\":[],\"schema\":{\"name\":\"metaclaw.simir\",\"version\":\"0.1\"},\"sensors\":[],\"studies\":[{\"frequency\":{\"unit\":\"GHz\",\"value\":28.0},\"id\":\"study_design\",\"kind\":\"fem_frequency_domain\",\"mesh\":{\"local_refinements\":[{\"id\":\"mesh_wall_0\",\"max_cell_size\":{\"unit\":\"mm\",\"value\":0.535343675},\"target\":\"dielectric_wall_0\"},{\"id\":\"mesh_wall_1\",\"max_cell_size\":{\"unit\":\"mm\",\"value\":0.535343675},\"target\":\"dielectric_wall_1\"},{\"id\":\"mesh_wall_2\",\"max_cell_size\":{\"unit\":\"mm\",\"value\":0.535343675},\"target\":\"dielectric_wall_2\"},{\"id\":\"mesh_wall_3\",\"max_cell_size\":{\"unit\":\"mm\",\"value\":0.535343675},\"target\":\"dielectric_wall_3\"},{\"id\":\"mesh_wall_4\",\"max_cell_size\":{\"unit\":\"mm\",\"value\":0.535343675},\"target\":\"dielectric_wall_4\"},{\"id\":\"mesh_wall_5\",\"max_cell_size\":{\"unit\":\"mm\",\"value\":0.535343675},\"target\":\"dielectric_wall_5\"}],\"resolution\":\"adaptive\"},\"outputs\":[{\"format\":\"touchstone\",\"kind\":\"s_parameters\",\"properties\":{\"sweep\":\"DesignSweep\"},\"target\":\"full_network\"},{\"format\":\"csv\",\"kind\":\"s_parameters\",\"properties\":{\"expression\":\"dB(S(1,1))\",\"report_name\":\"Design_S11\",\"setup_sweep\":\"DesignSweep\"},\"target\":\"S11\"}],\"solver_hints\":{\"evidence_policy\":{\"basis_order\":1,\"current_adapter_applies_setup_policy\":true,\"max_delta_s\":0.02,\"maximum_passes\":12,\"minimum_converged_passes\":2,\"minimum_passes\":2,\"percent_refinement\":30},\"hfss_solution_type\":\"modal\",\"resource_policy\":{\"policy_id\":\"hfss-acquisition-resource-ramp-v1\",\"policy_uri\":\"python/simulation/adapters/assets/resource-policy-v1.yaml\",\"requested_cores\":4,\"requested_gpus\":0,\"requested_tasks\":1,\"require_configuration_restoration\":true,\"require_vendor_actual_equals_requested\":true}},\"sweeps\":[{\"name\":\"DesignSweep\",\"points\":21,\"start\":{\"unit\":\"GHz\",\"value\":25.2},\"stop\":{\"unit\":\"GHz\",\"value\":30.800000000000004},\"sweep_type\":\"Discrete\"}],\"target_nodes\":[\"dielectric_wall_0\",\"dielectric_wall_1\",\"dielectric_wall_2\",\"dielectric_wall_3\",\"dielectric_wall_4\",\"dielectric_wall_5\",\"ground\"]}],\"units\":{\"angle\":\"deg\",\"frequency\":\"GHz\",\"length\":\"mm\",\"temperature\":\"K\",\"time\":\"ns\"}}",
  "simir_sha256": "f8e81f6fbe4802900ac701778552750c950cece2e199bc7900214e0a239b0045"
 }
]
