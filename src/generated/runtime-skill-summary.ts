/* eslint-disable */
/**
 * GENERATED FILE. The YAML files under python/simulation/skills are authoritative.
 * Run `npm run generate:runtime-skill-summary` instead of editing this file.
 * Flags below are catalog declarations, never solver/runtime/scientific evidence.
 */

function deepFreeze<T>(value: T): T {
  if (value !== null && typeof value === "object" && !Object.isFrozen(value)) {
    for (const child of Object.values(value as Record<string, unknown>)) {
      deepFreeze(child);
    }
    Object.freeze(value);
  }
  return value;
}

export const RUNTIME_SKILL_SUMMARY_SCHEMA = "metaclaw.runtime-skill-summary/2.0" as const;
export const RUNTIME_SKILL_PROFILE_SCHEMA = "metaclaw.runtime-skill-profile/1.0" as const;
export const RUNTIME_SKILL_SUMMARY_SHA256 = "a8d00bd5662b5b4c2f7c3acb23d5abf7adb61fecacf3f025f1118594297e8079" as const;
export const RUNTIME_SKILL_SUMMARY_EVIDENCE_NOTICE = "Profile flags describe catalog gating only; they do not prove solver availability, execution, convergence, or scientific validity." as const;
export const RUNTIME_SKILL_ENGINE_CATALOG = deepFreeze({
  "schema": "metaclaw.simulation-engine-ids/1.0",
  "engines": [
    "hfss",
    "tmm",
    "witwin",
    "openems",
    "sionna",
    "llm_hfss",
    "hfss_simir",
    "comsol",
    "remcom_wireless_insite",
    "remcom_xfdtd",
    "nuhertz_filtersolutions",
    "harp_v1"
  ],
  "source": {
    "path": "python/simulation/engine_ids.yaml",
    "bytes": 226,
    "sha256": "e52c9aea26b33fae98caf79b42c8addfe39764c72ea3364ed3dc16f46a8ba13a"
  }
} as const);
export const RUNTIME_SKILL_SUMMARIES = deepFreeze([
  {
    "key": "automs",
    "engine": "hfss",
    "engines": null,
    "lifecycle": {
      "status": "placeholder",
      "maturity": null
    },
    "implemented": false,
    "ui_enabled": false,
    "execution_interface": null,
    "source": {
      "path": "python/simulation/skills/automs.yaml",
      "bytes": 1958,
      "sha256": "27776b6bf8910a22f227673043739fc4853a5c45a4962fd20e6885feafa68775"
    }
  },
  {
    "key": "automs_77ghz",
    "engine": "hfss",
    "engines": null,
    "lifecycle": {
      "status": "planned",
      "maturity": null
    },
    "implemented": false,
    "ui_enabled": false,
    "execution_interface": null,
    "source": {
      "path": "python/simulation/skills/automs_77ghz.yaml",
      "bytes": 2806,
      "sha256": "d5f5225f8985210716c32dbb948ea3f9c8c8fff51d113bf4b52bdca7c8cde3d4"
    }
  },
  {
    "key": "capacitive_touch_sensor",
    "engine": "llm_hfss",
    "engines": null,
    "lifecycle": {
      "status": "production",
      "maturity": null
    },
    "implemented": true,
    "ui_enabled": true,
    "execution_interface": null,
    "source": {
      "path": "python/simulation/skills/capacitive_touch_sensor.yaml",
      "bytes": 1592,
      "sha256": "22e84812770cd6425456516f929bcf55ba07fde6e5a647aecbba2e8f145376b3"
    }
  },
  {
    "key": "cgmm_60ghz",
    "engine": "hfss",
    "engines": null,
    "lifecycle": {
      "status": "planned",
      "maturity": null
    },
    "implemented": false,
    "ui_enabled": false,
    "execution_interface": null,
    "source": {
      "path": "python/simulation/skills/cgmm_60ghz.yaml",
      "bytes": 2950,
      "sha256": "3f820dfbeb54e6fbce5b9b0febfd3d3c122b9359b1e0fc1a6eeca448f6d1feb7"
    }
  },
  {
    "key": "comsol_canonical_farfield",
    "engine": "comsol",
    "engines": null,
    "lifecycle": {
      "status": null,
      "maturity": "canonical_ir_blocked"
    },
    "implemented": true,
    "ui_enabled": false,
    "execution_interface": "canonical_control_plane",
    "source": {
      "path": "python/simulation/skills/comsol_canonical_farfield.yaml",
      "bytes": 2144,
      "sha256": "392c09f486ceae49f47ef951749ac0929c0b0b2944784a465134f1e516ad9a35"
    }
  },
  {
    "key": "comsol_canonical_nearfield",
    "engine": "comsol",
    "engines": null,
    "lifecycle": {
      "status": null,
      "maturity": "production_preflight"
    },
    "implemented": true,
    "ui_enabled": false,
    "execution_interface": "canonical_control_plane",
    "source": {
      "path": "python/simulation/skills/comsol_canonical_nearfield.yaml",
      "bytes": 2188,
      "sha256": "50c699380ba1d4bb9d7e217d33ee7d00179834ebfe46996e2016e0303e42dbad"
    }
  },
  {
    "key": "comsol_farfield",
    "engine": "comsol",
    "engines": null,
    "lifecycle": {
      "status": "production_preflight",
      "maturity": "no_launch_preflight_contract"
    },
    "implemented": true,
    "ui_enabled": false,
    "execution_interface": null,
    "source": {
      "path": "python/simulation/skills/comsol_farfield.yaml",
      "bytes": 5653,
      "sha256": "5aeaf749133ba68c5b3b68b21095b5382b8f1daa396ef652938de290407fd4ef"
    }
  },
  {
    "key": "comsol_multiphysics",
    "engine": "comsol",
    "engines": null,
    "lifecycle": {
      "status": null,
      "maturity": "experimental"
    },
    "implemented": true,
    "ui_enabled": true,
    "execution_interface": null,
    "source": {
      "path": "python/simulation/skills/comsol_multiphysics.yaml",
      "bytes": 700,
      "sha256": "c3cab03d5d79a512ebcefddf908b05568d8d9b3ccfa815d10854286341fe1d4a"
    }
  },
  {
    "key": "comsol_nearfield",
    "engine": "comsol",
    "engines": null,
    "lifecycle": {
      "status": null,
      "maturity": "evidence_foundation"
    },
    "implemented": true,
    "ui_enabled": true,
    "execution_interface": null,
    "source": {
      "path": "python/simulation/skills/comsol_nearfield.yaml",
      "bytes": 4337,
      "sha256": "cf090f288eeccc89c69ef5a9cf66001b0c5f4098454c750af207aa7835a87682"
    }
  },
  {
    "key": "gpms_60ghz",
    "engine": "hfss",
    "engines": null,
    "lifecycle": {
      "status": "planned",
      "maturity": null
    },
    "implemented": false,
    "ui_enabled": false,
    "execution_interface": null,
    "source": {
      "path": "python/simulation/skills/gpms_60ghz.yaml",
      "bytes": 2664,
      "sha256": "6a95387a9730418c9ee9c5858d4611e191e65d93fd6e2da3b27d1441967e4e4e"
    }
  },
  {
    "key": "harp_passive",
    "engine": "harp_v1",
    "engines": null,
    "lifecycle": {
      "status": "experimental",
      "maturity": "native_evidence_only"
    },
    "implemented": true,
    "ui_enabled": false,
    "execution_interface": null,
    "source": {
      "path": "python/simulation/skills/harp_passive.yaml",
      "bytes": 932,
      "sha256": "0b0baa0509898bb16fe48bb45395792332557cfe1e6e1c0f4dbd33414a671d44"
    }
  },
  {
    "key": "hfss_canonical_farfield",
    "engine": "hfss",
    "engines": null,
    "lifecycle": {
      "status": null,
      "maturity": "production_preflight"
    },
    "implemented": true,
    "ui_enabled": false,
    "execution_interface": "canonical_control_plane",
    "source": {
      "path": "python/simulation/skills/hfss_canonical_farfield.yaml",
      "bytes": 1756,
      "sha256": "716d00d0baa642f85841bcd251cc61fbc3508919d9a402c22371ad8e1d8ec75f"
    }
  },
  {
    "key": "hfss_canonical_nearfield",
    "engine": "hfss",
    "engines": null,
    "lifecycle": {
      "status": null,
      "maturity": "production_preflight"
    },
    "implemented": true,
    "ui_enabled": false,
    "execution_interface": "canonical_control_plane",
    "source": {
      "path": "python/simulation/skills/hfss_canonical_nearfield.yaml",
      "bytes": 1834,
      "sha256": "8db920aa9ce3be19406cd5fa7834f822059bbb52ec5fd1ec54dd0453bd3996cd"
    }
  },
  {
    "key": "hfss_far_field_realized_gain",
    "engine": "hfss_simir",
    "engines": null,
    "lifecycle": {
      "status": "production",
      "maturity": "production"
    },
    "implemented": true,
    "ui_enabled": true,
    "execution_interface": null,
    "source": {
      "path": "python/simulation/skills/hfss_far_field_realized_gain.yaml",
      "bytes": 2882,
      "sha256": "2a33af2942f6062c18effff408a669a0ec06efef3311bab18fd59e86c3621e4d"
    }
  },
  {
    "key": "hfss_near_field_explicit_grid",
    "engine": "hfss_simir",
    "engines": null,
    "lifecycle": {
      "status": "production",
      "maturity": "production"
    },
    "implemented": true,
    "ui_enabled": true,
    "execution_interface": null,
    "source": {
      "path": "python/simulation/skills/hfss_near_field_explicit_grid.yaml",
      "bytes": 2403,
      "sha256": "82a8e718ff2d84623c6eba9d88626a593a18fb0f7ca64fbedab168f78b25cad0"
    }
  },
  {
    "key": "hfss_simir",
    "engine": "hfss_simir",
    "engines": null,
    "lifecycle": {
      "status": null,
      "maturity": "experimental"
    },
    "implemented": true,
    "ui_enabled": true,
    "execution_interface": null,
    "source": {
      "path": "python/simulation/skills/hfss_simir.yaml",
      "bytes": 919,
      "sha256": "efac3f9a98f4f8307fcb1b13ed72264795cb64f0b0c97e06da8739d373a979d0"
    }
  },
  {
    "key": "ibegtodiffract",
    "engine": "hfss",
    "engines": null,
    "lifecycle": {
      "status": "planned",
      "maturity": null
    },
    "implemented": false,
    "ui_enabled": false,
    "execution_interface": null,
    "source": {
      "path": "python/simulation/skills/ibegtodiffract.yaml",
      "bytes": 1693,
      "sha256": "6555fa903f9d39d268ed2dfcb3a8b929bc07702dda3a5d190b63b1803ca8cc82"
    }
  },
  {
    "key": "laia",
    "engine": "hfss",
    "engines": null,
    "lifecycle": {
      "status": "planned",
      "maturity": null
    },
    "implemented": false,
    "ui_enabled": false,
    "execution_interface": null,
    "source": {
      "path": "python/simulation/skills/laia.yaml",
      "bytes": 1677,
      "sha256": "109e30fd28b8f4b4b9675608c8d14ef42aba6d9b0cd26ac47dc2ddfe7a0a04f1"
    }
  },
  {
    "key": "lava",
    "engine": "hfss",
    "engines": null,
    "lifecycle": {
      "status": "planned",
      "maturity": null
    },
    "implemented": false,
    "ui_enabled": false,
    "execution_interface": null,
    "source": {
      "path": "python/simulation/skills/lava.yaml",
      "bytes": 1694,
      "sha256": "75006d6cd7b506f8bb759a8ad55d11dfb8de2eb523d8c93054bcadd9c3c7abcc"
    }
  },
  {
    "key": "llama",
    "engine": "hfss",
    "engines": null,
    "lifecycle": {
      "status": "planned",
      "maturity": null
    },
    "implemented": false,
    "ui_enabled": false,
    "execution_interface": null,
    "source": {
      "path": "python/simulation/skills/llama.yaml",
      "bytes": 1827,
      "sha256": "47aac95de466c63e345a12e6268514dfdd2ed83c676cd2fd4151249fb79dbd56"
    }
  },
  {
    "key": "metabioliq_60ghz",
    "engine": "tmm",
    "engines": null,
    "lifecycle": {
      "status": "production",
      "maturity": null
    },
    "implemented": true,
    "ui_enabled": true,
    "execution_interface": null,
    "source": {
      "path": "python/simulation/skills/metabioliq_60ghz.yaml",
      "bytes": 1040,
      "sha256": "fe665ea42759c043b56833b321408020a5ccb16b82bccb45fa06f7170ad461c7"
    }
  },
  {
    "key": "metagen_77ghz",
    "engine": "hfss",
    "engines": null,
    "lifecycle": {
      "status": "planned",
      "maturity": null
    },
    "implemented": false,
    "ui_enabled": false,
    "execution_interface": null,
    "source": {
      "path": "python/simulation/skills/metagen_77ghz.yaml",
      "bytes": 2790,
      "sha256": "a00187f709eb80b040841ce9756e5ddaf16092f0fae62cae3d5480574f78e35e"
    }
  },
  {
    "key": "metasight",
    "engine": "hfss",
    "engines": null,
    "lifecycle": {
      "status": "production",
      "maturity": null
    },
    "implemented": true,
    "ui_enabled": true,
    "execution_interface": null,
    "source": {
      "path": "python/simulation/skills/metasight.yaml",
      "bytes": 2408,
      "sha256": "3c22efa7d673980b3ce1d72128a580407c8674b2e553cc375291cd4288b12051"
    }
  },
  {
    "key": "millimirror",
    "engine": "hfss",
    "engines": [
      "hfss",
      "witwin"
    ],
    "lifecycle": {
      "status": "production",
      "maturity": null
    },
    "implemented": true,
    "ui_enabled": true,
    "execution_interface": null,
    "source": {
      "path": "python/simulation/skills/millimirror.yaml",
      "bytes": 3472,
      "sha256": "8e40eafa11e7efee28565fd32eb3ef0396a61cdaf89cfcb553eff840f833709d"
    }
  },
  {
    "key": "mmwall",
    "engine": "hfss",
    "engines": null,
    "lifecycle": {
      "status": "placeholder",
      "maturity": null
    },
    "implemented": false,
    "ui_enabled": false,
    "execution_interface": null,
    "source": {
      "path": "python/simulation/skills/mmwall.yaml",
      "bytes": 2248,
      "sha256": "613c9a25e99bc10526f610663941c217965bf5fa1cf6ea4a2c3af29bee96d90b"
    }
  },
  {
    "key": "nrsurface",
    "engine": "hfss",
    "engines": null,
    "lifecycle": {
      "status": "planned",
      "maturity": null
    },
    "implemented": false,
    "ui_enabled": false,
    "execution_interface": null,
    "source": {
      "path": "python/simulation/skills/nrsurface.yaml",
      "bytes": 1707,
      "sha256": "cd3721392eaa346b65357b55da9f21573e73957a67279c04ed9f40ac9a61bc54"
    }
  },
  {
    "key": "nuhertz_filtersolutions",
    "engine": "nuhertz_filtersolutions",
    "engines": null,
    "lifecycle": {
      "status": "planned",
      "maturity": "design_entry_only"
    },
    "implemented": false,
    "ui_enabled": false,
    "execution_interface": null,
    "source": {
      "path": "python/simulation/skills/nuhertz_filtersolutions.yaml",
      "bytes": 1733,
      "sha256": "2763966bd40f92146071ed501c34b343c2386325838eee653badc9d3cd41f404"
    }
  },
  {
    "key": "pmsat",
    "engine": "hfss",
    "engines": null,
    "lifecycle": {
      "status": "planned",
      "maturity": null
    },
    "implemented": false,
    "ui_enabled": false,
    "execution_interface": null,
    "source": {
      "path": "python/simulation/skills/pmsat.yaml",
      "bytes": 2141,
      "sha256": "d60b28922980292f51778be2081483425249eb35f4c684563e671329b29bb700"
    }
  },
  {
    "key": "polar_srr_flowform",
    "engine": "hfss",
    "engines": null,
    "lifecycle": {
      "status": "planned",
      "maturity": null
    },
    "implemented": false,
    "ui_enabled": false,
    "execution_interface": null,
    "source": {
      "path": "python/simulation/skills/polar_srr_flowform.yaml",
      "bytes": 6743,
      "sha256": "3a18db9f014db2ff505e002c72e0c91325ef570e94b7ac938f7707d7abbb6a91"
    }
  },
  {
    "key": "remcom_wireless_insite",
    "engine": "remcom_wireless_insite",
    "engines": null,
    "lifecycle": {
      "status": null,
      "maturity": "evidence_foundation"
    },
    "implemented": true,
    "ui_enabled": true,
    "execution_interface": null,
    "source": {
      "path": "python/simulation/skills/remcom_wireless_insite.yaml",
      "bytes": 972,
      "sha256": "7e1493fae869ab20dddf37c2bbc357882d7a981e133d0d9f54f9f14e91a76ac6"
    }
  },
  {
    "key": "remcom_xfdtd_canonical_farfield",
    "engine": "remcom_xfdtd",
    "engines": null,
    "lifecycle": {
      "status": null,
      "maturity": "production_preflight"
    },
    "implemented": true,
    "ui_enabled": false,
    "execution_interface": "canonical_control_plane",
    "source": {
      "path": "python/simulation/skills/remcom_xfdtd_canonical_farfield.yaml",
      "bytes": 2104,
      "sha256": "5f73c7b3df69cc865a396a12f208cdf484a09eb917759533c3399c3cedd1060a"
    }
  },
  {
    "key": "remcom_xfdtd_canonical_nearfield",
    "engine": "remcom_xfdtd",
    "engines": null,
    "lifecycle": {
      "status": null,
      "maturity": "production_preflight"
    },
    "implemented": true,
    "ui_enabled": false,
    "execution_interface": "canonical_control_plane",
    "source": {
      "path": "python/simulation/skills/remcom_xfdtd_canonical_nearfield.yaml",
      "bytes": 2112,
      "sha256": "0dc1791785985b3c6683819dfb846b79c4e481a2c38ba5e54b8cc96021869a0a"
    }
  },
  {
    "key": "remcom_xfdtd_farfield",
    "engine": "remcom_xfdtd",
    "engines": null,
    "lifecycle": {
      "status": "production_preflight",
      "maturity": "evidence_foundation"
    },
    "implemented": true,
    "ui_enabled": true,
    "execution_interface": null,
    "source": {
      "path": "python/simulation/skills/remcom_xfdtd_farfield.yaml",
      "bytes": 2490,
      "sha256": "4bfd73fe99cdb5083b2fc7f74621913d0bc61aab298ec42a3ae40b96c0ff6bf9"
    }
  },
  {
    "key": "remcom_xfdtd_nearfield",
    "engine": "remcom_xfdtd",
    "engines": null,
    "lifecycle": {
      "status": "production_preflight",
      "maturity": "evidence_foundation"
    },
    "implemented": true,
    "ui_enabled": true,
    "execution_interface": null,
    "source": {
      "path": "python/simulation/skills/remcom_xfdtd_nearfield.yaml",
      "bytes": 4132,
      "sha256": "8f8ee579d06e0d31f90e68db75ba72b1e4db09133b490b3a11a5a3e699de35f3"
    }
  },
  {
    "key": "rf_latching_retroreflector_button",
    "engine": "hfss",
    "engines": null,
    "lifecycle": {
      "status": "concept",
      "maturity": null
    },
    "implemented": false,
    "ui_enabled": false,
    "execution_interface": null,
    "source": {
      "path": "python/simulation/skills/rf_latching_retroreflector_button.yaml",
      "bytes": 4326,
      "sha256": "eebb03e62888cb8b0d28c6b05fcb363a0d1dac55ba30db447a4c88ae37f1b6bb"
    }
  },
  {
    "key": "rffocus",
    "engine": "hfss",
    "engines": null,
    "lifecycle": {
      "status": "planned",
      "maturity": null
    },
    "implemented": false,
    "ui_enabled": false,
    "execution_interface": null,
    "source": {
      "path": "python/simulation/skills/rffocus.yaml",
      "bytes": 1779,
      "sha256": "363dd8a7ea64f5f37076b093481c49a283752bf5d59cb1c267b8688f6ff9f0e6"
    }
  },
  {
    "key": "rflens",
    "engine": "hfss",
    "engines": null,
    "lifecycle": {
      "status": "placeholder",
      "maturity": null
    },
    "implemented": false,
    "ui_enabled": false,
    "execution_interface": null,
    "source": {
      "path": "python/simulation/skills/rflens.yaml",
      "bytes": 3015,
      "sha256": "3cfd520ff5a8f42c0e88973b433a99ab6d078a7f8d416bda6f3087b446831a83"
    }
  },
  {
    "key": "rflens_5ghz",
    "engine": "hfss",
    "engines": null,
    "lifecycle": {
      "status": "planned",
      "maturity": null
    },
    "implemented": false,
    "ui_enabled": false,
    "execution_interface": null,
    "source": {
      "path": "python/simulation/skills/rflens_5ghz.yaml",
      "bytes": 3182,
      "sha256": "a48e19aea677ad03e25abd0394e3aaa030b2de8a74a8ce0bd8f1fd3991ccd9f7"
    }
  },
  {
    "key": "rfmagus_28ghz",
    "engine": "hfss",
    "engines": null,
    "lifecycle": {
      "status": "planned",
      "maturity": null
    },
    "implemented": false,
    "ui_enabled": false,
    "execution_interface": null,
    "source": {
      "path": "python/simulation/skills/rfmagus_28ghz.yaml",
      "bytes": 2960,
      "sha256": "e2e8f6475a9ad84060c9dacdff44b4bef481e1d7bc9e8a46009a20289eb324b8"
    }
  },
  {
    "key": "scattermimo",
    "engine": "hfss",
    "engines": null,
    "lifecycle": {
      "status": "planned",
      "maturity": null
    },
    "implemented": false,
    "ui_enabled": false,
    "execution_interface": null,
    "source": {
      "path": "python/simulation/skills/scattermimo.yaml",
      "bytes": 1647,
      "sha256": "e11d9c8a131cb8bae4e1917610e5585b900d1c6bb6156ccde3f06316f3c24015"
    }
  },
  {
    "key": "scrolls",
    "engine": "hfss",
    "engines": null,
    "lifecycle": {
      "status": "planned",
      "maturity": null
    },
    "implemented": false,
    "ui_enabled": false,
    "execution_interface": null,
    "source": {
      "path": "python/simulation/skills/scrolls.yaml",
      "bytes": 1804,
      "sha256": "004b509fe3ed4c4e3480a67f65f51be1f7e4a36913f21d3028a94e7347f3223e"
    }
  }
] as const);

export type RuntimeSkillSummary = (typeof RUNTIME_SKILL_SUMMARIES)[number];
export type RuntimeSkillKey = RuntimeSkillSummary["key"];
export type RuntimeSkillEngine = (typeof RUNTIME_SKILL_ENGINE_CATALOG.engines)[number];
export type RuntimeSkillExecutionInterface = RuntimeSkillSummary["execution_interface"];

const RUNTIME_SKILL_KEY_SET: ReadonlySet<string> = new Set(
  RUNTIME_SKILL_SUMMARIES.map((profile) => profile.key),
);

export function isRuntimeSkillKey(value: string): value is RuntimeSkillKey {
  return RUNTIME_SKILL_KEY_SET.has(value);
}

export function findRuntimeSkillSummary(key: string): RuntimeSkillSummary | undefined {
  return RUNTIME_SKILL_SUMMARIES.find((profile) => profile.key === key);
}

export function getRuntimeSkillSummary<const Key extends RuntimeSkillKey>(
  key: Key,
): Extract<RuntimeSkillSummary, { readonly key: Key }> {
  return RUNTIME_SKILL_SUMMARIES.find(
    (profile): profile is Extract<RuntimeSkillSummary, { readonly key: Key }> =>
      profile.key === key,
  )!;
}

export function listRuntimeSkillSummariesByEngine(
  engine: RuntimeSkillEngine,
): readonly RuntimeSkillSummary[] {
  return Object.freeze(
    RUNTIME_SKILL_SUMMARIES.filter(
      (profile) =>
        profile.engine === engine ||
        (profile.engines as readonly RuntimeSkillEngine[] | null)?.includes(engine),
    ),
  );
}
