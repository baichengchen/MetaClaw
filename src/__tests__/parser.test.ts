import { describe, it, expect } from "vitest";
import {
  isDirectProviderChatInput,
  looksLikeExplicitMetaClawCommand,
  looksLikeMetaClawDomainRequest,
  parseMetaClawInput,
} from "../metaclaw/parser.js";

describe("parseMetaClawInput", () => {
  it("returns help for empty input", () => {
    expect(parseMetaClawInput("")).toEqual({ type: "help" });
    expect(parseMetaClawInput("   ")).toEqual({ type: "help" });
    expect(parseMetaClawInput("help")).toEqual({ type: "help" });
    expect(parseMetaClawInput("?")).toEqual({ type: "help" });
  });

  it("returns exit", () => {
    expect(parseMetaClawInput("exit")).toEqual({ type: "exit" });
    expect(parseMetaClawInput("quit")).toEqual({ type: "exit" });
    expect(parseMetaClawInput("bye")).toEqual({ type: "exit" });
  });

  it("returns status", () => {
    expect(parseMetaClawInput("status")).toEqual({ type: "status" });
    expect(parseMetaClawInput("state")).toEqual({ type: "status" });
  });

  it("returns list_skills", () => {
    expect(parseMetaClawInput("skills")).toEqual({ type: "list_skills" });
    expect(parseMetaClawInput("list skills")).toEqual({ type: "list_skills" });
    expect(parseMetaClawInput("list")).toEqual({ type: "list_skills" });
    expect(parseMetaClawInput("show skills")).toEqual({ type: "list_skills" });
  });

  it("returns learn_project", () => {
    expect(parseMetaClawInput("learn")).toEqual({ type: "learn_project" });
    expect(parseMetaClawInput("learn project")).toEqual({ type: "learn_project" });
    expect(parseMetaClawInput("refresh")).toEqual({ type: "learn_project" });
    expect(parseMetaClawInput("scan")).toEqual({ type: "learn_project" });
  });

  it("parses simulate with skill key", () => {
    expect(parseMetaClawInput("simulate millimirror")).toEqual({
      type: "simulate",
      skillKey: "millimirror",
      params: {},
    });
  });

  it("parses simulate with inline params", () => {
    expect(parseMetaClawInput("simulate millimirror frequency_ghz=77 cell_width=3.0")).toEqual({
      type: "simulate",
      skillKey: "millimirror",
      params: { frequency_ghz: "77", cell_width: "3" },
    });
  });

  it("parses simulate with trailing frequency phrase", () => {
    expect(parseMetaClawInput("simulate millimirror at 60 ghz")).toEqual({
      type: "simulate",
      skillKey: "millimirror",
      params: { frequency_ghz: "60" },
    });
  });

  it("parses fabricate with skill key", () => {
    expect(parseMetaClawInput("fabricate millimirror")).toEqual({
      type: "fabricate",
      skillKey: "millimirror",
      params: {},
    });
  });

  it("parses fabricate with params", () => {
    expect(parseMetaClawInput("fabricate rflens frequency_ghz=77")).toEqual({
      type: "fabricate",
      skillKey: "rflens",
      params: { frequency_ghz: "77" },
    });
  });

  it("parses paper reproduction commands", () => {
    expect(parseMetaClawInput("paper reproduce D:\\papers\\millimirror.txt")).toEqual({
      type: "paper_reproduce",
      paperPath: "D:\\papers\\millimirror.txt",
      runSimulation: false,
    });
    expect(
      parseMetaClawInput(
        "paper reproduce D:\\papers\\millimirror.txt run_simulation=true",
      ),
    ).toEqual({
      type: "paper_reproduce",
      paperPath: "D:\\papers\\millimirror.txt",
      runSimulation: true,
    });
  });

  it("parses paper reproduction paths with spaces", () => {
    expect(
      parseMetaClawInput(
        "paper reproduce D:\\My Papers\\millimirror notes.txt run_simulation=true",
      ),
    ).toEqual({
      type: "paper_reproduce",
      paperPath: "D:\\My Papers\\millimirror notes.txt",
      runSimulation: true,
    });
  });

  it("parses flask_start", () => {
    expect(parseMetaClawInput("start flask")).toEqual({ type: "flask_start" });
    expect(parseMetaClawInput("launch server")).toEqual({ type: "flask_start" });
    expect(parseMetaClawInput("start app")).toEqual({ type: "flask_start" });
  });

  it("parses direct HFSS control commands", () => {
    expect(parseMetaClawInput("start hfss")).toEqual({ type: "hfss_start" });
    expect(parseMetaClawInput("close hfss")).toEqual({ type: "hfss_close" });
    expect(parseMetaClawInput("run simulation")).toEqual({ type: "hfss_run_simulation" });
    expect(parseMetaClawInput("generate reports")).toEqual({ type: "hfss_generate_reports" });
  });

  it("parses model commands with inline params", () => {
    expect(
      parseMetaClawInput('model millimirror frequency_ghz=77 substrate_material="Rogers RT/duroid 5880 (tm)"'),
    ).toEqual({
      type: "hfss_model",
      skillKey: "millimirror",
      params: {
        frequency_ghz: "77",
        substrate_material: 'Rogers RT/duroid 5880 (tm)',
      },
    });
  });

  it("parses flask_stop", () => {
    expect(parseMetaClawInput("stop flask")).toEqual({ type: "flask_stop" });
    expect(parseMetaClawInput("kill server")).toEqual({ type: "flask_stop" });
  });

  it("parses set_provider", () => {
    expect(parseMetaClawInput("provider claude")).toEqual({
      type: "set_provider",
      provider: "claude",
    });
    expect(parseMetaClawInput("provider openai")).toEqual({
      type: "set_provider",
      provider: "openai",
    });
    expect(parseMetaClawInput("provider none")).toEqual({
      type: "set_provider",
      provider: "none",
    });
    expect(parseMetaClawInput("provider ollama")).toEqual({
      type: "set_provider",
      provider: "ollama",
    });
    expect(parseMetaClawInput("provider groq")).toEqual({
      type: "set_provider",
      provider: "groq",
    });
    expect(parseMetaClawInput("provider deepseek")).toEqual({
      type: "set_provider",
      provider: "deepseek",
    });
    expect(parseMetaClawInput("provider gemini")).toEqual({
      type: "set_provider",
      provider: "gemini",
    });
    expect(parseMetaClawInput("provider mistral")).toEqual({
      type: "set_provider",
      provider: "mistral",
    });
    expect(parseMetaClawInput("provider bedrock")).toEqual({
      type: "set_provider",
      provider: "bedrock",
    });
    expect(parseMetaClawInput("provider local_hf")).toEqual({
      type: "set_provider",
      provider: "local_hf",
    });
  });

  it("parses ask_provider", () => {
    const r = parseMetaClawInput("ask what is a metasurface?");
    expect(r.type).toBe("ask_provider");
    if (r.type === "ask_provider") {
      expect(r.prompt).toBe("what is a metasurface?");
    }
  });

  it("routes electromechanical CadQuery/HFSS generation requests", () => {
    const input = "generate a retro-reflective button body with RF traces for HFSS";
    expect(parseMetaClawInput(input)).toEqual({
      type: "multiphysics_generate",
      description: input,
    });
  });

  it("routes the latching retro-reflector prompt to multiphysics generation", () => {
    const input = "give me a retro reflector at 60 ghz that acts as a latching switch";
    expect(parseMetaClawInput(input)).toEqual({
      type: "multiphysics_generate",
      description: input,
    });
    expect(looksLikeExplicitMetaClawCommand(input)).toBe(true);
  });

  it("recognizes casual chat so the engine can bypass simulation planning", () => {
    expect(isDirectProviderChatInput("hi")).toBe(true);
    expect(isDirectProviderChatInput("hello")).toBe(true);
    expect(isDirectProviderChatInput("what can you do?")).toBe(true);
    expect(isDirectProviderChatInput("tell me about metasurfaces")).toBe(true);
    expect(isDirectProviderChatInput("can you simulate millimirror?")).toBe(false);
  });

  it("keeps actionable natural language requests available for AI command routing", () => {
    const r = parseMetaClawInput("can you simulate millimirror?");
    expect(r.type).toBe("unknown");
    if (r.type === "unknown") {
      expect(r.input).toBe("can you simulate millimirror?");
    }
  });

  it("returns unknown for unrecognized input", () => {
    const r = parseMetaClawInput("blurble florp zoom");
    expect(r.type).toBe("unknown");
    if (r.type === "unknown") {
      expect(r.input).toBe("blurble florp zoom");
    }
  });

  it("normalizes extra whitespace", () => {
    expect(parseMetaClawInput("  simulate   millimirror  ")).toEqual({
      type: "simulate",
      skillKey: "millimirror",
      params: {},
    });
  });

  it("resolves skills by label alias when a catalog is provided", () => {
    expect(
      parseMetaClawInput("simulate metabioliq 60 ghz", {
        skills: [
          {
            key: "metabioliq_60ghz",
            label: "MetaBioliQ 60 GHz",
            engine: "tmm",
            defaults: {},
          },
        ],
      }),
    ).toEqual({
      type: "simulate",
      skillKey: "metabioliq_60ghz",
      params: { frequency_ghz: "60" },
    });
  });

  it("only treats a bare token as a simulation skill when it exists in the catalog", () => {
    expect(
      parseMetaClawInput("millimirror", {
        skills: [
          {
            key: "millimirror",
            label: "MilliMirror",
            engine: "hfss",
            defaults: {},
          },
        ],
      }),
    ).toEqual({
      type: "simulate",
      skillKey: "millimirror",
      params: {},
    });

    const r = parseMetaClawInput("blurble", {
      skills: [
        {
          key: "millimirror",
          label: "MilliMirror",
          engine: "hfss",
          defaults: {},
        },
      ],
    });
    expect(r.type).toBe("unknown");
    if (r.type === "unknown") {
      expect(r.input).toBe("blurble");
    }
  });

  it("routes natural-language simulation requests for known skills without needing the LLM", () => {
    expect(
      parseMetaClawInput("i want to simulate the millimirror model", {
        skills: [
          {
            key: "millimirror",
            label: "MilliMirror",
            engine: "hfss",
            defaults: {},
          },
          {
            key: "metasight",
            label: "MetaSight",
            engine: "hfss",
            defaults: {},
          },
        ],
      }),
    ).toEqual({
      type: "simulate",
      skillKey: "millimirror",
      params: {},
    });
  });

  it("routes natural-language model loading requests for known skills", () => {
    expect(
      parseMetaClawInput("please load the metasight geometry", {
        skills: [
          {
            key: "metasight",
            label: "MetaSight",
            engine: "hfss",
            defaults: {},
          },
        ],
      }),
    ).toEqual({
      type: "hfss_model",
      skillKey: "metasight",
      params: {},
    });
  });

  it("extracts plain-English parameter changes into model actions", () => {
    expect(
      parseMetaClawInput("change the metasight substrate thickness to 1.2 mm", {
        skills: [
          {
            key: "metasight",
            label: "MetaSight",
            engine: "hfss",
            defaults: {},
          },
        ],
      }),
    ).toEqual({
      type: "hfss_model",
      skillKey: "metasight",
      params: {
        substrate_thickness: "1.2",
      },
    });
  });

  it("treats parameter updates plus run requests as full simulations", () => {
    expect(
      parseMetaClawInput("set millimirror frequency to 77 ghz and run simulation", {
        skills: [
          {
            key: "millimirror",
            label: "MilliMirror",
            engine: "hfss",
            defaults: {},
          },
        ],
      }),
    ).toEqual({
      type: "simulate",
      skillKey: "millimirror",
      params: {
        frequency_ghz: "77",
      },
    });
  });

  it("converts natural-language MHz and micrometre values to canonical GHz and mm", () => {
    const context = {
      skills: [{ key: "millimirror", label: "MilliMirror", engine: "hfss" as const, defaults: {} }],
    };
    expect(
      parseMetaClawInput(
        "simulate millimirror with frequency of 5800 MHz and metal thickness of 35 µm",
        context,
      ),
    ).toEqual({
      type: "simulate",
      skillKey: "millimirror",
      params: { frequency_ghz: "5.8", metal_thickness: "0.035" },
    });
  });

  it("rejects ambiguous unitless dimensional language before provider routing", () => {
    const action = parseMetaClawInput("change the metasight substrate thickness to 1.2", {
      skills: [{ key: "metasight", label: "MetaSight", engine: "hfss", defaults: {} }],
    });
    expect(action.type).toBe("invalid_request");
    if (action.type === "invalid_request") expect(action.errors.join(" ")).toMatch(/explicit length unit/);
  });

  it("does not reinterpret cell height as substrate thickness", () => {
    expect(
      parseMetaClawInput("simulate millimirror with cell height of 2.5 mm", {
        skills: [{ key: "millimirror", label: "MilliMirror", engine: "hfss", defaults: {} }],
      }),
    ).toEqual({
      type: "simulate",
      skillKey: "millimirror",
      params: { cell_height: "2.5" },
    });
  });

  it("preserves explicit E/H near-field output semantics and rejects bare near-field", () => {
    const context = {
      skills: [
        {
          key: "remcom_xfdtd_nearfield",
          label: "Remcom XFdtd near field",
          engine: "remcom_xfdtd" as const,
          defaults: {},
          observable_contract: {
            domain: "near_field",
            requested_quantities: ["electric_field", "magnetic_field"],
          },
        },
      ],
    };
    expect(
      parseMetaClawInput(
        "simulate remcom_xfdtd_nearfield and export electric near-field and magnetic near-field",
        context,
      ),
    ).toEqual({
      type: "simulate",
      skillKey: "remcom_xfdtd_nearfield",
      params: {},
      requestedOutputs: ["near_field_e", "near_field_h"],
    });
    expect(
      parseMetaClawInput("simulate remcom_xfdtd_nearfield and export near field", context).type,
    ).toBe("invalid_request");
  });

  it("rejects a valid output enum when the selected skill does not declare it", () => {
    const action = parseMetaClawInput("simulate millimirror and export far field", {
      skills: [{ key: "millimirror", label: "MilliMirror", engine: "hfss", defaults: {} }],
    });
    expect(action.type).toBe("invalid_request");
    if (action.type === "invalid_request") expect(action.errors.join(" ")).toMatch(/matching reviewed profile/);
  });

  it("rejects unsupported engine enums instead of silently ignoring them", () => {
    const action = parseMetaClawInput("simulate millimirror using cst", {
      skills: [{ key: "millimirror", label: "MilliMirror", engine: "hfss", defaults: {} }],
    });
    expect(action.type).toBe("invalid_request");
  });

  it("keeps explanatory HFSS questions on the chat path", () => {
    expect(looksLikeMetaClawDomainRequest("what does HFSS mean?")).toBe(false);
    expect(isDirectProviderChatInput("what does HFSS mean?")).toBe(true);
  });

  it("distinguishes strict commands from free-form routed requests", () => {
    expect(looksLikeExplicitMetaClawCommand("simulate millimirror")).toBe(true);
    expect(looksLikeExplicitMetaClawCommand("simulate millimirror frequency_ghz=120")).toBe(true);
    expect(looksLikeExplicitMetaClawCommand("simulate millimirror at 120 ghz")).toBe(false);
    expect(looksLikeExplicitMetaClawCommand("hi")).toBe(false);
  });
});
