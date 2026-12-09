import {
  findProviderInText,
  type MetaClawProvider,
} from "./provider-config.js";
import type { MetaClawSkillDef } from "./skill-loader.js";
import {
  normalizeSimulationParam,
  normalizeSimulationParams,
  type RequestedSimulationOutput,
  type SimulationRequestIssue,
} from "./simulation-request-schema.js";

export type { MetaClawProvider } from "./provider-config.js";

export type MetaClawAction =
  | { type: "help" }
  | { type: "status" }
  | { type: "exit" }
  | { type: "list_skills" }
  | { type: "paper_reproduce"; paperPath: string; runSimulation: boolean }
  | { type: "simulate"; skillKey: string; params: Record<string, string>; requestedOutputs?: RequestedSimulationOutput[] }
  | { type: "fabricate"; skillKey: string; params: Record<string, string>; requestedOutputs?: RequestedSimulationOutput[] }
  | { type: "hfss_start" }
  | { type: "hfss_close" }
  | { type: "hfss_model"; skillKey: string; params: Record<string, string>; requestedOutputs?: RequestedSimulationOutput[] }
  | { type: "hfss_run_simulation" }
  | { type: "hfss_generate_reports" }
  | { type: "multiphysics_generate"; description: string; llmResponse?: string }
  | { type: "set_provider"; provider: MetaClawProvider }
  | { type: "ask_provider"; prompt: string }
  | { type: "flask_start" }
  | { type: "flask_stop" }
  | { type: "learn_project" }
  | { type: "add_skill"; name: string; commandTemplate: string }
  | { type: "remove_skill"; name: string }
  | { type: "run_skill"; name: string; instruction: string }
  | { type: "invalid_request"; input: string; errors: string[] }
  | { type: "pause" }
  | { type: "resume_engine" }
  | { type: "agents" }
  | { type: "design"; spec: string }
  | { type: "unknown"; input: string };

export type IntentInterpreterContext = {
  skills?: MetaClawSkillDef[];
};

const DIRECT_CHAT_PATTERNS = [
  /^(hi|hello|hey|hi there|hello there|hey there|yo|good morning|good afternoon|good evening)[!.?]*$/i,
  /^(thanks|thank you|thx)[!.?]*$/i,
  /^(how are you|who are you|what can you do)[?.!]*$/i,
  /^(tell me|explain|describe)\b/i,
  /^(who|what|when|where|why|how)\b.*\?$/i,
  /^(can|could|would|should|do|does|did|is|are)\b.*\?$/i,
  /^(help me understand|i need help understanding)\b/i,
] as const;

const ACTION_REQUEST_PATTERNS = [
  /^(please\s+)?(simulate|fabricate|model|run|start|stop|close|generate|design|learn|list|create|build|make|give)\b/i,
  /^(can|could|would|will)\s+you\s+(simulate|fabricate|model|run|start|stop|close|generate|design|learn|list|create|build|make|give)\b/i,
  /^(help me\s+)?(simulate|fabricate|model|run|start|stop|close|generate|design|learn|list|create|build|make|give)\b/i,
] as const;

const REQUEST_FRAME_PATTERNS = [
  /\b(i want to|i need to|i would like to|i'd like to|let'?s|please|give me|make me|build me|create me)\b/i,
  /\b(can|could|would|will)\s+you\b/i,
] as const;

const DOMAIN_KEYWORD_PATTERNS = [
  /\b(simulate|simulation|model|geometry|parameter|parameters|report|reports|hfss|fabricate|fabrication|solve)\b/i,
  /\b(cadquery|cad|step|stl|electromechanical|multi[-\s]?physics|mechanism|switch|latch(?:ing)?|retro[-\s]?reflect(?:or|ive)|rf\s*trace|physical\s+shape)\b/i,
  /\b\d+(?:\.\d+)?\s*(?:ghz|mhz)\b/i,
  /\b(change|set|update|modify|adjust|tune|load|run|start|launch|close|stop|shutdown|kill|generate|export)\b/i,
] as const;

const DIRECT_COMMAND_PATTERNS = [
  /^(help|\?|status|state|skills|list skills|list|show skills|learn|learn project|scan|refresh|pause|resume|resume_engine|unpause|agents|agent status|agent statuses)$/i,
  /^(exit|quit|bye)$/i,
  /^design\s+\S/i,
  /^paper\s+reproduce\s+\S/i,
  /^reproduce\s+paper\s+\S/i,
  /^(simulate|fabricate|model)\s+\S+(?:\s+[a-z0-9_]+=(?:"[^"]*"|'[^']*'|\S+))*$/i,
  /^skill\s+add\s+\S/i,
  /^skill\s+remove\s+\S/i,
  /^run\s+skill\s+\S/i,
  /^(provider|use provider|use)\s+\S/i,
  /^ask\s+\S/i,
  /^(generate|create|build|design|make|model|simulate|give(?:\s+me)?)\s+.*\b(cadquery|cad|step|stl|electromechanical|multi[-\s]?physics|mechanism|switch|latch(?:ing)?|rf\s*trace|retro[-\s]?reflect(?:or|ive)|button)\b/i,
  /^(start|launch)\s+(hfss|flask|server|app)$/i,
  /^(stop|kill|shutdown)\s+(hfss|flask|server|app)$/i,
  /^close\s+hfss$/i,
  /^(run simulation|run solve|solve)$/i,
  /^(generate reports|generate report|reports)$/i,
] as const;

type NaturalLanguageParamSpec = {
  key: string;
  kind: "number" | "text";
  aliases: string[];
};

const NATURAL_LANGUAGE_PARAM_SPECS: NaturalLanguageParamSpec[] = [
  { key: "cell_width", kind: "number", aliases: ["cell width", "width"] },
  { key: "cell_height", kind: "number", aliases: ["cell height", "height"] },
  {
    key: "substrate_er",
    kind: "number",
    aliases: ["substrate er", "er", "permittivity", "dielectric constant", "epsilon r"],
  },
  {
    key: "substrate_thickness",
    kind: "number",
    aliases: ["substrate thickness", "dielectric thickness", "cuboid thickness"],
  },
  {
    key: "metal_thickness",
    kind: "number",
    aliases: ["metal thickness", "metallization thickness", "metallisation thickness"],
  },
  { key: "pitch", kind: "number", aliases: ["array pitch", "cell pitch", "pitch"] },
  {
    key: "frequency_ghz",
    kind: "number",
    aliases: ["center frequency", "centre frequency", "operating frequency", "frequency", "freq"],
  },
  {
    key: "sweep_start_ghz",
    kind: "number",
    aliases: ["sweep start", "start frequency", "minimum frequency"],
  },
  {
    key: "sweep_stop_ghz",
    kind: "number",
    aliases: ["sweep stop", "stop frequency", "maximum frequency"],
  },
  { key: "sweep_points", kind: "number", aliases: ["sweep points", "frequency points"] },
  { key: "nx", kind: "number", aliases: ["array columns", "columns", "nx"] },
  { key: "ny", kind: "number", aliases: ["array rows", "rows", "ny"] },
  { key: "mesh_density", kind: "text", aliases: ["mesh density", "mesh quality"] },
  {
    key: "absorbing_boundary",
    kind: "text",
    aliases: ["absorbing boundary", "absorbing boundaries"],
  },
  { key: "shape", kind: "text", aliases: ["unit cell shape", "cell shape", "shape"] },
  {
    key: "substrate_material",
    kind: "text",
    aliases: ["substrate material", "dielectric material"],
  },
  { key: "metal_material", kind: "text", aliases: ["metal material", "metal"] },
] as const;

function normalizeInput(input: string): string {
  return input.trim().replace(/\s+/g, " ");
}

function tokenize(input: string): Set<string> {
  return new Set(input.toLowerCase().match(/[a-z0-9_-]+/g) ?? []);
}

function parseProviderFromText(input: string): MetaClawProvider | null {
  return findProviderInText(input.toLowerCase());
}

function normalizeSkillAlias(raw: string): string {
  return raw.trim().toLowerCase().replace(/[\s-]+/g, "");
}

function normalizeComparableText(raw: string): string {
  return raw.trim().toLowerCase().replace(/[^a-z0-9]+/g, "");
}

function escapeRegex(raw: string): string {
  return raw.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function findMatchingSkill(raw: string, context?: IntentInterpreterContext): MetaClawSkillDef | null {
  const requested = raw.trim().toLowerCase();
  if (!requested || !context?.skills?.length) {
    return null;
  }

  const exact = context.skills.find((skill) => skill.key.toLowerCase() === requested);
  if (exact) {
    return exact;
  }

  const alias = normalizeSkillAlias(raw);
  return (
    context.skills.find(
      (skill) =>
        normalizeSkillAlias(skill.key) === alias ||
        normalizeSkillAlias(skill.label) === alias ||
        normalizeSkillAlias(skill.key).includes(alias) ||
        normalizeSkillAlias(skill.label).includes(alias),
    ) ?? null
  );
}

function buildSkillAliases(skill: MetaClawSkillDef): string[] {
  return [
    skill.key,
    skill.label,
    skill.key.replace(/_/g, " "),
    skill.label.replace(/[_-]+/g, " "),
  ].filter(Boolean);
}

function findSkillMentionInText(
  input: string,
  context?: IntentInterpreterContext,
): MetaClawSkillDef | null {
  if (!context?.skills?.length) {
    return null;
  }

  const normalizedInput = normalizeComparableText(input);
  if (!normalizedInput) {
    return null;
  }

  let best:
    | {
        skill: MetaClawSkillDef;
        aliasLength: number;
        index: number;
      }
    | null = null;

  for (const skill of context.skills) {
    for (const alias of buildSkillAliases(skill)) {
      const normalizedAlias = normalizeComparableText(alias);
      if (!normalizedAlias || normalizedAlias.length < 4) {
        continue;
      }
      const index = normalizedInput.indexOf(normalizedAlias);
      if (index < 0) {
        continue;
      }
      if (
        !best ||
        normalizedAlias.length > best.aliasLength ||
        (normalizedAlias.length === best.aliasLength && index < best.index)
      ) {
        best = {
          skill,
          aliasLength: normalizedAlias.length,
          index,
        };
      }
    }
  }

  return best?.skill ?? null;
}

function isLikelyExplanatoryQuestion(input: string): boolean {
  const normalized = normalizeInput(input);
  if (!normalized) return false;
  if (ACTION_REQUEST_PATTERNS.some((pattern) => pattern.test(normalized))) {
    return false;
  }
  if (REQUEST_FRAME_PATTERNS.some((pattern) => pattern.test(normalized))) {
    return false;
  }
  return (
    /^(who|what|when|where|why|how|which)\b/i.test(normalized) ||
    /^(tell me|explain|describe)\b/i.test(normalized) ||
    /[?]$/.test(normalized)
  );
}

export function looksLikeMetaClawDomainRequest(rawInput: string): boolean {
  const input = normalizeInput(rawInput);
  if (!input) return false;
  if (!DOMAIN_KEYWORD_PATTERNS.some((pattern) => pattern.test(input))) {
    return false;
  }
  if (ACTION_REQUEST_PATTERNS.some((pattern) => pattern.test(input))) {
    return true;
  }
  if (REQUEST_FRAME_PATTERNS.some((pattern) => pattern.test(input))) {
    return true;
  }
  return !isLikelyExplanatoryQuestion(input);
}

function cleanupCapturedValue(rawValue: string): string {
  return rawValue
    .trim()
    .replace(/^["']|["']$/g, "")
    .replace(/\s+/g, " ");
}

function normalizeNaturalLanguageParamValue(
  rawValue: string,
  spec: NaturalLanguageParamSpec,
): ReturnType<typeof normalizeSimulationParam> {
  const cleaned = cleanupCapturedValue(rawValue);
  if (!cleaned) {
    return {
      ok: false,
      issue: { key: spec.key, code: "invalid_value", message: `${spec.key} has no value.` },
    };
  }

  let value = cleaned;
  if (spec.key === "substrate_material") {
    value = value.replace(/\bsubstrate\b/gi, "").trim();
  }
  if (spec.key === "metal_material") {
    value = value.replace(/\bmetal\b/gi, "").trim();
  }
  return normalizeSimulationParam(spec.key, value, {
    // Natural-language dimensional values must state their units.  Explicit
    // canonical key=value syntax remains unit-optional because the key itself
    // fixes the canonical unit.
    requireExplicitUnit: spec.kind === "number",
  });
}

function extractParamValueFromText(
  input: string,
  spec: NaturalLanguageParamSpec,
  issues: SimulationRequestIssue[],
): string | null {
  for (const alias of spec.aliases) {
    if (
      spec.key === "frequency_ghz" &&
      (alias === "frequency" || alias === "freq") &&
      new RegExp(String.raw`\b(?:start|stop|minimum|maximum|sweep)\s+${alias}\b`, "i").test(input)
    ) {
      continue;
    }
    const aliasPattern = alias
      .trim()
      .split(/\s+/)
      .map(escapeRegex)
      .join("\\s+");
    const stopPattern = String.raw`(?=\s+(?:and|then|but|on|for|in)\b|[,;!?]|$)`;
    const patterns = [
      new RegExp(
        String.raw`(?:set|change|update|modify|adjust|tune)\s+(?:the\s+)?${aliasPattern}\s+(?:to|=|as)\s+([^,;!?]+?)${stopPattern}`,
        "i",
      ),
      new RegExp(
        String.raw`(?:with|using|use)\s+(?:a\s+)?${aliasPattern}\s+(?:of\s+|=|to\s+)?([^,;!?]+?)${stopPattern}`,
        "i",
      ),
      new RegExp(
        String.raw`\b${aliasPattern}\b\s*(?:=|to|of|at|in)\s*([^,;!?]+?)${stopPattern}`,
        "i",
      ),
    ];

    for (const pattern of patterns) {
      const match = input.match(pattern);
      const value = match?.[1];
      if (!value) {
        continue;
      }
      const normalized = normalizeNaturalLanguageParamValue(value, spec);
      if (normalized.ok) {
        return normalized.value;
      }
      issues.push(normalized.issue);
      return null;
    }
  }

  return null;
}

function extractNaturalLanguageOutputs(input: string): string | null {
  if (!/\b(output|outputs|export|save|return|report)\b/i.test(input)) return null;

  const outputs: string[] = [];
  if (/\bs[-\s]?(?:parameters?|params?)\b/i.test(input)) outputs.push("s_parameters");
  if (/\b(?:electric\s+near[-\s]?field|near[-\s]?field\s+e|e[-\s]?field)\b/i.test(input)) {
    outputs.push("near_field_e");
  }
  if (/\b(?:magnetic\s+near[-\s]?field|near[-\s]?field\s+h|h[-\s]?field)\b/i.test(input)) {
    outputs.push("near_field_h");
  }
  if (/\bfar[-\s]?field\b/i.test(input)) outputs.push("far_field");
  if (/\bsurface\s+currents?\b/i.test(input)) outputs.push("surface_current");
  if (/\bfield\s+profile\b/i.test(input)) outputs.push("field_profile");

  if (outputs.length > 0) return [...new Set(outputs)].join(",");
  if (/\bnear[-\s]?field\b/i.test(input)) return "near_field";
  return null;
}

function extractNaturalLanguageParams(
  input: string,
): { params: Record<string, string>; issues: SimulationRequestIssue[] } {
  const params: Record<string, string> = {};
  const issues: SimulationRequestIssue[] = [];

  for (const spec of NATURAL_LANGUAGE_PARAM_SPECS) {
    const value = extractParamValueFromText(input, spec, issues);
    if (value) {
      params[spec.key] = value;
    }
  }

  const outputRequest = extractNaturalLanguageOutputs(input);
  if (outputRequest) {
    const normalized = normalizeSimulationParam("requested_outputs", outputRequest);
    if (normalized.ok) params.requested_outputs = normalized.value;
    else issues.push(normalized.issue);
  }

  const engineMatch = input.match(
    /\b(?:with|in|using|on)\s+(ansys\s+hfss|hfss|witwin|openems|sionna(?:\s+rt)?|tmm|comsol|xfdtd|remcom\s+xfdtd|wireless\s+insite|cst)\b/i,
  );
  if (engineMatch?.[1]) {
    const normalized = normalizeSimulationParam("engine", engineMatch[1]);
    if (normalized.ok) params.engine = normalized.value;
    else issues.push(normalized.issue);
  }

  const inline = normalizeSimulationParams(parseInlineParamsFromText(input));
  return {
    params: {
      ...params,
      ...inline.params,
    },
    issues: [...issues, ...inline.issues],
  };
}

function invalidRequest(input: string, issues: SimulationRequestIssue[]): MetaClawAction {
  return {
    type: "invalid_request",
    input,
    errors: [...new Set(issues.map((item) => item.message))],
  };
}

function declaredSkillOutputs(skill: MetaClawSkillDef): Set<RequestedSimulationOutput> {
  const outputs = new Set<RequestedSimulationOutput>();
  const outputContract = skill.output_contract;
  const observable = skill.observable_contract;
  const outputKind = String(outputContract?.kind ?? observable?.domain ?? "").toLowerCase();
  const quantities: string[] = [];
  if (typeof outputContract?.quantity === "string") quantities.push(outputContract.quantity);
  if (Array.isArray(observable?.requested_quantities)) {
    quantities.push(
      ...observable.requested_quantities.filter(
        (value): value is string => typeof value === "string",
      ),
    );
  }
  const problem =
    skill.defaults.multiphysics_problem &&
    typeof skill.defaults.multiphysics_problem === "object" &&
    !Array.isArray(skill.defaults.multiphysics_problem)
      ? (skill.defaults.multiphysics_problem as Record<string, unknown>)
      : undefined;
  if (Array.isArray(problem?.requested_fields)) {
    for (const field of problem.requested_fields) {
      if (field && typeof field === "object" && !Array.isArray(field)) {
        const name = (field as Record<string, unknown>).name;
        if (typeof name === "string") quantities.push(name);
      }
    }
  }

  if (/far.?field/.test(outputKind)) outputs.add("far_field");
  if (/s.?parameters?/.test(outputKind)) outputs.add("s_parameters");
  if (/field.?profile/.test(outputKind)) outputs.add("field_profile");
  for (const quantity of quantities.map((value) => value.toLowerCase())) {
    if (/electric|mag[_-]?e|complexmag[_-]?e|\be.?field\b/.test(quantity)) {
      outputs.add("near_field_e");
    }
    if (/magnetic|mag[_-]?h|complexmag[_-]?h|\bh.?field\b/.test(quantity)) {
      outputs.add("near_field_h");
    }
    if (/surface.?current/.test(quantity)) outputs.add("surface_current");
  }
  if (outputs.size === 0 && ["hfss", "tmm", "witwin"].includes(skill.engine)) {
    outputs.add("s_parameters");
  }
  return outputs;
}

function reconcileRequestedOutputs(
  input: string,
  skill: MetaClawSkillDef,
  params: Record<string, string>,
): { requestedOutputs?: RequestedSimulationOutput[]; error?: MetaClawAction } {
  const raw = params.requested_outputs;
  if (!raw) return {};
  delete params.requested_outputs;
  const requestedOutputs = raw.split(",") as RequestedSimulationOutput[];
  const declared = declaredSkillOutputs(skill);
  const unsupported = requestedOutputs.filter((output) => !declared.has(output));
  if (unsupported.length > 0) {
    return {
      error: invalidRequest(input, [
        {
          key: "requested_outputs",
          code: "invalid_value",
          message:
            `Skill "${skill.key}" does not declare output(s) ${unsupported.join(", ")}; ` +
            `declared outputs: ${[...declared].join(", ") || "none"}. Select a matching reviewed profile.`,
        },
      ]),
    };
  }
  return { requestedOutputs };
}

function parseNaturalLanguageDomainAction(
  input: string,
  context?: IntentInterpreterContext,
): MetaClawAction | null {
  if (!looksLikeMetaClawDomainRequest(input)) {
    return null;
  }
  if (isLikelyExplanatoryQuestion(input)) {
    return null;
  }

  const lower = input.toLowerCase();
  const tokens = tokenize(input);
  const extracted = extractNaturalLanguageParams(input);
  const params = extracted.params;
  const hasParamMutation = Object.keys(params).length > 0;
  const skill = findSkillMentionInText(input, context);

  if (extracted.issues.length > 0) {
    return invalidRequest(input, extracted.issues);
  }

  const wantsFabricate = /\b(fabricate|fabrication|export)\b/i.test(lower);
  const wantsSimulate =
    /\b(simulate|simulation|solve|analyze)\b/i.test(lower) ||
    (tokens.has("run") && (tokens.has("simulation") || tokens.has("solve")));
  const wantsModelOnly =
    /\b(model|load|open|show|build|prepare)\b/i.test(lower) &&
    /\b(geometry|model|design|pattern|structure|unit\s*cell|unitcell)\b/i.test(lower);

  if ((tokens.has("start") || tokens.has("launch") || tokens.has("open")) && tokens.has("hfss")) {
    return { type: "hfss_start" };
  }

  if (
    (tokens.has("close") || tokens.has("stop") || tokens.has("shutdown") || tokens.has("kill")) &&
    tokens.has("hfss")
  ) {
    return { type: "hfss_close" };
  }

  if (
    (tokens.has("run") && tokens.has("simulation")) ||
    lower === "solve" ||
    lower === "run solve"
  ) {
    if (!skill || !hasParamMutation) {
      return { type: "hfss_run_simulation" };
    }
  }

  if (
    (tokens.has("generate") && tokens.has("reports")) ||
    lower === "reports" ||
    lower === "generate report"
  ) {
    return { type: "hfss_generate_reports" };
  }

  if (
    (tokens.has("start") || tokens.has("launch")) &&
    (tokens.has("flask") || tokens.has("server") || tokens.has("app"))
  ) {
    return { type: "flask_start" };
  }

  if (
    (tokens.has("stop") || tokens.has("kill") || tokens.has("shutdown")) &&
    (tokens.has("flask") || tokens.has("server") || tokens.has("app"))
  ) {
    return { type: "flask_stop" };
  }

  if (!skill) {
    return null;
  }

  const outputRequest = reconcileRequestedOutputs(input, skill, params);
  if (outputRequest.error) return outputRequest.error;

  if (wantsFabricate) {
    return { type: "fabricate", skillKey: skill.key, params, ...outputRequest };
  }

  if (wantsSimulate) {
    return { type: "simulate", skillKey: skill.key, params, ...outputRequest };
  }

  if (wantsModelOnly || hasParamMutation) {
    return { type: "hfss_model", skillKey: skill.key, params, ...outputRequest };
  }

  return null;
}

function resolveSkillKey(raw: string, context?: IntentInterpreterContext): string {
  const requested = raw.trim().toLowerCase();
  if (!requested) {
    return requested;
  }
  return findMatchingSkill(raw, context)?.key ?? requested;
}

function resolveKnownSkillKey(raw: string, context?: IntentInterpreterContext): string | null {
  return findMatchingSkill(raw, context)?.key ?? null;
}

export function isDirectProviderChatInput(rawInput: string): boolean {
  const input = normalizeInput(rawInput);
  if (!input) return false;

  if (looksLikeMetaClawDomainRequest(input)) {
    return false;
  }

  return DIRECT_CHAT_PATTERNS.some((pattern) => pattern.test(input));
}

export function looksLikeExplicitMetaClawCommand(rawInput: string): boolean {
  const input = normalizeInput(rawInput);
  if (!input) {
    return false;
  }
  return DIRECT_COMMAND_PATTERNS.some((pattern) => pattern.test(input));
}

/**
 * Parse inline key=value overrides from simulate/model/fabricate commands.
 * The interpreter keeps override parsing intentionally generic so the same syntax
 * can be reused across HFSS and TMM backends.
 */
function parseInlineParams(tokens: string[]): Record<string, string> {
  const params: Record<string, string> = {};
  for (const token of tokens) {
    const match = token.match(/^([a-z0-9_]+)=(.+)$/i);
    if (match && match[1] && match[2]) {
      params[match[1].toLowerCase()] = match[2].replace(/^["']|["']$/g, "");
    }
  }
  return params;
}

function parseInlineParamsFromText(text: string): Record<string, string> {
  const params: Record<string, string> = {};
  const pattern = /([a-z0-9_]+)=("([^"\\]|\\.)*"|'([^'\\]|\\.)*'|\S+)/gi;
  let match: RegExpExecArray | null = pattern.exec(text);
  while (match) {
    const key = match[1]?.toLowerCase();
    const rawValue = match[2] ?? "";
    if (key) {
      params[key] = rawValue.replace(/^["']|["']$/g, "").replace(/\\"/g, '"').replace(/\\'/g, "'");
    }
    match = pattern.exec(text);
  }
  return params;
}

function isTruthyToken(value: string | undefined): boolean {
  return /^(1|true|yes|on)$/i.test(value ?? "");
}

function looksLikeMultiphysicsGenerationRequest(input: string): boolean {
  const text = normalizeInput(input);
  if (!text) return false;
  const hasAction = /\b(generate|create|build|design|make|model|simulate|import|apply|give(?:\s+me)?|provide)\b/i.test(text);
  const hasPhysicalCad =
    /\b(cadquery|cad|step|stl|3d\s+model|3d\s+shape|physical\s+(?:shape|body|mechanism)|mechanism|button|switch|latch(?:ing)?|retro[-\s]?reflect(?:or|ive))\b/i.test(
      text,
    );
  const hasRfOrMultiphysics =
    /\b(hfss|pyaedt|rf\s*trace|trace|s-?parameter|electromagnetic|electromechanical|multi[-\s]?physics|multiphysics|\d+(?:\.\d+)?\s*(?:ghz|mhz)|retro[-\s]?reflect(?:or|ive))\b/i.test(
      text,
    );
  return hasAction && hasPhysicalCad && hasRfOrMultiphysics;
}

function parsePaperReproduce(input: string): MetaClawAction | null {
  const match =
    input.match(/^paper\s+reproduce\s+(.+)$/i) ||
    input.match(/^reproduce\s+paper\s+(.+)$/i);
  if (!match?.[1]) return null;

  const parts = match[1].trim().split(/\s+/);
  let splitIndex = parts.length;
  for (let i = parts.length - 1; i >= 0; i -= 1) {
    if (/^[a-z0-9_]+=.*/i.test(parts[i] ?? "")) {
      splitIndex = i;
      continue;
    }
    break;
  }

  const paperPath = parts.slice(0, splitIndex).join(" ").trim();
  if (!paperPath) return null;

  const params = parseInlineParams(parts.slice(splitIndex));
  return {
    type: "paper_reproduce",
    paperPath,
    runSimulation: isTruthyToken(params.run_simulation),
  };
}

function parseSkillCommand(
  input: string,
  context: IntentInterpreterContext | undefined,
  verb: "simulate" | "fabricate" | "model",
): MetaClawAction | null {
  const lower = input.toLowerCase();
  if (!lower.startsWith(`${verb} `)) return null;

  const rest = input.slice(verb.length + 1).trim();
  const firstSpace = rest.indexOf(" ");
  const rawSkill = firstSpace >= 0 ? rest.slice(0, firstSpace) : rest;
  if (!rawSkill) return null;

  const paramText = firstSpace >= 0 ? rest.slice(firstSpace + 1) : "";
  const extracted = extractNaturalLanguageParams(paramText);
  const params: Record<string, string> = { ...extracted.params };
  const issues = [...extracted.issues];

  if (!params.frequency_ghz) {
    // Match "<number> ghz" anywhere in the param text, with optional
    // prepositions like "at", "in", "to", or bare.
    const anyFrequency = paramText.match(
      /(?:at\s+|in\s+|to\s+)?([0-9]+(?:\.[0-9]+)?)\s*ghz\b/i,
    );
    if (anyFrequency?.[1]) {
      const normalizedFrequency = normalizeSimulationParam(
        "frequency_ghz",
        `${anyFrequency[1]} ghz`,
        { requireExplicitUnit: true },
      );
      if (normalizedFrequency.ok) params.frequency_ghz = normalizedFrequency.value;
      else issues.push(normalizedFrequency.issue);
    }
  }
  // Catch-all: bare "<number> mm" when thickness-related words are present
  if (!params.substrate_thickness) {
    const anyThickness = paramText.match(/([0-9]+(?:\.[0-9]+)?)\s*mm\b/i);
    if (anyThickness?.[1] && /\b(thick|substrate|dielectric\s+layer)\b/i.test(paramText)) {
      const normalizedThickness = normalizeSimulationParam(
        "substrate_thickness",
        `${anyThickness[1]} mm`,
        { requireExplicitUnit: true },
      );
      if (normalizedThickness.ok) params.substrate_thickness = normalizedThickness.value;
      else issues.push(normalizedThickness.issue);
    }
  }

  if (issues.length > 0) return invalidRequest(input, issues);

  const knownRawSkillKey = resolveKnownSkillKey(rawSkill, context);
  const resolvedSkillSource =
    knownRawSkillKey ||
    (Object.keys(params).length === 0 && context?.skills?.length ? rest : rawSkill);
  const skillKey =
    knownRawSkillKey ??
    resolveSkillKey(resolvedSkillSource, context);
  const selectedSkill = findMatchingSkill(skillKey, context);
  const outputRequest = selectedSkill
    ? reconcileRequestedOutputs(input, selectedSkill, params)
    : {};
  if (outputRequest.error) return outputRequest.error;

  if (verb === "simulate") {
    return { type: "simulate", skillKey, params, ...outputRequest };
  }
  if (verb === "fabricate") {
    return { type: "fabricate", skillKey, params, ...outputRequest };
  }
  return { type: "hfss_model", skillKey, params, ...outputRequest };
}

/**
 * Parse: skill add <name> => <command template>
 * Also accepts: skill add <name> <command template>
 */
function parseAddSkill(input: string): MetaClawAction | null {
  const arrowMatch = input.match(/^skill\s+add\s+([a-z0-9_-]+)\s+=>\s+(.+)$/i);
  if (arrowMatch && arrowMatch[1] && arrowMatch[2]) {
    return {
      type: "add_skill",
      name: arrowMatch[1].trim().toLowerCase(),
      commandTemplate: arrowMatch[2].trim(),
    };
  }

  const spaceMatch = input.match(/^skill\s+add\s+([a-z0-9_-]+)\s+(.+)$/i);
  if (spaceMatch && spaceMatch[1] && spaceMatch[2]) {
    return {
      type: "add_skill",
      name: spaceMatch[1].trim().toLowerCase(),
      commandTemplate: spaceMatch[2].trim(),
    };
  }
  return null;
}

function parseRemoveSkill(input: string): MetaClawAction | null {
  const match =
    input.match(/^skill\s+remove\s+([a-z0-9_-]+)$/i) ||
    input.match(/^remove\s+skill\s+([a-z0-9_-]+)$/i);
  if (!match?.[1]) return null;
  return { type: "remove_skill", name: match[1].trim().toLowerCase() };
}

function parseRunSkill(input: string): MetaClawAction | null {
  const match = input.match(/^run\s+skill\s+([a-z0-9_-]+)\s*(.*)$/i);
  if (!match?.[1]) return null;
  return {
    type: "run_skill",
    name: match[1].trim().toLowerCase(),
    instruction: (match[2] ?? "").trim(),
  };
}

/**
 * The intent interpreter is the single place where MetaClaw turns user text
 * into structured actions. Every surface should call into this logic directly
 * or indirectly so new simulation engines do not create divergent parsers.
 */
export function interpretMetaClawInput(
  rawInput: string,
  context?: IntentInterpreterContext,
): MetaClawAction {
  const input = normalizeInput(rawInput);
  const lower = input.toLowerCase();
  const tokens = tokenize(input);

  if (!input || input === "?" || lower === "help" || tokens.has("help")) {
    return { type: "help" };
  }
  if (tokens.has("exit") || tokens.has("quit") || tokens.has("bye")) {
    return { type: "exit" };
  }
  if (lower === "status" || lower === "state" || (tokens.has("status") && tokens.size <= 2)) {
    return { type: "status" };
  }
  if (
    lower === "skills" ||
    lower === "list skills" ||
    lower === "list" ||
    (tokens.has("skills") && (tokens.has("list") || tokens.has("show") || tokens.size <= 2))
  ) {
    return { type: "list_skills" };
  }
  if (lower === "learn" || lower === "learn project" || lower === "scan" || lower === "refresh") {
    return { type: "learn_project" };
  }
  if (lower === "pause") {
    return { type: "pause" };
  }
  if (lower === "resume" || lower === "resume_engine" || lower === "unpause") {
    return { type: "resume_engine" };
  }
  if (lower === "agents" || lower === "agent status" || lower === "agent statuses") {
    return { type: "agents" };
  }
  if (looksLikeMultiphysicsGenerationRequest(input)) {
    return { type: "multiphysics_generate", description: input };
  }
  if (lower.startsWith("design ")) {
    const spec = input.slice("design ".length).trim();
    if (spec) return { type: "design", spec };
  }

  const addSkill = parseAddSkill(input);
  if (addSkill) return addSkill;

  const removeSkill = parseRemoveSkill(input);
  if (removeSkill) return removeSkill;

  const runSkill = parseRunSkill(input);
  if (runSkill) return runSkill;

  const paperReproduce = parsePaperReproduce(input);
  if (paperReproduce) return paperReproduce;

  if (
    lower.startsWith("provider ") ||
    lower.startsWith("use provider ") ||
    lower.startsWith("use ")
  ) {
    const provider = parseProviderFromText(input);
    if (provider) return { type: "set_provider", provider };
  }
  if (lower.startsWith("ask ")) {
    return { type: "ask_provider", prompt: input.slice(4).trim() };
  }

  const modelAction = parseSkillCommand(input, context, "model");
  if (modelAction) return modelAction;

  const simulateAction = parseSkillCommand(input, context, "simulate");
  if (simulateAction) return simulateAction;

  const fabricateAction = parseSkillCommand(input, context, "fabricate");
  if (fabricateAction) return fabricateAction;

  const naturalLanguageAction = parseNaturalLanguageDomainAction(input, context);
  if (naturalLanguageAction) return naturalLanguageAction;

  // Explicit HFSS engine controls go through the intent layer too so the UI,
  // CLI, and future automation paths all share the same action vocabulary.
  if ((tokens.has("start") || tokens.has("launch")) && tokens.has("hfss")) {
    return { type: "hfss_start" };
  }
  if (
    (tokens.has("close") || tokens.has("stop") || tokens.has("shutdown") || tokens.has("kill")) &&
    tokens.has("hfss")
  ) {
    return { type: "hfss_close" };
  }
  if (
    (tokens.has("run") && tokens.has("simulation")) ||
    lower === "solve" ||
    lower === "run solve"
  ) {
    return { type: "hfss_run_simulation" };
  }
  if (
    (tokens.has("generate") && tokens.has("reports")) ||
    lower === "reports" ||
    lower === "generate report"
  ) {
    return { type: "hfss_generate_reports" };
  }

  if (
    (tokens.has("start") || tokens.has("launch")) &&
    (tokens.has("flask") || tokens.has("server") || tokens.has("app"))
  ) {
    return { type: "flask_start" };
  }
  if (
    (tokens.has("stop") || tokens.has("kill") || tokens.has("shutdown")) &&
    (tokens.has("flask") || tokens.has("server") || tokens.has("app"))
  ) {
    return { type: "flask_stop" };
  }

  // Natural fallback: a bare skill name should map to the catalog entry. This
  // keeps conversational usage ergonomic while still resolving through the
  // shared skill catalog rather than hard-coding HFSS-only assumptions.
  if (tokens.size === 1) {
    const rawSkill = [...tokens][0];
    const resolvedSkillKey = rawSkill ? resolveKnownSkillKey(rawSkill, context) : null;
    if (resolvedSkillKey) {
      return {
        type: "simulate",
        skillKey: resolvedSkillKey,
        params: {},
      };
    }
  }

  return { type: "unknown", input };
}

export function parseMetaClawInput(
  rawInput: string,
  context?: IntentInterpreterContext,
): MetaClawAction {
  return interpretMetaClawInput(rawInput, context);
}
