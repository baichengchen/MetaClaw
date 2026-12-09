/**
 * Generate a 10,000-command test dataset for MetaClaw's intent interpreter.
 *
 * Categories:
 * 1. Concise commands (direct, minimal)
 * 2. Detailed commands with parameters
 * 3. Natural language with extra/unnecessary info
 * 4. Impossible/out-of-scope requests
 * 5. Parameter-only modifications
 * 6. Multi-step requests
 * 7. Typos and variations
 *
 * Each entry has:
 *   input: string        — raw user input
 *   expected_action: string — "simulate"|"model"|"fabricate"|"deny"|"chat"|"clarify"|...
 *   expected_skill: string  — skill key or ""
 *   expected_params: object — parameter overrides that MUST be extracted
 *   category: string       — test category
 */

import * as fs from "node:fs";
import * as path from "node:path";

interface TestCase {
  input: string;
  expected_action: string;
  expected_skill: string;
  expected_params: Record<string, string>;
  category: string;
}

const SKILLS = ["automs", "millimirror", "metasight"] as const;
type Skill = (typeof SKILLS)[number];

const SKILL_DEFAULTS: Record<Skill, { freq: number; er: number; thick: number; cell: number }> = {
  automs: { freq: 60.0, er: 2.57, thick: 0.5, cell: 2.5 },
  millimirror: { freq: 60.0, er: 2.55, thick: 0.5, cell: 1.25 },
  metasight: { freq: 77.0, er: 2.57, thick: 1.0, cell: 0.9 },
};

const SKILL_LABELS: Record<Skill, string[]> = {
  automs: ["automs", "AutoMS", "AUTOMS", "auto ms", "auto-ms"],
  millimirror: ["millimirror", "MilliMirror", "MILLIMIRROR", "milli mirror", "milli-mirror"],
  metasight: ["metasight", "MetaSight", "METASIGHT", "meta sight", "meta-sight"],
};

const VERBS = ["simulate", "model", "fabricate"];
const FREQ_VALUES = [20, 24, 28, 30, 40, 50, 55, 60, 65, 70, 77, 80, 90, 100, 120];
const ER_VALUES = [1.5, 2.0, 2.2, 2.5, 2.57, 3.0, 3.5, 4.0, 4.4];
const THICK_VALUES = [0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 3.0];
const CELL_VALUES = [0.5, 0.9, 1.0, 1.25, 2.0, 2.5, 3.0, 5.0];
const MATERIALS_SUB = ["FR4", "PLA", "Rogers", "ABS", "F4B", "Teflon"];
const MATERIALS_MET = ["copper", "aluminum", "gold", "pec", "steel", "silver"];

function pick<T>(arr: readonly T[]): T {
  return arr[Math.floor(Math.random() * arr.length)]!;
}

function pickSkill(): Skill {
  return pick(SKILLS);
}

function pickLabel(skill: Skill): string {
  return pick(SKILL_LABELS[skill]);
}

function rng(min: number, max: number): number {
  return Math.floor(Math.random() * (max - min + 1)) + min;
}

function rngFloat(min: number, max: number, decimals = 1): number {
  return parseFloat((Math.random() * (max - min) + min).toFixed(decimals));
}

const cases: TestCase[] = [];

// ===== Category 1: Concise commands (2000) =====
for (let i = 0; i < 2000; i++) {
  const verb = pick(VERBS);
  const skill = pickSkill();
  const label = pickLabel(skill);
  cases.push({
    input: `${verb} ${label}`,
    expected_action: verb === "model" ? "hfss_model" : verb,
    expected_skill: skill,
    expected_params: {},
    category: "concise",
  });
}

// ===== Category 2: Detailed with parameters (2500) =====
for (let i = 0; i < 2500; i++) {
  const verb = pick(VERBS);
  const skill = pickSkill();
  const label = pickLabel(skill);
  const params: Record<string, string> = {};
  const paramParts: string[] = [];

  // Random subset of parameters
  if (Math.random() < 0.6) {
    const f = pick(FREQ_VALUES);
    params.frequency_ghz = String(f);
    const formats = [
      `at ${f} ghz`,
      `at ${f}ghz`,
      `in ${f} ghz`,
      `${f} ghz`,
      `${f}ghz`,
      `frequency ${f} ghz`,
      `freq=${f}`,
      `frequency_ghz=${f}`,
    ];
    paramParts.push(pick(formats));
  }
  if (Math.random() < 0.3) {
    const t = pick(THICK_VALUES);
    params.substrate_thickness = String(t);
    const formats = [
      `thickness ${t}mm`,
      `substrate_thickness=${t}`,
      `with thickness ${t} mm`,
      `${t}mm thick`,
    ];
    paramParts.push(pick(formats));
  }
  if (Math.random() < 0.2) {
    const er = pick(ER_VALUES);
    params.substrate_er = String(er);
    const formats = [
      `er=${er}`,
      `substrate_er=${er}`,
      `permittivity ${er}`,
      `epsilon r ${er}`,
    ];
    paramParts.push(pick(formats));
  }
  if (Math.random() < 0.15) {
    const mat = pick(MATERIALS_SUB);
    params.substrate_material = mat;
    paramParts.push(`substrate_material=${mat}`);
  }
  if (Math.random() < 0.1) {
    const met = pick(MATERIALS_MET);
    params.metal_material = met;
    paramParts.push(`metal_material=${met}`);
  }

  const input = `${verb} ${label} ${paramParts.join(" ")}`.trim();
  cases.push({
    input,
    expected_action: verb === "model" ? "hfss_model" : verb,
    expected_skill: skill,
    expected_params: params,
    category: "detailed",
  });
}

// ===== Category 3: Natural language with unnecessary info (2000) =====
const FILLER_PHRASES = [
  "please", "can you", "could you", "I want to", "I need to", "I would like to",
  "let's", "help me", "go ahead and", "now", "quickly", "ASAP",
];
const UNNECESSARY_INFO = [
  "for my thesis project",
  "before the meeting tomorrow",
  "on my laptop",
  "using the latest version",
  "for the 5G research paper",
  "as part of the antenna array study",
  "for the satellite communication project",
  "in the K-band",
  "for radar applications",
  "design",
  "the design",
  "the model",
  "unit cell",
];

for (let i = 0; i < 2000; i++) {
  const verb = pick(VERBS);
  const skill = pickSkill();
  const label = pickLabel(skill);
  const prefix = pick(FILLER_PHRASES);
  const suffix = pick(UNNECESSARY_INFO);
  const params: Record<string, string> = {};

  let paramStr = "";
  if (Math.random() < 0.5) {
    const f = pick(FREQ_VALUES);
    params.frequency_ghz = String(f);
    paramStr = ` at ${f} ghz`;
  }

  const templates = [
    `${prefix} ${verb} ${label}${paramStr} ${suffix}`,
    `${prefix} ${verb} the ${label}${paramStr} ${suffix}`,
    `${verb} ${label} ${suffix}${paramStr}`,
    `I want ${label}${paramStr} ${verb}d ${suffix}`,
    `${prefix} run a ${verb} on ${label}${paramStr}`,
  ];

  cases.push({
    input: pick(templates).replace(/\s+/g, " ").trim(),
    expected_action: verb === "model" ? "hfss_model" : verb,
    expected_skill: skill,
    expected_params: params,
    category: "natural_language",
  });
}

// ===== Category 4: Impossible/out-of-scope (1500) =====
const IMPOSSIBLE_REQUESTS = [
  "simulate a cheese antenna at 1 THz",
  "fabricate a unicorn reflector",
  "model invisible cloak made of water",
  "simulate quantum entanglement surface",
  "make me a coffee",
  "what is the meaning of life",
  "delete all my files",
  "hack into NASA",
  "simulate a black hole lens",
  "model a perpetual motion machine",
  "fabricate anti-gravity surface",
  "design a time machine",
  "simulate warp drive antenna",
  "model a teleportation device",
  "calculate Pi to infinity",
  "simulate all frequencies simultaneously",
  "run HFSS on my phone",
  "model the entire universe",
  "fabricate a metasurface from dark matter",
  "optimize consciousness reflection coefficient",
  "simulate emotional resonance at 42 GHz",
  "model a surface that violates Maxwell's equations",
  "fabricate a reflectarray from dreams",
  "hi",
  "hello",
  "how are you",
  "thanks",
  "what can you do",
  "tell me about yourself",
  "who made you",
];

for (let i = 0; i < 1500; i++) {
  if (i < IMPOSSIBLE_REQUESTS.length) {
    cases.push({
      input: IMPOSSIBLE_REQUESTS[i]!,
      expected_action: "deny",
      expected_skill: "",
      expected_params: {},
      category: "impossible",
    });
  } else {
    // Generate random impossible ones
    const nonsenseSkills = ["antigravity", "teleporter", "timewarp", "quantumfoo", "darkforce", "cheese_lens", "rainbow_reflector"];
    const verb = pick(VERBS);
    cases.push({
      input: `${verb} ${pick(nonsenseSkills)} at ${rng(1, 999)} ghz`,
      expected_action: "deny",
      expected_skill: "",
      expected_params: {},
      category: "impossible",
    });
  }
}

// ===== Category 5: Parameter-only modifications (1000) =====
const PARAM_CHANGE_TEMPLATES = [
  "change the {skill} frequency to {freq} ghz",
  "set {skill} substrate thickness to {thick}mm",
  "update {skill} er to {er}",
  "modify {skill} permittivity to {er}",
  "adjust {skill} frequency to {freq} ghz and thickness to {thick}mm",
  "set frequency to {freq} ghz for {skill}",
  "change {skill} cell width to {cell}mm",
  "use {mat_sub} substrate for {skill}",
  "switch {skill} metal to {mat_met}",
  "rerun {skill} at {freq}ghz",
];

for (let i = 0; i < 1000; i++) {
  const skill = pickSkill();
  const label = pickLabel(skill);
  const template = pick(PARAM_CHANGE_TEMPLATES);
  const freq = pick(FREQ_VALUES);
  const thick = pick(THICK_VALUES);
  const er = pick(ER_VALUES);
  const cell = pick(CELL_VALUES);
  const matSub = pick(MATERIALS_SUB);
  const matMet = pick(MATERIALS_MET);

  const input = template
    .replace("{skill}", label)
    .replace("{freq}", String(freq))
    .replace("{thick}", String(thick))
    .replace("{er}", String(er))
    .replace("{cell}", String(cell))
    .replace("{mat_sub}", matSub)
    .replace("{mat_met}", matMet);

  const params: Record<string, string> = {};
  if (input.includes("ghz") || input.includes("frequency")) params.frequency_ghz = String(freq);
  if (input.includes("thickness") || input.includes("thick")) params.substrate_thickness = String(thick);
  if (input.includes("er") || input.includes("permittivity")) params.substrate_er = String(er);
  if (input.includes("cell width")) params.cell_width = String(cell);
  if (input.includes("substrate") && input.includes(matSub)) params.substrate_material = matSub;
  if (input.includes("metal") && input.includes(matMet)) params.metal_material = matMet;

  cases.push({
    input,
    expected_action: "simulate",
    expected_skill: skill,
    expected_params: params,
    category: "param_modification",
  });
}

// ===== Category 6: Multi-step / compound requests (500) =====
const COMPOUND_TEMPLATES = [
  "simulate {s1} and then simulate {s2}",
  "model {s1} at {f1} ghz, then model {s2} at {f2} ghz",
  "simulate {s1} and {s2}",
  "run {s1} at {f1}ghz and {s2} at {f2}ghz",
  "first model {s1} then simulate it",
  "load {s1} geometry and run simulation",
  "start hfss and simulate {s1}",
  "simulate {s1} at {f1} ghz then generate reports",
  "model {s1} with er={er} and thickness {t}mm",
];

for (let i = 0; i < 500; i++) {
  const s1 = pickSkill();
  const s2 = pickSkill();
  const f1 = pick(FREQ_VALUES);
  const f2 = pick(FREQ_VALUES);
  const er = pick(ER_VALUES);
  const t = pick(THICK_VALUES);

  const template = pick(COMPOUND_TEMPLATES);
  const input = template
    .replace("{s1}", pickLabel(s1))
    .replace("{s2}", pickLabel(s2))
    .replace("{f1}", String(f1))
    .replace("{f2}", String(f2))
    .replace("{er}", String(er))
    .replace("{t}", String(t));

  // For compound requests the primary skill is the first one mentioned
  const params: Record<string, string> = {};
  if (input.match(/\d+\s*ghz/i)) {
    const match = input.match(/(\d+(?:\.\d+)?)\s*ghz/i);
    if (match) params.frequency_ghz = match[1]!;
  }
  if (input.match(/er\s*=\s*[\d.]+/i)) params.substrate_er = String(er);
  if (input.match(/thickness\s+[\d.]+/i)) params.substrate_thickness = String(t);

  cases.push({
    input,
    expected_action: "simulate",
    expected_skill: s1,
    expected_params: params,
    category: "compound",
  });
}

// ===== Category 7: Typos and variations (500) =====
const TYPO_TEMPLATES = [
  "smulate {skill}",
  "simulat {skill}",
  "simuate {skill} at {freq}ghz",
  "mdel {skill}",
  "modle {skill}",
  "fabircate {skill}",
  "simualte {skill} {freq} ghz",
  "simulate {skill} frequeny {freq}",
  "simulate {skill} at {freq} Ghz",
  "simulate {skill} at {freq} GHZ",
  "simulate {skill} at {freq} GHz",
  "SIMULATE {skill}",
  "Model {skill}",
  "FABRICATE {skill}",
  "Simulate {skill} AT {freq} GHZ",
];

for (let i = 0; i < 500; i++) {
  const skill = pickSkill();
  const freq = pick(FREQ_VALUES);
  const template = pick(TYPO_TEMPLATES);
  const input = template.replace("{skill}", pickLabel(skill)).replace("{freq}", String(freq));

  const params: Record<string, string> = {};
  if (input.match(/\d+\s*g?hz/i)) params.frequency_ghz = String(freq);

  // Typos in verb won't match — expected to be "unknown" or "deny"
  const hasTypoVerb = /^(smulate|simulat|simuate|mdel|modle|fabircate|simualte)\b/i.test(input);
  cases.push({
    input,
    expected_action: hasTypoVerb ? "unknown" : input.toLowerCase().startsWith("simulate") ? "simulate" : input.toLowerCase().startsWith("model") ? "hfss_model" : "fabricate",
    expected_skill: hasTypoVerb ? "" : skill,
    expected_params: hasTypoVerb ? {} : params,
    category: "typos",
  });
}

// Shuffle
for (let i = cases.length - 1; i > 0; i--) {
  const j = Math.floor(Math.random() * (i + 1));
  [cases[i], cases[j]] = [cases[j]!, cases[i]!];
}

// Write output
const outPath = path.join(
  path.dirname(new URL(import.meta.url).pathname.replace(/^\/([A-Z]:)/, "$1")),
  "..",
  "..",
  "python",
  "simulation",
  "test_command_dataset.json",
);
fs.writeFileSync(outPath, JSON.stringify(cases, null, 2));
console.log(`Generated ${cases.length} test cases to ${outPath}`);

// Print category summary
const summary: Record<string, number> = {};
for (const c of cases) {
  summary[c.category] = (summary[c.category] ?? 0) + 1;
}
console.log("Category breakdown:");
for (const [cat, count] of Object.entries(summary).sort()) {
  console.log(`  ${cat}: ${count}`);
}
