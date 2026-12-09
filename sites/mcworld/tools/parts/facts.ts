// The TOML check of a part (DESIGN-PARTS 2.3 rule 4), its facts block `metahz.part-facts/1` (1.6) and
// its item summary through the Worker's own validators.

import { mergeSummaryFacts } from '../../src/validate.ts';
import type { FamilyDef, TomlParam } from './families.ts';
import { normaliseUnit } from './families.ts';
import type { Touchstone } from './touchstone.ts';

export const PART_TOML_SCHEMA = 'metahz.interconnect-part/1';
export const FACTS_SCHEMA = 'metahz.part-facts/1';
export const MAX_FACTS_BYTES = 8 * 1024;

type Table = Record<string, unknown>;

const isTable = (v: unknown): v is Table => !!v && typeof v === 'object' && !Array.isArray(v);

export type PartToml = {
  params: TomlParam[];
  fixed: TomlParam[];
  frequency: { startGhz: number; stopGhz: number; stepGhz: number; points: number };
  category: string;
  stackup: unknown[];
  ports: unknown[];
  model: Table;
  quality: Table;
};

function namedTables(value: unknown, what: string, allowText: boolean): TomlParam[] {
  if (value === undefined) return [];
  if (!isTable(value)) throw new Error(`TOML ${what} is not a table`);
  const out: TomlParam[] = [];
  for (const [name, entry] of Object.entries(value)) {
    if (!/^[a-z][a-z0-9_]*$/i.test(name)) throw new Error(`TOML ${what} contains an invalid name`);
    if (!isTable(entry)) throw new Error(`TOML ${what}.${name} is not a table`);
    const v = entry.value;
    const numeric = typeof v === 'number' && Number.isFinite(v);
    const text = allowText && typeof v === 'string' && v.length > 0;
    if (!numeric && !text) throw new Error(`TOML ${what}.${name} has no finite value`);
    if (typeof entry.unit !== 'string') throw new Error(`TOML ${what}.${name} has no unit`);
    if (typeof entry.label !== 'string' || entry.label.trim() === '') throw new Error(`TOML ${what}.${name} has no label`);
    out.push({ name, label: entry.label, unit: entry.unit, value: v as number | string });
  }
  return out;
}

/** Checks the TOML of one part against its family and returns what the import needs. */
export function readPartToml(toml: Table, def: FamilyDef): PartToml {
  if (toml.schema !== PART_TOML_SCHEMA) throw new Error('TOML schema is not metahz.interconnect-part/1');
  const params = namedTables(toml.parameters, 'parameters', true);
  const expected = def.params.map((p) => p.name).sort();
  const names = params.map((p) => p.name);
  if (names.length !== expected.length || [...names].sort().some((n, i) => n !== expected[i])) {
    throw new Error("TOML parameters are not the family's parameters");
  }
  for (const p of params) {
    const choice = p.name === 'via_span' || p.name === 'gnd_pattern';
    if (choice !== (typeof p.value === 'string') || (choice && normaliseUnit(p.unit) !== '')) {
      throw new Error(`TOML parameters.${p.name} has the wrong value type or unit`);
    }
  }
  const fixed = namedTables(toml.fixed, 'fixed', true);
  const f = toml.frequency;
  if (!isTable(f)) throw new Error('TOML frequency block missing');
  const startGhz = f.start_ghz;
  const stopGhz = f.stop_ghz;
  const stepGhz = f.step_ghz;
  const points = f.points;
  if (![startGhz, stopGhz, stepGhz].every((x) => typeof x === 'number' && x > 0 && Number.isFinite(x * 1e9))) {
    throw new Error('TOML frequency block not valid');
  }
  if (points !== 40) throw new Error('TOML frequency block must specify 40 points');
  return {
    params,
    fixed,
    frequency: { startGhz: startGhz as number, stopGhz: stopGhz as number, stepGhz: stepGhz as number, points: points as number },
    category: typeof toml.category === 'string' ? toml.category : '',
    stackup: Array.isArray(toml.stackup) ? toml.stackup : [],
    ports: Array.isArray(toml.ports) ? toml.ports : [],
    model: isTable(toml.model) ? toml.model : {},
    quality: isTable(toml.quality) ? toml.quality : {},
  };
}

/** The Touchstone frequencies equal start + k * step of the TOML (1e-9 relative) and their count. */
export function checkFrequencies(ts: Touchstone, f: PartToml['frequency']): void {
  if (ts.frequenciesHz.length !== f.points) throw new Error(`Touchstone holds ${ts.frequenciesHz.length} frequencies, TOML says ${f.points}`);
  ts.frequenciesHz.forEach((hz, k) => {
    const want = (f.startGhz + k * f.stepGhz) * 1e9;
    if (Math.abs(hz - want) > 1e-9 * Math.max(Math.abs(want), 1)) throw new Error('Touchstone frequencies differ from the TOML frequency block');
  });
  const last = (f.startGhz + (f.points - 1) * f.stepGhz) * 1e9;
  if (Math.abs(last - f.stopGhz * 1e9) > 1e-9 * Math.abs(last)) throw new Error('TOML frequency block is not consistent');
}

export type FactsInput = {
  def: FamilyDef;
  number: number;
  category: string;
  toml: PartToml;
  ts: Touchstone;
  rl: number;
  il: number;
};

const param = (p: TomlParam) => ({ name: p.name, label: p.label, value: p.value, unit: normaliseUnit(p.unit) });

/** The facts block of DESIGN-PARTS 1.6 (JSON, at most 8 KB). */
export function buildFacts(input: FactsInput): Record<string, unknown> {
  const { def, toml, ts } = input;
  const facts = {
    schema: FACTS_SCHEMA,
    family: def.family,
    number: input.number,
    category: input.category,
    ports: ts.ports,
    frequency: { start_hz: toml.frequency.startGhz * 1e9, stop_hz: toml.frequency.stopGhz * 1e9, points: toml.frequency.points },
    reference_ohm: ts.referenceOhm,
    parameters: toml.params.map(param),
    fixed: toml.fixed.map(param),
    stackup: toml.stackup,
    port_list: toml.ports,
    model: toml.model,
    quality: toml.quality,
    derived: { return_loss_worst_db: input.rl, insertion_loss_worst_db: input.il },
  };
  if (new TextEncoder().encode(JSON.stringify(facts)).byteLength > MAX_FACTS_BYTES) throw new Error('facts block larger than 8 KB');
  return facts;
}

/** The item summary an upload of the same file would store: item.json summary merged with the file facts. */
export function buildSummary(summary: Record<string, string | number>, fileFacts: Record<string, string | number>): Record<string, string | number> {
  return mergeSummaryFacts(summary, fileFacts);
}
