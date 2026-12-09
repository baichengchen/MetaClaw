// The static family table of the parts library (DESIGN-PARTS 1.7) and ParamSpec building (1.6).

import type { ParamSlot, ParamSpec } from '../../src/parts/types.ts';

export type FamilyParam = { name: string; short: string; main: boolean };

export type FamilyDef = {
  family: string;
  sourceKey: string;
  idCode: string;
  position: number;
  label: string;
  plural: string;
  description: string;
  ports: number;
  /** Every parameter of the family (the TOML must name exactly these; its order sets the slots). */
  params: readonly FamilyParam[];
};

const p = (name: string, short: string, main = false): FamilyParam => ({ name, short, main });

export const FAMILIES: readonly FamilyDef[] = Object.freeze([
  {
    family: 'signal-via', sourceKey: 'via', idCode: 'v', position: 1, label: 'Signal via', plural: 'Signal vias',
    description: 'A signal via from the top to the bottom layer of a five-layer board, with a ground via and a neighbouring pad nearby.',
    ports: 2,
    params: [
      p('drill_mm', 'Drill', true), p('pad_mm', 'Pad', true), p('antipad_mm', 'Antipad', true), p('l0_width_mm', 'Top w', true),
      p('l4_width_mm', 'Bottom w'), p('ground_distance_mm', 'Gnd dist.'), p('foreign_distance_mm', 'Pad dist.'),
      p('exit_deg', 'Exit', true), p('ground_deg', 'Gnd dir.'), p('foreign_deg', 'Pad dir.'),
    ],
  },
  {
    family: 'microstrip-bend', sourceKey: 'bend', idCode: 'b', position: 2, label: 'Microstrip bend', plural: 'Microstrip bends',
    description: 'A right-angle microstrip bend with an optional mitre.',
    ports: 2,
    params: [p('h_mm', 'h', true), p('eps_r', 'εr', true), p('w_mm', 'w', true), p('mitre_frac', 'Mitre', true)],
  },
  {
    family: 'microstrip-step', sourceKey: 'step', idCode: 's', position: 3, label: 'Microstrip width step', plural: 'Microstrip width steps',
    description: 'A change of microstrip width, with an optional lateral offset.',
    ports: 2,
    params: [p('h_mm', 'h', true), p('eps_r', 'εr', true), p('w1_mm', 'w1', true), p('w2_mm', 'w2', true), p('offset_mm', 'Offset', true)],
  },
  {
    family: 'microstrip-tee', sourceKey: 'tee', idCode: 't', position: 4, label: 'Microstrip tee', plural: 'Microstrip tees',
    description: 'A microstrip T-junction with an optional notch at the junction.',
    ports: 3,
    params: [
      p('h_mm', 'h', true), p('eps_r', 'εr', true), p('wm_mm', 'Main w', true), p('ws_mm', 'Branch w', true),
      p('notch_d_mm', 'Notch', true), p('notch_w_mm', 'Notch w'),
    ],
  },
  {
    family: 'microstrip-to-stripline', sourceKey: 'ms2sl', idCode: 'm', position: 5, label: 'Microstrip-to-stripline transition',
    plural: 'Microstrip-to-stripline transitions',
    description: 'A transition from a top-layer microstrip to an inner stripline through a blind or through via with four ground vias.',
    ports: 2,
    params: [
      p('eps_r', 'εr'), p('d1_mm', 'd1'), p('d2_mm', 'd2'), p('d3_mm', 'd3'), p('w_ms_mm', 'MS w', true), p('w_sl_mm', 'SL w', true),
      p('drill_mm', 'Drill', true), p('antipad_mm', 'Antipad', true), p('via_span', 'Via', true), p('gnd_r_mm', 'Gnd r'),
    ],
  },
  {
    family: 'bga-ball-transition', sourceKey: 'bga', idCode: 'g', position: 6, label: 'BGA ball transition', plural: 'BGA ball transitions',
    description: 'A signal path from a package through a solder ball into a board, with inner ground balls and a ground fence.',
    ports: 2,
    params: [
      p('pitch_mm', 'Pitch', true), p('ball_d_mm', 'Ball', true), p('standoff_mm', 'Standoff', true), p('pkg_pad_mm', 'Pkg pad', true),
      p('brd_pad_mm', 'Board pad'), p('gnd_pattern', 'Ground balls', true),
    ],
  },
]);

export function familyById(family: string): FamilyDef | null {
  return FAMILIES.find((f) => f.family === family) ?? null;
}

export function familyBySourceKey(key: string): FamilyDef | null {
  return FAMILIES.find((f) => f.sourceKey === key) ?? null;
}

/** A parameter of one part as read from its TOML. */
export type TomlParam = { name: string; label: string; unit: string; value: number | string };

/** At most this many distinct numeric values make a parameter a choice (DESIGN-PARTS 1.6). */
export const CHOICE_MAX_VALUES = 8;

/** Dimensionless units the exporter writes ('1', '') become ''. */
export function normaliseUnit(unit: string): string {
  return unit === '1' ? '' : unit;
}

/** The smallest positive gap between distinct sorted values, or null when the values are not on one grid. */
export function gridStep(sortedDistinct: readonly number[]): number | null {
  if (sortedDistinct.length < 2) return null;
  let smallest = Infinity;
  for (let i = 1; i < sortedDistinct.length; i += 1) smallest = Math.min(smallest, sortedDistinct[i] - sortedDistinct[i - 1]);
  if (!(smallest > 0) || !Number.isFinite(smallest)) return null;
  const step = Number(smallest.toPrecision(12));
  for (let i = 1; i < sortedDistinct.length; i += 1) {
    const ratio = (sortedDistinct[i] - sortedDistinct[0]) / step;
    if (Math.abs(ratio - Math.round(ratio)) > 1e-6) return null;
  }
  return step;
}

/**
 * The ParamSpecs of a family from its accepted parts. `order` is the TOML parameter order (the same for
 * every part); numeric parameters take p1.. in that order, the one text parameter takes c1.
 */
export function buildParamSpecs(def: FamilyDef, order: readonly TomlParam[], parts: readonly (readonly TomlParam[])[]): ParamSpec[] {
  const specs: ParamSpec[] = [];
  let numericSlot = 0;
  let textSlots = 0;
  order.forEach((first, index) => {
    const meta = def.params.find((q) => q.name === first.name);
    if (!meta) throw new Error(`The parameter ${first.name} is not one of the family's parameters.`);
    const values = parts.map((part) => part[index].value);
    const text = typeof first.value === 'string';
    let slot: ParamSlot;
    if (text) {
      textSlots += 1;
      if (textSlots > 1) throw new Error('A family may have at most one text parameter.');
      slot = 'c1';
    } else {
      numericSlot += 1;
      if (numericSlot > 10) throw new Error('A family may have at most ten numeric parameters.');
      slot = `p${numericSlot}` as ParamSlot;
    }
    const base = { slot, name: first.name, label: first.label, short: meta.short, unit: normaliseUnit(first.unit) };
    if (text) {
      const distinct = [...new Set(values as string[])].sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));
      specs.push({ ...base, control: 'choice', values: distinct, main: meta.main });
      return;
    }
    const distinct = [...new Set(values as number[])].sort((a, b) => a - b);
    if (distinct.length <= CHOICE_MAX_VALUES) {
      specs.push({ ...base, control: 'choice', values: distinct, main: meta.main });
    } else {
      specs.push({ ...base, control: 'range', min: distinct[0], max: distinct[distinct.length - 1], step: gridStep(distinct), main: meta.main });
    }
  });
  // Stored in slot order (migration 0006: p1..p10, then c1).
  const rank = (s: ParamSpec) => (s.slot === 'c1' ? 11 : Number(s.slot.slice(1)));
  return specs.sort((a, b) => rank(a) - rank(b));
}
