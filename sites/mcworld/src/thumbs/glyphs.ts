// The per-kind G0 glyph of the generated image (DESIGN-THUMBS 1.5): a self-contained copy of the card
// drawing in demos/metaRayBan_antenna/site/lib/mcworld/preview/{model,facts}.ts (lane mcwui), copied on
// 2026-12-03 because model.ts imports './facts' at run time, which the Worker cannot resolve (request R1).
// Once model.ts has no runtime relative import, generate.ts imports previewModel from it instead (one
// import line) and this file stays as the fallback. Numbers from the facts only set sizes and counts;
// no item text reaches a shape.

import { previewToThumbScene } from '../../../../demos/metaRayBan_antenna/site/lib/mcworld/thumbs/shared.ts';
import type { ThumbScene } from '../../../../demos/metaRayBan_antenna/site/lib/mcworld/thumbs/shared.ts';

type ItemSummary = Record<string, string | number>;

// ---------------------------------------------------------------- fact readers (copy of preview/facts.ts)
const NUMBER = String.raw`(\d+(?:\.\d+)?(?:e[+-]?\d+)?)`;
const LENGTH = new RegExp(String.raw`^\s*${NUMBER}\s*(?:[×x]\s*\d+(?:\.\d+)?(?:e[+-]?\d+)?\s*)?(mm|µm|μm|um|cm|m)?\s*$`, 'i');
const LENGTH_SCALE: Record<string, number> = { mm: 1, 'µm': 1e-3, 'μm': 1e-3, um: 1e-3, cm: 10, m: 1000 };
const BAND = new RegExp(String.raw`^\s*${NUMBER}\s*(?:(?:[–—-]|to)\s*${NUMBER}\s*)?(hz|khz|mhz|ghz|thz)\s*$`, 'i');
const FREQUENCY_SCALE: Record<string, number> = { hz: 1, khz: 1e3, mhz: 1e6, ghz: 1e9, thz: 1e12 };
const GRID = /^\s*(\d{1,9})\s*[×xX]\s*(\d{1,9})\s*$/;
const COUNT = /^\s*\d{1,15}\s*$/;

const positive = (value: number): number | null => (Number.isFinite(value) && value > 0 ? value : null);

/** A length in millimetres: "2.5 mm", "2.5 × 3 mm" (the first), "500 µm", or a number taken as mm. */
export function readLengthMm(value: unknown): number | null {
  if (typeof value === 'number') return positive(value);
  if (typeof value !== 'string') return null;
  const match = LENGTH.exec(value);
  if (!match) return null;
  const unit = (match[2] ?? 'mm').toLowerCase();
  const scale = LENGTH_SCALE[unit];
  return scale === undefined ? null : positive(Number(match[1]) * scale);
}

function hzOf(value: unknown): number | null {
  if (typeof value === 'number') return positive(value);
  if (typeof value === 'string' && new RegExp(String.raw`^\s*${NUMBER}\s*$`, 'i').test(value)) return positive(Number(value));
  return null;
}

function bandOf(text: unknown): { low: number; high: number } | null {
  if (typeof text !== 'string') return null;
  const match = BAND.exec(text);
  if (!match) return null;
  const scale = FREQUENCY_SCALE[match[3].toLowerCase()];
  const first = positive(Number(match[1]) * scale);
  const second = match[2] === undefined ? first : positive(Number(match[2]) * scale);
  if (first === null || second === null) return null;
  return { low: Math.min(first, second), high: Math.max(first, second) };
}

/** The band of a design in Hz: `Band` ("57–71 GHz", "77 GHz"), then `Frequency` ("60 GHz"), then
 * `Start (Hz)` and `Stop (Hz)`. */
export function readBandHz(summary: ItemSummary): { low: number; high: number } | null {
  if (!summary || typeof summary !== 'object') return null;
  const band = bandOf(summary.Band) ?? bandOf(summary.Frequency);
  if (band) return band;
  const start = hzOf(summary['Start (Hz)']);
  const stop = hzOf(summary['Stop (Hz)']);
  if (start !== null && stop !== null) return { low: Math.min(start, stop), high: Math.max(start, stop) };
  const one = start ?? stop;
  return one === null ? null : { low: one, high: one };
}

/** Rows and columns from "16 × 24" or "16 x 24"; both at least 1. */
export function readGrid(value: unknown): { rows: number; cols: number } | null {
  if (typeof value !== 'string') return null;
  const match = GRID.exec(value);
  if (!match) return null;
  const rows = Number(match[1]);
  const cols = Number(match[2]);
  return rows >= 1 && cols >= 1 ? { rows, cols } : null;
}

/** A finite non-negative integer count (a number, or a string of digits), else null. */
export function readCount(value: unknown): number | null {
  if (typeof value === 'number') return Number.isSafeInteger(value) && value >= 0 ? value : null;
  if (typeof value === 'string' && COUNT.test(value)) {
    const count = Number(value);
    return Number.isSafeInteger(count) ? count : null;
  }
  return null;
}

// ---------------------------------------------------------------- drawings (copy of preview/model.ts)

export type PreviewRole = 'frame' | 'fill' | 'stroke' | 'accent' | 'muted';
export type PreviewShape =
  | { type: 'rect'; x: number; y: number; w: number; h: number; rx?: number; role: PreviewRole }
  | { type: 'circle'; cx: number; cy: number; r: number; role: PreviewRole }
  | { type: 'line'; x1: number; y1: number; x2: number; y2: number; role: PreviewRole }
  | { type: 'polyline' | 'polygon'; points: readonly [number, number][]; role: PreviewRole };
export type PreviewScene = { width: 160; height: 120; shapes: PreviewShape[] };

const W = 160;
const H = 120;
const MAX_SHAPES = 600;
/** Largest grid drawn for a metasurface panel, per side. */
const MAX_GRID = 24;

/** Sum of the id's character codes; used only to vary drawings between neighbouring cards. */
export function previewSeed(id: string): number {
  let total = 0;
  for (let index = 0; index < id.length; index += 1) total += id.charCodeAt(index);
  return total;
}

type Vary = { dx: number; dy: number; quarter: number; motif(count: number): number };

/** Small offsets (at most 4 units), a quarter turn and a motif choice, all from the seed. */
function vary(seed: number): Vary {
  const s = Number.isSafeInteger(seed) && seed >= 0 ? seed : 0;
  return {
    dx: (s % 9) - 4,
    dy: (Math.floor(s / 9) % 9) - 4,
    quarter: Math.floor(s / 81) % 4,
    motif: count => Math.floor(s / 7) % count,
  };
}

const clamp = (value: number, low: number, high: number) => Math.min(high, Math.max(low, value));

/** A fact inside its plausible range, else null (so absent, garbage and huge facts draw the same default). */
function within(value: number | null, low: number, high: number): number | null {
  return value !== null && Number.isFinite(value) && value >= low && value <= high ? value : null;
}

type P = [number, number];
const rect = (x: number, y: number, w: number, h: number, role: PreviewRole, rx?: number): PreviewShape =>
  rx === undefined ? { type: 'rect', x, y, w, h, role } : { type: 'rect', x, y, w, h, rx, role };
const circle = (cx: number, cy: number, r: number, role: PreviewRole): PreviewShape => ({ type: 'circle', cx, cy, r, role });
const line = (x1: number, y1: number, x2: number, y2: number, role: PreviewRole): PreviewShape => ({ type: 'line', x1, y1, x2, y2, role });
const polyline = (points: P[], role: PreviewRole): PreviewShape => ({ type: 'polyline', points, role });
const polygon = (points: P[], role: PreviewRole): PreviewShape => ({ type: 'polygon', points, role });
const shift = (points: P[], dx: number, dy: number): P[] => points.map(([x, y]) => [x + dx, y + dy]);

/** Frequency on a log axis from 10^lowExp to 10^highExp Hz mapped onto x = 12..148. */
function logX(hz: number, lowExp: number, highExp: number): number {
  return clamp(12 + ((Math.log10(hz) - lowExp) / (highExp - lowExp)) * 136, 12, 148);
}

/** Points on a circle from `start` to `end` (radians). */
function arc(cx: number, cy: number, r: number, start: number, end: number, steps: number): P[] {
  return Array.from({ length: steps + 1 }, (_, index) => {
    const angle = start + ((end - start) * index) / steps;
    return [cx + r * Math.cos(angle), cy + r * Math.sin(angle)] as P;
  });
}

function unitCell(summary: ItemSummary, v: Vary): PreviewShape[] {
  const period = within(readLengthMm(summary.Period), 1e-3, 1000);
  const side = period === null ? 72 : clamp(64 + 20 * Math.log10(period), 40, 96);
  const cx = 80 + v.dx;
  const cy = 56 + v.dy;
  const shapes: PreviewShape[] = [rect(cx - side / 2, cy - side / 2, side, side, 'muted', 3)];
  const parts = within(readCount(summary.Parts), 0, 100_000);
  const rings = parts === null ? 1 : clamp(parts, 1, 3);
  const motif = v.motif(3);
  for (let k = 0; k < rings; k += 1) {
    const r = side * (0.38 - k * 0.11);
    if (motif === 0) shapes.push(circle(cx, cy, r, 'stroke'));
    else if (motif === 1) shapes.push(rect(cx - r, cy - r, 2 * r, 2 * r, 'stroke', 2));
    else {
      // A split ring; the gap turns by the seed's quarter and alternates between nested rings.
      const gap = ((v.quarter + 2 * k) % 4) * (Math.PI / 2);
      shapes.push(polyline(arc(cx, cy, r, gap + 0.35, gap + 2 * Math.PI - 0.35, 24), 'stroke'));
    }
  }
  const band = readBandHz(summary);
  if (band && within(band.low, 1e6, 1e15) !== null && within(band.high, 1e6, 1e15) !== null) {
    const x0 = logX(band.low, 9, 12);
    const x1 = Math.max(logX(band.high, 9, 12), x0 + 3);
    shapes.push(rect(x0, 112, x1 - x0, 3, 'accent', 1.5));
  }
  return shapes;
}

function metasurface(summary: ItemSummary, v: Vary): PreviewShape[] {
  const grid = readGrid(summary.Panel);
  const valid = grid && grid.rows <= 100_000 && grid.cols <= 100_000 ? grid : null;
  const rows = Math.min(valid?.rows ?? 8, MAX_GRID);
  const cols = Math.min(valid?.cols ?? 8, MAX_GRID);
  const cell = Math.min(112 / cols, 80 / rows);
  const gw = cell * cols;
  const gh = cell * rows;
  const x0 = 80 - gw / 2 + v.dx;
  const y0 = 50 - gh / 2 + v.dy;
  const gap = cell * 0.14;
  const shapes: PreviewShape[] = [rect(x0 - 2, y0 - 2, gw + 4, gh + 4, 'frame', 2)];
  for (let row = 0; row < rows; row += 1) {
    for (let col = 0; col < cols; col += 1) shapes.push(rect(x0 + col * cell + gap / 2, y0 + row * cell + gap / 2, cell - gap, cell - gap, 'fill'));
  }
  const environment = typeof summary.Environment === 'string' ? summary.Environment.toLowerCase() : '';
  if (/indoor|room|office|hall|corridor/.test(environment)) {
    shapes.push(polyline([[20, 116], [20, 102], [80, 96], [140, 102], [140, 116]], 'frame'));
  } else if (/outdoor|street|urban|city|campus/.test(environment)) {
    const skyline: P[] = [[12, 116]];
    for (let block = 0; block < 9; block += 1) {
      const height = 100 + ((block * 5 + v.quarter * 3) % 12);
      skyline.push([12 + block * 15, height], [12 + (block + 1) * 15, height]);
    }
    skyline.push([147, 116]);
    shapes.push(polyline(skyline, 'frame'));
  }
  const objects = within(readCount(summary.Objects), 0, 100_000);
  for (let index = 0; index < Math.min(objects ?? 0, 8); index += 1) shapes.push(circle(30 + index * 14, 109, 2.5, 'accent'));
  return shapes;
}

function filter(summary: ItemSummary, v: Vary): PreviewShape[] {
  const band = readBandHz({ 'Start (Hz)': summary['Start (Hz)'], 'Stop (Hz)': summary['Stop (Hz)'] });
  let x0 = 64;
  let x1 = 96;
  if (band && within(band.low, 1e3, 1e15) !== null && within(band.high, 1e3, 1e15) !== null) {
    x0 = logX(band.low, 8, 12);
    x1 = logX(band.high, 8, 12);
  }
  if (x1 - x0 < 4) {
    const mid = clamp((x0 + x1) / 2, 22, 138);
    x0 = mid - 2;
    x1 = mid + 2;
  }
  const edge: P[] = [[x0 - 8, 84], [x0, 30], [x1, 30], [x1 + 8, 84]];
  const shapes: PreviewShape[] = [line(12, 84, 148, 84, 'frame'), polygon(edge, 'fill'), polyline(edge, 'accent')];
  const paths = within(readCount(summary.Paths), 0, 100_000);
  const lanes = paths === null ? 1 : clamp(paths, 1, 4);
  const resonators = within(readCount(summary.Resonators), 0, 100_000);
  const perLane = resonators === null ? 3 : clamp(Math.round(resonators / lanes), 1, 8);
  for (let lane = 0; lane < lanes; lane += 1) {
    const y = 94 + ((lane + 0.5) * 20) / lanes;
    shapes.push(line(20 + v.dx, y, 140 + v.dx, y, 'stroke'));
    for (let dot = 0; dot < perLane; dot += 1) shapes.push(circle(28 + v.dx + ((dot + 0.5) * 104) / perLane, y, 2.2, 'accent'));
  }
  return shapes;
}

function antenna(v: Vary): PreviewShape[] {
  const { dx, dy } = v;
  const shapes: PreviewShape[] = [rect(24 + dx, 18 + dy, 112, 86, 'muted', 4), rect(52 + dx, 32 + dy, 56, 44, 'fill', 2)];
  const motif = v.motif(3);
  if (motif === 0) {
    // Inset feed: the line runs into a notch of the patch.
    shapes.push(line(80 + dx, 104 + dy, 80 + dx, 62 + dy, 'accent'), polyline(shift([[74, 76], [74, 60], [86, 60], [86, 76]], dx, dy), 'stroke'));
  } else if (motif === 1) {
    shapes.push(line(80 + dx, 104 + dy, 80 + dx, 76 + dy, 'accent'));
  } else {
    shapes.push(line(80 + dx, 104 + dy, 80 + dx, 76 + dy, 'accent'), rect(66 + dx, 50 + dy, 28, 6, 'stroke', 1));
  }
  shapes.push(polyline(arc(80 + dx, 32 + dy, 10, Math.PI * 1.2, Math.PI * 1.8, 8), 'stroke'));
  return shapes;
}

function rfic(summary: ItemSummary, v: Vary): PreviewShape[] {
  const { dx, dy } = v;
  const x = 40 + dx;
  const y = 20 + dy;
  const shapes: PreviewShape[] = [rect(x, y, 80, 80, 'muted', 3)];
  const ports = within(readCount(summary.Ports ?? summary['Port count']), 0, 100_000);
  const pins = ports === null ? 12 : clamp(ports, 4, 32);
  const perSide = Math.ceil(pins / 4);
  for (let pin = 0; pin < pins; pin += 1) {
    const side = pin % 4;
    const at = ((Math.floor(pin / 4) + 1) * 80) / (perSide + 1);
    if (side === 0) shapes.push(rect(x + at - 2, y - 6, 4, 6, 'accent'));
    else if (side === 1) shapes.push(rect(x + 80, y + at - 2, 6, 4, 'accent'));
    else if (side === 2) shapes.push(rect(x + 80 - at - 2, y + 80, 4, 6, 'accent'));
    else shapes.push(rect(x - 6, y + 80 - at - 2, 6, 4, 'accent'));
  }
  const components = within(readCount(summary.Components), 0, 100_000);
  const blocks = components === null ? 4 : clamp(components, 1, 6);
  const slots: P[] = [[50, 32], [94, 66], [72, 32], [50, 66], [94, 32], [72, 66]];
  const placed = slots.slice(0, blocks).map(([bx, by]) => [bx + dx, by + dy] as P);
  for (const [bx, by] of placed) shapes.push(rect(bx, by, 16, 20, 'fill', 1.5));
  const nets = within(readCount(summary.Nets), 0, 100_000);
  const routes = blocks < 2 ? 0 : Math.min(nets === null ? 3 : nets, 6, blocks);
  for (let route = 0; route < routes; route += 1) {
    const [ax, ay] = placed[route % blocks];
    const [bx, by] = placed[(route + 1) % blocks];
    const mid = (ax + 16 + bx) / 2;
    shapes.push(polyline([[ax + 16, ay + 6 + route], [mid, ay + 6 + route], [mid, by + 14 - route], [bx, by + 14 - route]], 'stroke'));
  }
  return shapes;
}

function lens(v: Vary): PreviewShape[] {
  const zones = 3 + v.motif(3);
  const step = 56 / zones;
  const left: P[] = [[24, 100]];
  for (let zone = 0; zone < zones; zone += 1) {
    const top = 100 - (16 + zone * 14);
    left.push([24 + zone * step, top], [24 + (zone + 1) * step, top]);
  }
  const right = left.slice(1).reverse().map(([px, py]) => [160 - px, py] as P);
  const profile = shift([...left, ...right, [136, 100]], v.dx, v.dy);
  const focus: P = [80 + v.dx, 8];
  return [
    line(16, 104 + v.dy, 144, 104 + v.dy, 'frame'),
    polygon(profile, 'fill'),
    polyline(profile, 'stroke'),
    line(40 + v.dx, 40, focus[0], focus[1], 'accent'),
    line(80 + v.dx, 24, focus[0], focus[1], 'accent'),
    line(120 + v.dx, 40, focus[0], focus[1], 'accent'),
  ];
}

function aedt(payloadBytes: number | undefined, v: Vary): PreviewShape[] {
  const bytes = within(typeof payloadBytes === 'number' ? payloadBytes : null, 1, 1e12);
  const s = bytes === null ? 34 : clamp(24 + 5 * Math.log2(bytes / 1024), 24, 44);
  const c = 80 + v.dx;
  const cy = 62 + v.dy;
  const k = 0.87 * s;
  const top: P[] = [[c, cy - s], [c + k, cy - s / 2], [c, cy], [c - k, cy - s / 2]];
  return [
    polygon(top, 'fill'),
    polygon([[c - k, cy - s / 2], [c, cy], [c, cy + s], [c - k, cy + s / 2]], 'muted'),
    polygon([[c, cy], [c + k, cy - s / 2], [c + k, cy + s / 2], [c, cy + s]], 'muted'),
    line(c - k / 2, cy - (3 * s) / 4, c + k / 2, cy - s / 4, 'stroke'),
    line(c + k / 2, cy - (3 * s) / 4, c - k / 2, cy - s / 4, 'stroke'),
  ];
}

function touchstone(summary: ItemSummary, v: Vary): PreviewShape[] {
  const { dx, dy } = v;
  const ports = within(readCount(summary.Ports), 1, 100_000);
  const n = ports === null ? 2 : clamp(ports, 1, 16);
  const bx = 56 + dx;
  const by = 20 + dy;
  const shapes: PreviewShape[] = [rect(bx, by, 48, 52, 'muted', 3)];
  const leftCount = Math.ceil(n / 2);
  const rightCount = n - leftCount;
  for (let index = 0; index < leftCount; index += 1) {
    const py = by + ((index + 1) * 52) / (leftCount + 1);
    shapes.push(line(bx, py, bx - 12, py, 'stroke'), circle(bx - 14, py, 2.2, 'accent'));
  }
  for (let index = 0; index < rightCount; index += 1) {
    const py = by + ((index + 1) * 52) / (rightCount + 1);
    shapes.push(line(bx + 48, py, bx + 60, py, 'stroke'), circle(bx + 62, py, 2.2, 'accent'));
  }
  const points = within(readCount(summary['Frequency points']), 2, 10_000_000);
  const m = points === null ? 32 : clamp(points, 8, 48);
  const centre = 0.5 + dx / 40;
  const trace: P[] = Array.from({ length: m }, (_, index) => {
    const t = index / (m - 1);
    return [16 + t * 128, 90 + 20 * Math.exp(-(((t - centre) / 0.1) ** 2))] as P;
  });
  shapes.push(line(16, 114, 144, 114, 'frame'), polyline(trace, 'accent'));
  return shapes;
}

function board(summary: ItemSummary, v: Vary): PreviewShape[] {
  const layers = within(readCount(summary['Gerber layers']), 1, 10_000);
  const count = layers === null ? 2 : clamp(layers, 1, 8);
  const x = 24 + v.dx;
  const y = 32 + v.dy;
  const shapes: PreviewShape[] = [];
  for (let layer = count - 1; layer >= 1; layer -= 1) shapes.push(rect(x + layer * 3, y - layer * 3, 104, 70, 'muted', 3));
  shapes.push(rect(x, y, 104, 70, 'muted', 3));
  const motif = v.motif(3);
  const traces: P[][] = motif === 0
    ? [[[12, 14], [40, 14], [52, 26], [90, 26]], [[12, 40], [60, 40], [72, 52], [92, 52]], [[30, 58], [30, 48]]]
    : motif === 1
      ? [[[14, 56], [14, 30], [26, 18], [88, 18]], [[34, 56], [34, 40], [92, 40]], [[56, 58], [80, 58]]]
      : [[[12, 20], [92, 20]], [[12, 34], [44, 34], [56, 46], [92, 46]], [[20, 58], [70, 58], [78, 50]]];
  for (const trace of traces) shapes.push(polyline(shift(trace, x, y), 'accent'));
  const drills = within(readCount(summary['Drill files']), 0, 10_000);
  const holes = drills === null ? 2 : clamp(drills * 2, 0, 8);
  const spots: P[] = [[6, 6], [98, 64], [98, 6], [6, 64], [50, 64], [50, 6], [6, 35], [98, 35]];
  for (const [hx, hy] of spots.slice(0, holes)) shapes.push(circle(x + hx, y + hy, 2.5, 'frame'));
  return shapes;
}

function gdsii(v: Vary): PreviewShape[] {
  const motif = v.motif(2);
  const a: P[] = motif === 0 ? [[30, 24], [96, 24], [96, 52], [62, 52], [62, 96], [30, 96]] : [[30, 30], [110, 30], [110, 58], [30, 58]];
  const b: P[] = motif === 0 ? [[72, 40], [132, 40], [132, 100], [72, 100]] : [[50, 46], [80, 46], [80, 104], [50, 104]];
  const c: P[] = [[86, 60], [118, 60], [118, 72], [98, 72], [98, 92], [86, 92]];
  return [polygon(shift(a, v.dx, v.dy), 'muted'), polygon(shift(b, v.dx, v.dy), 'fill'), polygon(shift(c, v.dx, v.dy), 'accent')];
}

function solid(kind: string, v: Vary): PreviewShape[] {
  const { dx, dy } = v;
  const motif = v.motif(3);
  const depth: P = [22, -18];
  const front: P[] = motif === 0
    ? [[44, 44], [100, 44], [100, 100], [44, 100]]
    : motif === 1 ? [[44, 100], [72, 44], [100, 100]] : [[40, 100], [104, 100], [72, 36]];
  const f = shift(front, dx, dy);
  const shapes: PreviewShape[] = [polygon(f, 'fill')];
  if (motif === 2) {
    // A pyramid: one apex, so the back edges meet at it.
    const apex = f[2];
    const back: P = [f[0][0] + depth[0], f[0][1] + depth[1]];
    const backRight: P = [f[1][0] + depth[0], f[1][1] + depth[1]];
    shapes.push(polyline([f[0], back, backRight, f[1]], 'stroke'), line(back[0], back[1], apex[0], apex[1], 'stroke'), line(backRight[0], backRight[1], apex[0], apex[1], 'stroke'));
  } else {
    const back = f.map(([px, py]) => [px + depth[0], py + depth[1]] as P);
    shapes.push(polygon(back, 'frame'));
    for (let index = 0; index < f.length; index += 1) shapes.push(line(f[index][0], f[index][1], back[index][0], back[index][1], 'stroke'));
  }
  if (kind === 'foreign-stl') shapes.push(line(f[0][0], f[0][1], f[1][0], f[1][1] - (motif === 0 ? 56 : 0), 'stroke'));
  else if (kind === 'foreign-3mf') shapes.push(circle(f[0][0] + 8, f[0][1] - 8, 3, 'accent'));
  return shapes;
}

function dxf(v: Vary): PreviewShape[] {
  const { dx, dy } = v;
  const outline = shift([[30, 30], [116, 30], [130, 44], [130, 92], [30, 92], [30, 30]], dx, dy);
  return [
    polyline(outline, 'stroke'),
    circle(62 + dx, 61 + dy, 13, 'stroke'),
    circle(104 + dx, 66 + dy, 7, 'stroke'),
    line(62 + dx, 40 + dy, 62 + dx, 82 + dy, 'accent'),
    line(42 + dx, 61 + dy, 82 + dx, 61 + dy, 'accent'),
    line(30 + dx, 104 + dy, 130 + dx, 104 + dy, 'frame'),
    line(30 + dx, 100 + dy, 30 + dx, 108 + dy, 'frame'),
    line(130 + dx, 100 + dy, 130 + dx, 108 + dy, 'frame'),
  ];
}

function spice(v: Vary): PreviewShape[] {
  const top = 30 + v.dy;
  const bottom = 92 + v.dy;
  const shapes: PreviewShape[] = [line(20, top, 140, top, 'stroke'), line(20, bottom, 140, bottom, 'stroke')];
  const order = [0, 1, 2].map(index => (index + v.motif(3)) % 3);
  order.forEach((part, slot) => {
    const x = 44 + slot * 36 + v.dx;
    shapes.push(line(x, top, x, top + 14, 'stroke'), line(x, bottom - 14, x, bottom, 'stroke'));
    if (part === 0) {
      const zig: P[] = [[x, top + 14]];
      for (let step = 0; step < 6; step += 1) zig.push([x + (step % 2 === 0 ? 6 : -6), top + 18 + step * 5]);
      zig.push([x, bottom - 14]);
      shapes.push(polyline(zig, 'accent'));
    } else if (part === 1) {
      shapes.push(line(x, top + 14, x, top + 28, 'accent'), line(x - 9, top + 28, x + 9, top + 28, 'accent'),
        line(x - 9, top + 34, x + 9, top + 34, 'accent'), line(x, top + 34, x, bottom - 14, 'accent'));
    } else {
      const coil: P[] = [];
      for (let turn = 0; turn < 4; turn += 1) coil.push(...arc(x, top + 19 + turn * 8, 4, -Math.PI / 2, Math.PI / 2, 6));
      shapes.push(polyline([[x, top + 14], ...coil, [x, bottom - 14]], 'accent'));
    }
    shapes.push(circle(x, top, 2, 'fill'), circle(x, bottom, 2, 'fill'));
  });
  return shapes;
}

function pattern(v: Vary): PreviewShape[] {
  const cx = 80 + v.dx;
  const cy = 60 + v.dy;
  const heading = v.quarter * (Math.PI / 2);
  const lobe: P[] = Array.from({ length: 48 }, (_, index) => {
    const angle = (index / 48) * 2 * Math.PI;
    const r = 44 * (0.18 + 0.82 * ((1 + Math.cos(angle - heading)) / 2) ** 3);
    return [cx + r * Math.cos(angle), cy + r * Math.sin(angle)] as P;
  });
  return [
    circle(cx, cy, 16, 'frame'), circle(cx, cy, 32, 'frame'), circle(cx, cy, 48, 'frame'),
    line(cx - 48, cy, cx + 48, cy, 'frame'), line(cx, cy - 48, cx, cy + 48, 'frame'),
    polygon(lobe, 'fill'), polyline([...lobe, lobe[0]], 'accent'),
  ];
}

function sheets(v: Vary): PreviewShape[] {
  const { dx, dy } = v;
  return [
    rect(66 + dx, 22 + dy, 44, 58, 'frame', 3),
    rect(56 + dx, 32 + dy, 44, 58, 'muted', 3),
    line(64 + dx, 50 + dy, 90 + dx, 50 + dy, 'stroke'),
    line(64 + dx, 60 + dy, 90 + dx, 60 + dy, 'stroke'),
    line(64 + dx, 70 + dy, 80 + dx, 70 + dy, 'stroke'),
  ];
}

function draw(kind: string, summary: ItemSummary, v: Vary, payloadBytes: number | undefined): PreviewShape[] {
  switch (kind) {
    case 'unit-cell': return unitCell(summary, v);
    case 'metasurface-scene': return metasurface(summary, v);
    case 'filter-draft': return filter(summary, v);
    case 'antenna-project': return antenna(v);
    case 'rfic-project': return rfic(summary, v);
    case 'lens-draft':
    case 'lens-form': return lens(v);
    case 'aedt-project': return aedt(payloadBytes, v);
    case 'foreign-touchstone': return touchstone(summary, v);
    case 'foreign-kicad':
    case 'foreign-gerber': return board(summary, v);
    case 'foreign-gdsii': return gdsii(v);
    case 'foreign-step':
    case 'foreign-stl':
    case 'foreign-3mf': return solid(kind, v);
    case 'foreign-dxf': return dxf(v);
    case 'foreign-spice': return spice(v);
    case 'foreign-csv-pattern': return pattern(v);
    default: return sheets(v);
  }
}

const round = (value: number) => Math.round(value * 100) / 100;
/** A coordinate inside [low, high]; anything not finite becomes `low`. */
const fit = (value: number, low: number, high: number) => round(Number.isFinite(value) ? clamp(value, low, high) : low);

/** Every coordinate finite and inside the frame. */
function settle(shape: PreviewShape): PreviewShape | null {
  switch (shape.type) {
    case 'rect': {
      const x = fit(shape.x, 0, W);
      const y = fit(shape.y, 0, H);
      const w = fit(shape.w, 0, W - x);
      const h = fit(shape.h, 0, H - y);
      return shape.rx === undefined ? { type: 'rect', x, y, w, h, role: shape.role } : { type: 'rect', x, y, w, h, rx: fit(shape.rx, 0, Math.min(w, h) / 2), role: shape.role };
    }
    case 'circle': {
      const cx = fit(shape.cx, 0, W);
      const cy = fit(shape.cy, 0, H);
      return { type: 'circle', cx, cy, r: fit(shape.r, 0, Math.min(cx, W - cx, cy, H - cy)), role: shape.role };
    }
    case 'line':
      return { type: 'line', x1: fit(shape.x1, 0, W), y1: fit(shape.y1, 0, H), x2: fit(shape.x2, 0, W), y2: fit(shape.y2, 0, H), role: shape.role };
    default: {
      const points = shape.points.map(([px, py]) => [fit(px, 0, W), fit(py, 0, H)] as P);
      return points.length >= 2 ? { type: shape.type, points, role: shape.role } : null;
    }
  }
}

/** The preview drawing of an item from its kind and summary facts; `seed` (see previewSeed) varies it slightly. */
export function previewModel(kind: string, summary: ItemSummary, seed: number, payloadBytes?: number): PreviewScene {
  const facts: ItemSummary = summary && typeof summary === 'object' && !Array.isArray(summary) ? summary : {};
  const shapes = draw(typeof kind === 'string' ? kind : '', facts, vary(seed), payloadBytes)
    .map(settle)
    .filter((shape): shape is PreviewShape => shape !== null)
    .slice(0, MAX_SHAPES);
  return { width: W, height: H, shapes };
}

// ---------------------------------------------------------------- the glyph at 800 x 600

/** The G0 drawing of an item as a 800 x 600 scene. Never throws for any summary. */
export function glyphScene(kind: string, summary: ItemSummary, id: string, payloadBytes: number): ThumbScene {
  return previewToThumbScene(previewModel(kind, summary, previewSeed(typeof id === 'string' ? id : ''), payloadBytes));
}
