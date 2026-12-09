// Fixtures of the thumbnail tests (lane mcwthumb): minimal framed PNG and WebP builders (PNG CRC fields
// are left zero; the Worker never reads them), hostile variants, and one upload fixture per kind and
// foreign format. The Studio-kind constants are copied from tests/toml-kinds.test.ts and the foreign
// samples from tests/foreign-kinds.test.ts (neither file exports anything).

import { DEFAULT_LENS_FORM } from '../../../../demos/metaRayBan_antenna/site/lib/lens-closed-form/spec.ts';
import { encodeDesign } from '../../../../demos/metaRayBan_antenna/site/lib/toml-codec.ts';

const encoder = new TextEncoder();
export const text = (value: string): Uint8Array<ArrayBuffer> => encoder.encode(value) as Uint8Array<ArrayBuffer>;
export const toml = (value: Record<string, unknown>): Uint8Array<ArrayBuffer> =>
  encoder.encode(encodeDesign(value, { schema: String(value.schema) })) as Uint8Array<ArrayBuffer>;

// ---------------------------------------------------------------- Studio kinds (copied from toml-kinds.test.ts)

export const FILTER_DRAFT = {"schema": "metahz.filter-studio.draft/1", "spec": {"schema": "metaclaw.filter-studio.spec/1", "f_start_hz": 2100000000, "f_stop_hz": 2800000000, "points": 176, "z0_ohm": 50, "substrate": {"id": "ro4350b-0.508", "er": 3.66, "h_mm": 0.508, "tan_d": 0.0037, "t_um": 35, "sigma_s_per_m": 58000000}, "topology": {"kind": "parallel_paths", "paths": 3, "resonators_per_path": [2, 2, 2], "cross_couplings": [], "divider": {"mode": "free", "split_percent": null}, "phase": {"mode": "free", "deg": null}, "min_path_power_fraction": 0.1}, "mask": {"passbands": [{"start_hz": 2400000000, "stop_hz": 2483500000, "min_s21_db": -3.25, "max_s11_db": -12, "max_dissipated_fraction": 0.48}], "stopbands": [{"start_hz": 2100000000, "stop_hz": 2280000000, "max_s21_db": -25}, {"start_hz": 2635000000, "stop_hz": 2800000000, "max_s21_db": -25}]}, "robustness": {"mode": "worst_case", "corners": [{"er_delta": -0.05, "h_fraction": 0, "etch_mm": 0}, {"er_delta": 0.05, "h_fraction": 0, "etch_mm": 0}, {"er_delta": 0, "h_fraction": -0.05, "etch_mm": 0}, {"er_delta": 0, "h_fraction": 0.05, "etch_mm": 0}, {"er_delta": 0, "h_fraction": 0, "etch_mm": 0.013}, {"er_delta": 0, "h_fraction": 0, "etch_mm": -0.013}, {"er_delta": -0.05, "h_fraction": -0.05, "etch_mm": -0.013}, {"er_delta": -0.05, "h_fraction": -0.05, "etch_mm": 0.013}, {"er_delta": -0.05, "h_fraction": 0.05, "etch_mm": -0.013}, {"er_delta": -0.05, "h_fraction": 0.05, "etch_mm": 0.013}, {"er_delta": 0.05, "h_fraction": -0.05, "etch_mm": -0.013}, {"er_delta": 0.05, "h_fraction": -0.05, "etch_mm": 0.013}, {"er_delta": 0.05, "h_fraction": 0.05, "etch_mm": -0.013}, {"er_delta": 0.05, "h_fraction": 0.05, "etch_mm": 0.013}]}}, "search": {"population": 64, "generations": 1500, "max_seconds": 150, "seed": 1, "include_controls": true}} as Record<string, unknown>;
export const METAMATERIAL = {"schema": "metahz.antenna-project/1", "name": "Compact Metamaterial Antenna · 5 mm", "preset": "metamaterial-antenna", "draft": {"schema": "metaclaw.surface3d-draft/4", "name": "Compact Metamaterial Antenna · 5 mm", "revision": 0, "tile_ids": ["front:4:1", "front:5:1"], "support": {"kind": "hollow", "wall_thickness_mm": 1}, "feed_profile": "finite_strip_v1"}, "history": {"schema": "metahz.surface3d-edit-history/1", "project_id": "metamaterial-antenna", "current_version": "ca713818-1858-42fc-ac89-11a35850de31", "versions": [{"id": "ca713818-1858-42fc-ac89-11a35850de31", "parent_id": null, "restored_from": null, "created_at": "2026-12-03T10:35:33.737Z", "origin": "initial", "summary": "Initial working draft", "changed_ids": [], "request": null, "draft": {"schema": "metaclaw.surface3d-draft/4", "name": "Compact Metamaterial Antenna · 5 mm", "revision": 0, "tile_ids": ["front:4:1", "front:5:1"], "support": {"kind": "hollow", "wall_thickness_mm": 1}, "feed_profile": "finite_strip_v1"}}]}} as Record<string, unknown>;
export const RFIC_PROJECT = {"schema": "metahz.rfic-project/1", "id": "rfic_fixture", "name": "RC low-pass", "revision": 0, "nets": [{"id": "0", "name": "Ground", "initial_v": 0}, {"id": "input", "name": "Input", "initial_v": 0}, {"id": "output", "name": "Output", "initial_v": 0}], "components": [{"id": "V1", "name": "V1", "kind": "voltage_source", "terminals": {"p": "input", "n": "0"}, "parameters": {"dc_v": 0, "ac_peak_v": 1, "phase_deg": 0, "tone_index": 0}, "placement": {"x_mm": -4, "y_mm": 0, "rotation_deg": 0}, "model": null}, {"id": "R1", "name": "R1", "kind": "resistor", "terminals": {"p": "input", "n": "output"}, "parameters": {"ohms": 1000}, "placement": {"x_mm": 0, "y_mm": 0, "rotation_deg": 0}, "model": null}, {"id": "C1", "name": "C1", "kind": "capacitor", "terminals": {"p": "output", "n": "0"}, "parameters": {"farads": 1e-12}, "placement": {"x_mm": 4, "y_mm": 0, "rotation_deg": 90}, "model": null}], "ports": [{"id": "P1", "name": "Output probe", "positive": "output", "negative": "0", "reference_ohms": 50}], "analysis": {"kind": "ac", "frequencies_hz": [1000000, 10000000, 100000000, 1000000000], "fundamentals_hz": [10000000], "orders": [7], "oversample": 4}} as Record<string, unknown>;

export const SCENE = {
  schema: 'metahz.metasurface-scene/1',
  name: 'Shared geometry',
  environment: 'empty',
  frequencyHz: 3.5e9,
  tx: { positionM: [-1, 0, 1], powerDbm: 20 },
  rx: { positionM: [1, 0, 1] },
  surface: {
    positionM: [0, 2, 1], yawDeg: 1.123456789012345, tiltDeg: 0, mode: 'reflect',
    rows: 6, cols: 8, pitch: { kind: 'fraction', divisor: 2 },
    cell: { kind: 'custom', phasesDeg: [0.012345678912345, 179.9] },
  },
  objects: [{ id: 'wall-1', name: 'QA wall', kind: 'wall', centerM: [2, 4, 1], sizeM: [4, 0.15, 2], rotationDeg: -19.123456789012345, material: 't50' }],
  extentM: [-5, -5, 5, 5],
};

export const UNIT_CELL = { schema: 'metahz.unit-cell-project/1', name: 'Test cell', cell: { period_mm: 5, layers: [{ kind: 'copper' }] } };
export const RFIC_FILE = { schema: 'metahz.rfic-project-file/2', saved_at_utc: '2026-12-03T10:00:00.000Z', project: RFIC_PROJECT };
export const LENS_FILE = { schema: 'metahz.lens-closed-form/1', ...DEFAULT_LENS_FORM };
export const RAYBAN = {
  schema: 'metahz.antenna-project/1', name: 'Temple', preset: 'metarayban',
  draft: {
    schema: 'metaclaw.antenna-studio/1', id: 'studio-design', revision: 0, name: 'Temple',
    asset: {
      preset: 'metarayban', model_url: '/models/rayban_meta.glb', scale_mm_per_unit: 3.175,
      material: { epsilon_r: 3, loss_tangent: 0.01, wall_mm: 1, assumed: true },
    },
    placement: null, board: null, feed: null,
    grid: { pitch_mm: 0.6, min_feature_mm: 0.1524, keepouts: [] },
    bands: [{ id: 'wifi24', start_ghz: 2.4, stop_ghz: 2.5, samples: 11, target_db: -10 }],
    search: { solver: 'witwin_maxwell', method: 'genetic', population: 16, batch_size: 4, generations: 10, max_seconds: 1800, seed: 42 },
  },
};

// ---------------------------------------------------------------- PNG

export type PngChunk = { type: string; data?: Uint8Array };

function u32(value: number): number[] {
  return [(value >>> 24) & 0xff, (value >>> 16) & 0xff, (value >>> 8) & 0xff, value & 0xff];
}

/** Concatenates byte arrays and small number lists without spreading large data. */
export function concat(parts: readonly (Uint8Array | readonly number[])[]): Uint8Array<ArrayBuffer> {
  const total = parts.reduce((sum, p) => sum + p.length, 0);
  const out = new Uint8Array(new ArrayBuffer(total));
  let at = 0;
  for (const part of parts) {
    out.set(part instanceof Uint8Array ? part : Uint8Array.from(part), at);
    at += part.length;
  }
  return out;
}

/** One chunk: length, type, data, four zero bytes where the CRC goes. */
export function pngChunk(type: string, data: Uint8Array = new Uint8Array(0)): Uint8Array<ArrayBuffer> {
  return concat([u32(data.length), [...type].map((c) => c.charCodeAt(0)), data, [0, 0, 0, 0]]);
}

export function ihdr(width: number, height: number, options: { depth?: number; colourType?: number; interlace?: number; compression?: number } = {}): Uint8Array {
  return Uint8Array.from([...u32(width), ...u32(height), options.depth ?? 8, options.colourType ?? 6, options.compression ?? 0, 0, options.interlace ?? 0]);
}

/** A framed PNG: signature, IHDR, the given chunks (default one IDAT), IEND, and an optional tail. */
export function pngFile(options: {
  width?: number;
  height?: number;
  depth?: number;
  colourType?: number;
  interlace?: number;
  chunks?: PngChunk[];
  tail?: Uint8Array;
  noIend?: boolean;
} = {}): Uint8Array<ArrayBuffer> {
  const parts: (Uint8Array | number[])[] = [[0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]];
  parts.push(pngChunk('IHDR', ihdr(options.width ?? 64, options.height ?? 48, options)));
  const chunks = options.chunks ?? [{ type: 'IDAT', data: Uint8Array.from([0x78, 0x9c, 0x03, 0x00]) }];
  for (const chunk of chunks) parts.push(pngChunk(chunk.type, chunk.data));
  if (!options.noIend) parts.push(pngChunk('IEND'));
  if (options.tail) parts.push(options.tail);
  return concat(parts);
}

export const IDAT: PngChunk = { type: 'IDAT', data: Uint8Array.from([0x78, 0x9c, 0x03, 0x00]) };

// ---------------------------------------------------------------- WebP

function le32(value: number): number[] {
  return [value & 0xff, (value >>> 8) & 0xff, (value >>> 16) & 0xff, (value >>> 24) & 0xff];
}

/** A RIFF chunk with its pad byte when the size is odd (unless `noPad`). */
export function riffChunk(type: string, data: Uint8Array, noPad = false): Uint8Array<ArrayBuffer> {
  const pad = data.length % 2 === 1 && !noPad ? [0] : [];
  return concat([[...type].map((c) => c.charCodeAt(0)), le32(data.length), data, pad]);
}

export function webpFile(chunks: Uint8Array | readonly Uint8Array[], sizeDelta = 0): Uint8Array<ArrayBuffer> {
  const list = chunks instanceof Uint8Array ? [chunks] : chunks;
  const body = concat([[...'WEBP'].map((c) => c.charCodeAt(0)), ...list]);
  return concat([[...'RIFF'].map((c) => c.charCodeAt(0)), le32(body.length + sizeDelta), body]);
}

/** A lossy `VP8 ` key frame header for width x height (the frame data is not decodable; never decoded). */
export function vp8Data(width: number, height: number, keyFrameBit = 0): Uint8Array {
  return Uint8Array.from([keyFrameBit, 0, 0, 0x9d, 0x01, 0x2a, width & 0xff, (width >> 8) & 0x3f, height & 0xff, (height >> 8) & 0x3f, 0, 0]);
}

/** A lossless `VP8L` header for width x height. */
export function vp8lData(width: number, height: number, alpha = false): Uint8Array {
  const bits = ((width - 1) & 0x3fff) | (((height - 1) & 0x3fff) << 14) | (alpha ? 1 << 28 : 0);
  return Uint8Array.from([0x2f, ...le32(bits >>> 0), 0, 0, 0]);
}

/** A VP8X header: flags byte and canvas size. */
export function vp8xData(width: number, height: number, flags: number): Uint8Array {
  const w = width - 1;
  const h = height - 1;
  return Uint8Array.from([flags, 0, 0, 0, w & 0xff, (w >> 8) & 0xff, (w >> 16) & 0xff, h & 0xff, (h >> 8) & 0xff, (h >> 16) & 0xff]);
}

export const webpVp8 = (width = 64, height = 48) => webpFile(riffChunk('VP8 ', vp8Data(width, height)));
export const webpVp8l = (width = 64, height = 48) => webpFile(riffChunk('VP8L', vp8lData(width, height)));
export const webpVp8xAlpha = (width = 64, height = 48) =>
  webpFile([riffChunk('VP8X', vp8xData(width, height, 0x10)), riffChunk('ALPH', Uint8Array.from([0, 1, 2])), riffChunk('VP8 ', vp8Data(width, height))]);

export const base64 = (bytes: Uint8Array): string => Buffer.from(bytes).toString('base64');

// ---------------------------------------------------------------- hostile summaries

export const HOSTILE_SUMMARY: Record<string, string | number> = (() => {
  const out: Record<string, string | number> = {
    Band: '</svg><script>alert(1)</script>',
    Period: 'javascript:x',
    Panel: 'url(http://x)',
    Parts: '‮evil‬',
    Frequency: 1e308,
    Triangles: -1,
  };
  for (let i = 0; out && Object.keys(out).length < 16; i += 1) out[`k${i}`.padEnd(40, 'x')] = 'y'.repeat(80);
  return out;
})();

export const HOSTILE_STRINGS = ['<script', 'alert(1)', 'javascript:', 'url(', 'http://x', '‮', 'evil', 'xxxxxxxx', 'yyyyyyyy'];

export const TYPICAL_SUMMARY: Record<string, string | number> = {
  Band: '57–71 GHz', Period: '2.5 mm', Panel: '16 × 24', Parts: 3, Ports: 2, Triangles: 1200, Layers: 4,
};

// ---------------------------------------------------------------- design files

/** A Touchstone 1 file with `ports` ports and `points` frequencies (a smooth resonance). */
export function touchstoneV1(ports: number, points = 201, format: 'RI' | 'MA' | 'DB' = 'DB'): string {
  const lines = [`! fixture ${ports}-port`, `# GHz S ${format} R 50`];
  for (let i = 0; i < points; i += 1) {
    const f = 1 + (i * 2) / Math.max(1, points - 1);
    const detune = (f - 2) / 0.12;
    const s11 = -1 - 24 / (1 + detune * detune);
    const s21 = -30 + 29 / (1 + detune * detune);
    const values: number[] = [];
    for (let row = 1; row <= ports; row += 1) {
      for (let col = 1; col <= ports; col += 1) {
        const db = row === col ? s11 - row : col === 1 || row === 1 ? s21 - 3 * (Math.max(row, col) - 2) : -40;
        const mag = 10 ** (db / 20);
        if (format === 'DB') values.push(db, 10 * row);
        else if (format === 'MA') values.push(mag, 10 * row);
        else values.push(mag * Math.cos(0.3 * row), mag * Math.sin(0.3 * row));
      }
    }
    if (ports === 2) {
      // Touchstone 1 two-port order: S11 S21 S12 S22.
      const [a, b, c, d, e, g, h, k] = values;
      lines.push([f, a, b, e, g, c, d, h, k].map((v) => Number(v.toFixed(5))).join(' '));
    } else {
      const record = [f, ...values].map((v) => Number(v.toFixed(5)));
      lines.push(record.slice(0, 9).join(' '));
      for (let at = 9; at < record.length; at += 8) lines.push(record.slice(at, at + 8).join(' '));
    }
  }
  return lines.join('\n') + '\n';
}

/** A Touchstone 2 two-port file. */
export function touchstoneV2(points = 101): string {
  const body = touchstoneV1(2, points, 'RI').split('\n').filter((l) => l !== '' && !l.startsWith('!') && !l.startsWith('#'));
  return ['[Version] 2.0', '# GHz S RI R 50', '[Number of Ports] 2', '[Two-Port Data Order] 21_12', `[Number of Frequencies] ${points}`, '[Network Data]', ...body, '[End]', ''].join('\n');
}

/** A radiation pattern over 0..360 degrees (polar). */
export function polarCsv(): string {
  const rows = ['"Phi [deg]","Gain [dBi]","Gain cross [dBi]"'];
  for (let deg = 0; deg <= 360; deg += 5) {
    const a = (deg * Math.PI) / 180;
    rows.push(`${deg},${(6 * Math.cos(a) ** 2 - 4).toFixed(3)},${(-12 + 3 * Math.sin(2 * a)).toFixed(3)}`);
  }
  return rows.join('\r\n') + '\r\n';
}

/** A theta-by-phi gain grid (heat grid). */
export function gridCsv(): string {
  const header = ['"Theta [deg]"', ...Array.from({ length: 37 }, (_, j) => `"Phi ${j * 10}"`)];
  const rows = [header.join(',')];
  for (let t = 0; t <= 180; t += 5) {
    const values = Array.from({ length: 37 }, (_, j) => (8 * Math.cos((t * Math.PI) / 180) * Math.cos((j * 10 * Math.PI) / 360) - 6).toFixed(2));
    rows.push([t, ...values].join(','));
  }
  return rows.join('\n') + '\n';
}

// ---------------------------------------------------------------- foreign samples (copied from foreign-kinds.test.ts)

type ZipSpec = { name: string; data?: Uint8Array };

export function zip(entries: ZipSpec[]): Uint8Array<ArrayBuffer> {
  const parts: number[] = [];
  const central: number[] = [];
  const u16 = (out: number[], v: number) => out.push(v & 0xff, (v >> 8) & 0xff);
  const w32 = (out: number[], v: number) => out.push(v & 0xff, (v >> 8) & 0xff, (v >> 16) & 0xff, (v >>> 24) & 0xff);
  for (const entry of entries) {
    const name = encoder.encode(entry.name);
    const data = entry.data ?? new Uint8Array(0);
    const offset = parts.length;
    w32(parts, 0x04034b50); u16(parts, 20); u16(parts, 0x800); u16(parts, 0);
    u16(parts, 0); u16(parts, 0); w32(parts, 0); w32(parts, data.length); w32(parts, data.length);
    u16(parts, name.length); u16(parts, 0);
    parts.push(...name, ...data);
    w32(central, 0x02014b50); u16(central, 20); u16(central, 20); u16(central, 0x800);
    u16(central, 0); u16(central, 0); u16(central, 0); w32(central, 0);
    w32(central, data.length); w32(central, data.length);
    u16(central, name.length); u16(central, 0); u16(central, 0); u16(central, 0); u16(central, 0);
    w32(central, 0); w32(central, offset);
    central.push(...name);
  }
  const cdOffset = parts.length;
  const out = [...parts, ...central];
  w32(out, 0x06054b50); u16(out, 0); u16(out, 0); u16(out, entries.length); u16(out, entries.length);
  w32(out, central.length); w32(out, cdOffset); u16(out, 0);
  return Uint8Array.from(out) as Uint8Array<ArrayBuffer>;
}

function binaryStl(triangles: number): Uint8Array<ArrayBuffer> {
  const bytes = new Uint8Array(84 + 50 * triangles);
  bytes.set(encoder.encode('solid looks like ascii but is binary'), 0);
  new DataView(bytes.buffer).setUint32(80, triangles, true);
  return bytes;
}

function gdsRecord(type: number, body: number[] = []): number[] {
  const length = 4 + body.length;
  return [length >> 8, length & 0xff, type, 0x02, ...body];
}

const GDS = Uint8Array.from([...gdsRecord(0x00, [0x02, 0x58]), ...gdsRecord(0x01, new Array(24).fill(0)), ...gdsRecord(0x02, [0x41, 0x42]), ...gdsRecord(0x04), 0, 0, 0, 0, 0, 0]);

const STEP = `ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('Lens'),'2;1');
FILE_NAME('lens.step','2026-12-03T10:00:00',(''),(''),'','','');
FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));
ENDSEC;
DATA;
#1=CARTESIAN_POINT('',(0.,0.,0.));
ENDSEC;
END-ISO-10303-21;
`;

const ASCII_STL = 'solid cube\n  facet normal 0 0 1\n    outer loop\n      vertex 0 0 0\n      vertex 1 0 0\n      vertex 0 1 0\n    endloop\n  endfacet\nendsolid cube\n';
const DXF = ['0', 'SECTION', '2', 'HEADER', '0', 'ENDSEC', '0', 'SECTION', '2', 'ENTITIES', '0', 'LINE', '8', '0', '10', '0.0', '20', '0.0', '11', '1.0', '21', '1.0', '0', 'ENDSEC', '0', 'EOF', ''].join('\r\n');

export type FileFixture = { kind: string; fileName: string; bytes: Uint8Array<ArrayBuffer>; label: string; g1?: boolean };

/** Every foreign format the Worker admits, with real-looking files (the G1 ones with enough points to draw). */
export const FOREIGN_FIXTURES: FileFixture[] = [
  { label: 'touchstone-1port', kind: 'foreign-touchstone', fileName: 'patch.s1p', bytes: text(touchstoneV1(1, 201, 'RI')), g1: true },
  { label: 'touchstone-2port', kind: 'foreign-touchstone', fileName: 'filter.s2p', bytes: text(touchstoneV1(2, 201, 'DB')), g1: true },
  { label: 'touchstone-4port', kind: 'foreign-touchstone', fileName: 'coupler.s4p', bytes: text(touchstoneV1(4, 101, 'MA')), g1: true },
  { label: 'touchstone-v2', kind: 'foreign-touchstone', fileName: 'two.ts', bytes: text(touchstoneV2(101)), g1: true },
  { label: 'kicad-pcb', kind: 'foreign-kicad', fileName: 'board.kicad_pcb', bytes: text('(kicad_pcb (version 20240108) (generator "pcbnew") (net 0 "") (gr_text "a ) b \\" c" (at 0 0)))\n') },
  { label: 'kicad-pro', kind: 'foreign-kicad', fileName: 'board.kicad_pro', bytes: text('{ "meta": { "filename": "board.kicad_pro", "version": 1 } }\n') },
  {
    label: 'kicad-zip', kind: 'foreign-kicad', fileName: 'project.zip',
    bytes: zip([{ name: 'board/' }, { name: 'board/board.kicad_pro', data: text('{}') }, { name: 'board/board.kicad_pcb', data: text('(kicad_pcb)') }]),
  },
  {
    label: 'gerber', kind: 'foreign-gerber', fileName: 'fab.zip',
    bytes: zip([
      { name: 'board-F_Cu.gtl', data: text('%FSLAX46Y46*%\nM02*\n') },
      { name: 'board-B_Cu.gbl', data: text('%FSLAX46Y46*%\nM02*\n') },
      { name: 'board.drl', data: text('M48\nM30\n') },
    ]),
  },
  { label: 'gdsii', kind: 'foreign-gdsii', fileName: 'cell.gds', bytes: GDS as Uint8Array<ArrayBuffer> },
  { label: 'step', kind: 'foreign-step', fileName: 'lens.step', bytes: text(STEP) },
  { label: 'stl-binary', kind: 'foreign-stl', fileName: 'part.stl', bytes: binaryStl(1) },
  { label: 'stl-ascii', kind: 'foreign-stl', fileName: 'cube.STL', bytes: text(ASCII_STL) },
  {
    label: '3mf', kind: 'foreign-3mf', fileName: 'mesh.3mf',
    bytes: zip([
      { name: '[Content_Types].xml', data: text('<?xml version="1.0"?><Types/>') },
      { name: '_rels/.rels', data: text('<?xml version="1.0"?><Relationships/>') },
      { name: '3D/' },
      { name: '3D/3dmodel.model', data: text('<?xml version="1.0"?><model/>') },
    ]),
  },
  { label: 'dxf', kind: 'foreign-dxf', fileName: 'outline.dxf', bytes: text(DXF) },
  { label: 'spice', kind: 'foreign-spice', fileName: 'amp.cir', bytes: text('* amplifier\n.include models.lib\nR1 in out 1k\n.control\nrun\n.endc\n.end\n') },
  { label: 'csv-polar', kind: 'foreign-csv-pattern', fileName: 'polar.csv', bytes: text(polarCsv()), g1: true },
  { label: 'csv-grid', kind: 'foreign-csv-pattern', fileName: 'grid.csv', bytes: text(gridCsv()), g1: true },
  { label: 'csv-line', kind: 'foreign-csv-pattern', fileName: 'pattern.csv', bytes: text('"Theta [deg]","Gain, total [dBi]"\r\n0,-3.5\r\n10,-4.25e0\r\n20,-6\r\n30,-9.5\r\n'), g1: true },
];

/** The TOML design files of every Studio kind (the file envelope). */
export const TOML_FIXTURES: FileFixture[] = [
  { label: 'unit-cell-toml', kind: 'unit-cell', fileName: 'ring.unitcell.toml', bytes: toml(UNIT_CELL) },
  { label: 'metasurface-toml', kind: 'metasurface-scene', fileName: 'scene.scene.toml', bytes: toml(SCENE) },
  { label: 'filter-toml', kind: 'filter-draft', fileName: 'draft.filter.toml', bytes: toml(FILTER_DRAFT), g1: true },
  { label: 'rfic-toml', kind: 'rfic-project', fileName: 'rc.rfic.toml', bytes: toml(RFIC_FILE) },
  { label: 'antenna-metamaterial', kind: 'antenna-project', fileName: 'meta.antenna.toml', bytes: toml(METAMATERIAL) },
  { label: 'antenna-metarayban', kind: 'antenna-project', fileName: 'temple.antenna.toml', bytes: toml(RAYBAN) },
  { label: 'lens-toml', kind: 'lens-form', fileName: 'lens.lens.toml', bytes: toml(LENS_FILE) },
];

/** The JSON-text kinds (POST /items with `payload`). */
export const JSON_FIXTURES: { label: string; kind: string; payload: string; g1?: boolean }[] = [
  { label: 'unit-cell-json', kind: 'unit-cell', payload: JSON.stringify(UNIT_CELL) },
  { label: 'metasurface-json', kind: 'metasurface-scene', payload: JSON.stringify(SCENE) },
  { label: 'filter-json', kind: 'filter-draft', payload: JSON.stringify(FILTER_DRAFT), g1: true },
];

/** An AEDT project (POST /items/aedt). */
export const AEDT_FILE = Uint8Array.from([
  ...encoder.encode("﻿$begin 'AnsoftProject'\r\n$end 'AnsoftProject'\r\n"),
  0, 255, 240, 13, 10,
]) as Uint8Array<ArrayBuffer>;
