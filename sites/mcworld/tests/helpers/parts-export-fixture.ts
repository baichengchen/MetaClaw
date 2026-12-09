// TEST-ONLY synthetic exporter output (lane mcwseed shape, DESIGN-PARTS 0.2): `items/manifest.json` and one
// folder per part named `<family id>-<NNNN>` with item.json, a Touchstone file (2 or 3 ports, `# GHz S MA R 50`,
// 40 points, passive), a TOML parameters file, a minimal DXF R12 and two real PNG images. Broken options add one
// refused part each. Tests write it into os.tmpdir() folders and remove them on success.

import { mkdirSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { crc32, deflateSync } from 'node:zlib';

export const FIXTURE_SOURCE_VERSION = '2026-12-01T19:10:30.470Z';

type FamilyKey = 'bend' | 'tee';

const FAMILY: Record<FamilyKey, { id: string; display: string; ports: number }> = {
  bend: { id: 'microstrip-bend', display: 'Microstrip right-angle bend', ports: 2 },
  tee: { id: 'microstrip-tee', display: 'Microstrip T-junction', ports: 3 },
};

export type BrokenKind = 'longTitle' | 'shortTouchstone' | 'missingLabel' | 'bigThumbnail';

export type ExportOptions = {
  families: Partial<Record<FamilyKey, number[]>>;
  broken?: Partial<Record<BrokenKind, boolean>>;
  /** Written as manifest.source.build_utc; null leaves it out (the exporter does not write it today). */
  buildUtc?: string | null;
};

export type WrittenExport = { root: string; folders: string[]; broken: Partial<Record<BrokenKind, string>> };

// ---------------------------------------------------------------- PNG

function chunk(type: string, data: Uint8Array): Uint8Array {
  const out = new Uint8Array(12 + data.byteLength);
  const view = new DataView(out.buffer);
  view.setUint32(0, data.byteLength);
  const typed = new Uint8Array(4 + data.byteLength);
  typed.set(new TextEncoder().encode(type), 0);
  typed.set(data, 4);
  out.set(typed, 4);
  view.setUint32(8 + data.byteLength, crc32(typed) >>> 0);
  return out;
}

/** A real, decodable RGB PNG of the given size. */
export function pngImage(width: number, height: number, shade = 128): Uint8Array {
  const ihdr = new Uint8Array(13);
  const v = new DataView(ihdr.buffer);
  v.setUint32(0, width);
  v.setUint32(4, height);
  ihdr[8] = 8;
  ihdr[9] = 2;
  const raw = new Uint8Array(height * (1 + width * 3));
  for (let y = 0; y < height; y += 1) {
    const row = y * (1 + width * 3);
    for (let x = 0; x < width; x += 1) {
      raw[row + 1 + x * 3] = (shade + x * 9) & 0xff;
      raw[row + 2 + x * 3] = (shade + y * 13) & 0xff;
      raw[row + 3 + x * 3] = shade & 0xff;
    }
  }
  const parts = [new Uint8Array([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]), chunk('IHDR', ihdr), chunk('IDAT', deflateSync(raw)), chunk('IEND', new Uint8Array(0))];
  const out = new Uint8Array(parts.reduce((n, p) => n + p.byteLength, 0));
  let at = 0;
  for (const p of parts) {
    out.set(p, at);
    at += p.byteLength;
  }
  return out;
}

// ---------------------------------------------------------------- Touchstone

export const FREQUENCIES_GHZ = Array.from({ length: 40 }, (_, k) => 0.5 + 0.5 * k);

/** |S11| and |S21| of a synthetic 2-port at frequency index k (passive: |S11|^2 + |S21|^2 < 1). */
export function twoPortMagnitudes(n: number, k: number): { s11: number; s21: number } {
  const s11 = 0.05 + 0.004 * k + 0.003 * (n % 10);
  return { s11, s21: Math.sqrt(1 - s11 * s11) * 0.995 };
}

/** |S11|, |S21| (= |S31|) of a synthetic 3-port at index k. */
export function threePortMagnitudes(n: number, k: number): { s11: number; s21: number } {
  const s11 = 0.2 + 0.003 * k + 0.002 * (n % 10);
  return { s11, s21: Math.sqrt((1 - s11 * s11) / 2) * 0.99 };
}

/** A Touchstone 1 file in MA, with `points` frequencies (40 normally). */
export function touchstoneFile(ports: 2 | 3, n: number, points = 40): string {
  const lines = ['! Synthetic part for the MCWorld parts import tests', `! Part ${n}`, '# GHz S MA R 50'];
  for (let k = 0; k < points; k += 1) {
    const f = FREQUENCIES_GHZ[k];
    if (ports === 2) {
      const { s11, s21 } = twoPortMagnitudes(n, k);
      lines.push(`${f} ${s11} ${-10 * k} ${s21} ${-5 * k} ${s21} ${-5 * k} ${s11} ${-10 * k}`);
    } else {
      const { s11, s21 } = threePortMagnitudes(n, k);
      const row = (a: number, b: number, c: number) => `${a} ${170 - k} ${b} ${-4 * k} ${c} ${-4 * k}`;
      lines.push(`${f} ${row(s11, s21, s21)}`, `    ${row(s21, s11, s21)}`, `    ${row(s21, s21, s11)}`);
    }
  }
  return lines.join('\n') + '\n';
}

// ---------------------------------------------------------------- parameters

type Param = { name: string; value: number; unit: string; label: string };

export function bendParams(n: number): Param[] {
  return [
    { name: 'h_mm', value: Math.round((0.1 + 0.05 * n) * 1000) / 1000, unit: 'mm', label: 'Substrate height' },
    { name: 'eps_r', value: [2.9, 3.3, 3.7][n % 3], unit: '1', label: 'Relative permittivity' },
    { name: 'w_mm', value: Math.round((0.1 + 0.1 * ((n * 7) % 12)) * 1000) / 1000, unit: 'mm', label: 'Trace width' },
    { name: 'mitre_frac', value: [0, 0.125, 0.25, 0.375][n % 4], unit: '1', label: 'Mitre fraction of the corner diagonal' },
  ];
}

export function teeParams(n: number): Param[] {
  return [
    { name: 'h_mm', value: Math.round((0.1 + 0.075 * n) * 1000) / 1000, unit: 'mm', label: 'Substrate height' },
    { name: 'eps_r', value: [3.0, 3.6][n % 2], unit: '1', label: 'Relative permittivity' },
    { name: 'wm_mm', value: Math.round((0.2 + 0.15 * n) * 1000) / 1000, unit: 'mm', label: 'Main line width' },
    { name: 'ws_mm', value: Math.round((0.15 + 0.1 * ((n * 3) % 7)) * 1000) / 1000, unit: 'mm', label: 'Branch line width' },
    { name: 'notch_d_mm', value: n % 2 === 0 ? 0 : 0.05 * n, unit: 'mm', label: 'Notch depth' },
    { name: 'notch_w_mm', value: n % 2 === 0 ? 0 : 0.1, unit: 'mm', label: 'Notch width' },
  ];
}

export function categoryOf(key: FamilyKey, n: number): string {
  if (key === 'bend') return n % 4 < 2 ? 'No or small mitre' : 'Large mitre';
  return n % 2 === 0 ? 'No notch' : 'Notch';
}

function tomlNumber(v: number): string {
  return Number.isInteger(v) ? `${v}.0` : String(v);
}

function tomlText(key: FamilyKey, n: number, title: string, params: Param[], fileBase: string, dropLabel: boolean): string {
  const fam = FAMILY[key];
  const out = [
    'schema = "metahz.interconnect-part/1"',
    `title = ${JSON.stringify(title)}`,
    `family = ${JSON.stringify(fam.display)}`,
    `part_number = ${n}`,
    `category = ${JSON.stringify(categoryOf(key, n))}`,
    '',
    '[files]',
    `s_parameters = "${fileBase}.s${fam.ports}p"`,
    `geometry = "${fileBase}.dxf"`,
    'cover = "cover.png"',
    'plot = "sparams.png"',
    '',
    '[fixed]',
    '',
    '[fixed.arm_length_mm]',
    'value = 3',
    'unit = "mm"',
    'label = "Line length from the junction to each port"',
    '',
    '[frequency]',
    'start_ghz = 0.5',
    'stop_ghz = 20',
    'step_ghz = 0.5',
    'points = 40',
    '',
    '[model]',
    'conductors = "perfect conductor, zero-thickness copper"',
    'dielectric_loss = 0',
    'boundary = "radiating air box 4 mm beyond the board"',
    'de_embedded = false',
    'convergence_delta_s = 0.005',
    '',
    '[parameters]',
  ];
  params.forEach((p, i) => {
    out.push('', `[parameters.${p.name}]`, `value = ${tomlNumber(p.value)}`, `unit = "${p.unit}"`);
    if (!(dropLabel && i === 1)) out.push(`label = ${JSON.stringify(p.label)}`);
  });
  out.push(
    '',
    '[quality]',
    'max_singular_value = 0.9999',
    'passive = true',
    'converged = true',
    '',
    '[[stackup]]',
    'kind = "copper"',
    'name = "TOP_COPPER"',
    `z_mm = ${params[0].value}`,
    '',
    '[[stackup]]',
    'kind = "dielectric"',
    `thickness_mm = ${params[0].value}`,
    `relative_permittivity = ${params[1].value}`,
    'loss_tangent = 0',
    '',
    '[[stackup]]',
    'kind = "copper"',
    'name = "BOTTOM_COPPER"',
    'z_mm = 0',
  );
  for (let port = 1; port <= fam.ports; port += 1) {
    out.push('', '[[ports]]', `number = ${port}`, 'layer = "TOP_COPPER"', 'reference_layer = "BOTTOM_COPPER"', `position_mm = [${port - 2}, 0]`, 'impedance_ohm = 50');
  }
  return out.join('\n') + '\n';
}

export const DXF_TEXT = '0\nSECTION\n2\nENTITIES\n0\nLINE\n8\nTOP_COPPER\n10\n0.0\n20\n0.0\n11\n1.0\n21\n0.0\n0\nENDSEC\n0\nEOF\n';

// ---------------------------------------------------------------- writer

type PartSpec = { key: FamilyKey; n: number; broken?: BrokenKind };

function writePart(root: string, spec: PartSpec): { folder: string; family: string; n: number; title: string } {
  const fam = FAMILY[spec.key];
  const folder = `${fam.id}-${String(spec.n).padStart(4, '0')}`;
  const dir = join(root, folder);
  mkdirSync(dir, { recursive: true });
  const params = spec.key === 'bend' ? bendParams(spec.n) : teeParams(spec.n);
  let title = `${fam.display.split(' ').slice(0, 2).join(' ')} ${spec.n}, ${params[2].value} mm line`;
  if (spec.broken === 'longTitle') title = `A part title that is far too long for the MCWorld title limit of eighty characters ${spec.n}`;
  const description =
    spec.n === 2
      ? "A synthetic part's description.\nSecond line with εr = 3.3, a 'quote' and a\r\ncarriage return."
      : `A synthetic ${fam.display.toLowerCase()} for the import tests, part ${spec.n}.`;
  const ext = `s${fam.ports}p`;
  writeFileSync(join(dir, `${folder}.${ext}`), touchstoneFile(fam.ports as 2 | 3, spec.n, spec.broken === 'shortTouchstone' ? 39 : 40));
  writeFileSync(join(dir, `${folder}.toml`), tomlText(spec.key, spec.n, title, params, folder, spec.broken === 'missingLabel'));
  writeFileSync(join(dir, `${folder}.dxf`), DXF_TEXT);
  writeFileSync(join(dir, 'thumbnail.png'), spec.broken === 'bigThumbnail' ? pngImage(1025, 1) : pngImage(4, 3, 40 + spec.n));
  writeFileSync(join(dir, 'sparams.png'), pngImage(4, 3, 200 - spec.n));
  writeFileSync(join(dir, 'cover.png'), pngImage(4, 3, 90));
  const summary: Record<string, string | number> = {
    Family: fam.display,
    Category: categoryOf(spec.key, spec.n),
    [`${params[2].label} (mm)`]: params[2].value,
    'Frequency range': '0.5 to 20 GHz',
    'Reference impedance': '50 ohm',
  };
  const item = {
    kind: 'foreign-touchstone',
    file_name: `${folder}.${ext}`,
    title,
    description,
    tags: ['pcb-interconnect', fam.id, `${fam.ports}-port`, 's-parameters'],
    license: null,
    summary,
    thumbnail: 'thumbnail.png',
    family: fam.id,
    part_number: spec.n,
    category: categoryOf(spec.key, spec.n),
    quality: { max_singular_value: 0.9999, passive: true, converged: true },
    written_utc: '2026-12-03T16:00:00.000Z',
  };
  writeFileSync(join(dir, 'item.json'), JSON.stringify(item, null, 2) + '\n');
  writeFileSync(join(dir, '.done'), '2026-12-03T16:00:00.000Z\n');
  return { folder, family: fam.id, n: spec.n, title };
}

/** Writes an exporter-shaped items folder into `dir`. */
export function writeExport(dir: string, options: ExportOptions = { families: { bend: [1, 2, 3, 4, 5, 6, 7, 8], tee: [1, 2, 3, 4, 5, 6, 7] } }): WrittenExport {
  mkdirSync(dir, { recursive: true });
  const specs: PartSpec[] = [];
  for (const key of ['bend', 'tee'] as FamilyKey[]) for (const n of options.families[key] ?? []) specs.push({ key, n });
  const broken: Partial<Record<BrokenKind, string>> = {};
  const kinds: BrokenKind[] = ['longTitle', 'shortTouchstone', 'missingLabel', 'bigThumbnail'];
  kinds.forEach((kind, i) => {
    if (options.broken?.[kind]) specs.push({ key: 'bend', n: 901 + i, broken: kind });
  });
  const written = specs.map((s) => {
    const w = writePart(dir, s);
    if (s.broken) broken[s.broken] = w.folder;
    return w;
  });
  const families: Record<string, number> = {};
  for (const w of written) families[w.family] = (families[w.family] ?? 0) + 1;
  const manifest: Record<string, unknown> = {
    written_utc: '2026-12-03T16:00:00.000Z',
    count: written.length,
    families,
    items: written.map((w) => ({ folder: w.folder, family: w.family, part_number: w.n, title: w.title, license: null })),
  };
  if (options.buildUtc !== null) manifest.source = { build_utc: options.buildUtc ?? FIXTURE_SOURCE_VERSION };
  writeFileSync(join(dir, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n');
  mkdirSync(join(dir, 'index'), { recursive: true });
  writeFileSync(join(dir, 'README.md'), '# Synthetic export\n');
  return { root: dir, folders: written.map((w) => w.folder), broken };
}
