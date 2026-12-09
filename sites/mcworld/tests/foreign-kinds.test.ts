// MCW-006 P2: foreign file formats as MCItems (DESIGN.md part 4): original bytes, a structural
// check with no execution or decompression, and download as the original file.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createHarness, uploadBody } from './helpers/harness.ts';

type Harness = Awaited<ReturnType<typeof createHarness>>;
const encoder = new TextEncoder();
const text = (value: string) => encoder.encode(value);

// ---------------------------------------------------------------- a small ZIP writer (stored entries)

type ZipSpec = {
  name: string;
  data?: Uint8Array;
  flags?: number;
  method?: number;
  versionMadeBy?: number;
  external?: number;
  /** Declared uncompressed size in the central directory, when it differs from the data. */
  declaredSize?: number;
};

function zip(entries: ZipSpec[], options: { zip64Locator?: boolean; truncateDirectory?: boolean } = {}): Uint8Array {
  const parts: number[] = [];
  const central: number[] = [];
  const u16 = (out: number[], v: number) => out.push(v & 0xff, (v >> 8) & 0xff);
  const u32 = (out: number[], v: number) => out.push(v & 0xff, (v >> 8) & 0xff, (v >> 16) & 0xff, (v >>> 24) & 0xff);
  for (const entry of entries) {
    const name = encoder.encode(entry.name);
    const data = entry.data ?? new Uint8Array(0);
    const offset = parts.length;
    u32(parts, 0x04034b50); u16(parts, 20); u16(parts, entry.flags ?? 0x800); u16(parts, entry.method ?? 0);
    u16(parts, 0); u16(parts, 0); u32(parts, 0); u32(parts, data.length); u32(parts, data.length);
    u16(parts, name.length); u16(parts, 0);
    parts.push(...name, ...data);
    u32(central, 0x02014b50); u16(central, entry.versionMadeBy ?? 20); u16(central, 20); u16(central, entry.flags ?? 0x800);
    u16(central, entry.method ?? 0); u16(central, 0); u16(central, 0); u32(central, 0);
    u32(central, data.length); u32(central, entry.declaredSize ?? data.length);
    u16(central, name.length); u16(central, 0); u16(central, 0); u16(central, 0); u16(central, 0);
    u32(central, entry.external ?? 0); u32(central, offset);
    central.push(...name);
  }
  const cdOffset = parts.length;
  const cd = options.truncateDirectory ? central.slice(0, Math.max(0, central.length - 10)) : central;
  const out = [...parts, ...cd];
  if (options.zip64Locator) { u32(out, 0x07064b50); u32(out, 0); u32(out, 0); u32(out, 0); u32(out, 1); }
  u32(out, 0x06054b50); u16(out, 0); u16(out, 0); u16(out, entries.length); u16(out, entries.length);
  u32(out, cd.length); u32(out, cdOffset); u16(out, 0);
  return Uint8Array.from(out);
}

// ---------------------------------------------------------------- sample files

function binaryStl(triangles: number): Uint8Array {
  const bytes = new Uint8Array(84 + 50 * triangles);
  bytes.set(encoder.encode('solid looks like ascii but is binary'), 0);
  new DataView(bytes.buffer).setUint32(80, triangles, true);
  return bytes;
}

function gdsRecord(type: number, body: number[] = []): number[] {
  const length = 4 + body.length;
  return [length >> 8, length & 0xff, type, 0x02, ...body];
}

function gds(options: { endlib?: boolean; padding?: number; oddLength?: boolean } = {}): Uint8Array {
  const out = [...gdsRecord(0x00, [0x02, 0x58]), ...gdsRecord(0x01, new Array(24).fill(0)), ...gdsRecord(0x02, [0x41, 0x42])];
  if (options.oddLength) out.push(0x00, 0x05, 0x03, 0x05, 0x00);
  if (options.endlib !== false) out.push(...gdsRecord(0x04));
  out.push(...new Array(options.padding ?? 0).fill(0));
  return Uint8Array.from(out);
}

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

const ASCII_STL = `solid cube
  facet normal 0 0 1
    outer loop
      vertex 0 0 0
      vertex 1 0 0
      vertex 0 1 0
    endloop
  endfacet
endsolid cube
`;

const DXF = ['0', 'SECTION', '2', 'HEADER', '0', 'ENDSEC', '0', 'SECTION', '2', 'ENTITIES', '0', 'LINE', '8', '0', '10', '0.0', '20', '0.0', '11', '1.0', '21', '1.0', '0', 'ENDSEC', '0', 'EOF', ''].join('\r\n');

const THREE_MF = () => zip([
  { name: '[Content_Types].xml', data: text('<?xml version="1.0"?><Types/>') },
  { name: '_rels/.rels', data: text('<?xml version="1.0"?><Relationships/>') },
  { name: '3D/', data: new Uint8Array(0) },
  { name: '3D/3dmodel.model', data: text('<?xml version="1.0"?><model/>') },
]);

type Sample = { kind: string; fileName: string; bytes: Uint8Array; schema: string; facts: Record<string, string | number> };

const SAMPLES: Sample[] = [
  {
    kind: 'foreign-touchstone', fileName: 'Patch α.s1p', schema: 'metahz.foreign/touchstone/1',
    bytes: text('! one-port\n# GHz S RI R 50\n1.0 0.1 -0.2\n2.0 0.2 -0.1 ! inline\n3.0 0.3 0.0\n'),
    facts: { 'Touchstone version': 1, Ports: 1, 'Frequency points': 3 },
  },
  {
    kind: 'foreign-touchstone', fileName: 'amp.s2p', schema: 'metahz.foreign/touchstone/1',
    bytes: text('# MHz S MA R 50\n100 1 0 2 0 3 0 4 0\n200 1 0 2 0 3 0 4 0\n100 1.2 0.5 30 0.3\n200 1.3 0.5 31 0.3\n'),
    facts: { 'Touchstone version': 1, Ports: 2, 'Frequency points': 2 },
  },
  {
    kind: 'foreign-touchstone', fileName: 'quad.S4P', schema: 'metahz.foreign/touchstone/1',
    bytes: text(['# GHz S DB R 50', ...[1, 2].flatMap((f) => [`${f} 1 0 1 0 1 0 1 0`, ...Array.from({ length: 3 }, () => '1 0 1 0 1 0 1 0')])].join('\n') + '\n'),
    facts: { 'Touchstone version': 1, Ports: 4, 'Frequency points': 2 },
  },
  {
    kind: 'foreign-touchstone', fileName: 'two.ts', schema: 'metahz.foreign/touchstone/1',
    bytes: text('[Version] 2.0\n# GHz S RI R 50\n[Number of Ports] 2\n[Number of Frequencies] 1\n[Network Data]\n1 0 0 1 0 1 0 0 0\n[End]\n'),
    facts: { 'Touchstone version': 2, Ports: 2, 'Frequency points': 1 },
  },
  {
    kind: 'foreign-kicad', fileName: 'board.kicad_pcb', schema: 'metahz.foreign/kicad/1',
    bytes: text('(kicad_pcb (version 20240108) (generator "pcbnew") (net 0 "") (gr_text "a ) b \\" c" (at 0 0)))\n'),
    facts: { 'KiCad file': 'board' },
  },
  {
    kind: 'foreign-kicad', fileName: 'board.kicad_pro', schema: 'metahz.foreign/kicad/1',
    bytes: text('{ "meta": { "filename": "board.kicad_pro", "version": 1 } }\n'),
    facts: { 'KiCad file': 'project' },
  },
  {
    kind: 'foreign-kicad', fileName: 'project.zip', schema: 'metahz.foreign/kicad/1',
    bytes: zip([
      { name: 'board/', data: new Uint8Array(0) },
      { name: 'board/board.kicad_pro', data: text('{}') },
      { name: 'board/board.kicad_pcb', data: text('(kicad_pcb)') },
      { name: 'board/fp-lib-table', data: text('(fp_lib_table)') },
    ]),
    facts: { 'KiCad file': 'project archive', 'Archive entries': 3 },
  },
  {
    kind: 'foreign-gerber', fileName: 'fab.zip', schema: 'metahz.foreign/gerber/1',
    bytes: zip([
      { name: 'board-F_Cu.gtl', data: text('%FSLAX46Y46*%\nM02*\n') },
      { name: 'board-B_Cu.gbl', data: text('%FSLAX46Y46*%\nM02*\n') },
      { name: 'board.drl', data: text('M48\nM30\n') },
    ]),
    facts: { 'Archive entries': 3, 'Gerber layers': 2, 'Drill files': 1 },
  },
  { kind: 'foreign-gdsii', fileName: 'cell.gds', schema: 'metahz.foreign/gdsii/1', bytes: gds({ padding: 6 }), facts: { 'GDSII records': 4 } },
  {
    // Braces are outside the admitted schema-name characters, so this file reports no schema fact.
    kind: 'foreign-step', fileName: 'lens.step', schema: 'metahz.foreign/step/1', bytes: text(STEP), facts: {},
  },
  { kind: 'foreign-stl', fileName: 'part.stl', schema: 'metahz.foreign/stl/1', bytes: binaryStl(1), facts: { 'STL encoding': 'binary', Triangles: 1 } },
  { kind: 'foreign-stl', fileName: 'cube.STL', schema: 'metahz.foreign/stl/1', bytes: text(ASCII_STL), facts: { 'STL encoding': 'ASCII', Triangles: 1 } },
  { kind: 'foreign-3mf', fileName: 'mesh.3mf', schema: 'metahz.foreign/3mf/1', bytes: THREE_MF(), facts: { 'Archive entries': 3 } },
  { kind: 'foreign-dxf', fileName: 'outline.dxf', schema: 'metahz.foreign/dxf/1', bytes: text(DXF), facts: { 'DXF sections': 2 } },
  {
    kind: 'foreign-spice', fileName: 'amp.cir', schema: 'metahz.foreign/spice/1',
    bytes: text('* amplifier\n.include models.lib\nR1 in out 1k\n.control\nrun\n.endc\n.end\n'),
    facts: { Lines: 7, 'Control blocks': 1, 'Include lines': 1, 'Shell lines': 0 },
  },
  {
    kind: 'foreign-csv-pattern', fileName: 'pattern.csv', schema: 'metahz.foreign/csv-pattern/1',
    bytes: text('"Theta [deg]","Gain, total [dBi]"\r\n0,-3.5\r\n10,-4.25e0\r\n'),
    facts: { Columns: 2, Rows: 2 },
  },
];

// ---------------------------------------------------------------- transport

function envelope(kind: string, fileName: string, file: Uint8Array, extra: Record<string, unknown> = {}): Blob {
  const { payload: _payload, ...metadata } = uploadBody({ kind, fileName, summary: {}, ...extra });
  const meta = encoder.encode(JSON.stringify(metadata));
  const prefix = new Uint8Array(4);
  new DataView(prefix.buffer).setUint32(0, meta.byteLength);
  return new Blob([prefix, meta, file as Uint8Array<ArrayBuffer>], { type: 'application/octet-stream' });
}

async function upload(h: Harness, kind: string, fileName: string, file: Uint8Array, extra: Record<string, unknown> = {}) {
  h.seedUser('maker', 5580);
  const response = await h.worker.fetch(new Request('https://mcworld.metahz.ai/api/v1/items', {
    method: 'POST',
    body: envelope(kind, fileName, file, extra),
    headers: { 'Content-Type': 'application/octet-stream', Authorization: `Bearer ${await h.tokenFor('maker')}` },
  }), h.env);
  const body = await response.text();
  return { status: response.status, text: body, json: JSON.parse(body) };
}

async function post(h: Harness, path: string, uid: string) {
  h.seedUser(uid, 5580);
  return h.worker.fetch(new Request('https://mcworld.metahz.ai' + path, {
    method: 'POST', headers: { Authorization: `Bearer ${await h.tokenFor(uid)}` },
  }), h.env);
}

const extensionOf = (name: string) => name.slice(name.lastIndexOf('.') + 1).toLowerCase();

// ---------------------------------------------------------------- tests

test('each foreign format is admitted with its structural facts and served as its original file', async () => {
  const h = await createHarness();
  for (const sample of SAMPLES) {
    const added = await upload(h, sample.kind, sample.fileName, sample.bytes);
    assert.equal(added.status, 201, `${sample.fileName}: ${added.text}`);
    const item = added.json.item;
    assert.equal(item.kind, sample.kind);
    assert.equal(item.schema, sample.schema);
    assert.equal(item.format, 'binary');
    assert.equal(item.file_name, sample.fileName);
    assert.equal(item.payload_bytes, sample.bytes.byteLength);
    for (const [name, value] of Object.entries(sample.facts)) assert.equal(item.summary[name], value, `${sample.fileName}: ${name}`);
    const stored = h.r2.objects.get(`items/${item.id}/design.${extensionOf(sample.fileName)}`);
    assert.ok(stored, sample.fileName);
    assert.deepEqual(stored.bytes, sample.bytes);

    const raw = await post(h, `/api/v1/items/${item.id}/download-file`, 'reader');
    assert.equal(raw.status, 200, sample.fileName);
    assert.equal(raw.headers.get('Content-Type'), 'application/octet-stream');
    assert.equal(raw.headers.get('X-Content-Type-Options'), 'nosniff');
    assert.equal(
      raw.headers.get('Content-Disposition'),
      `attachment; filename="design.${extensionOf(sample.fileName)}"; filename*=UTF-8''${encodeURIComponent(sample.fileName)}`,
    );
    assert.deepEqual(new Uint8Array(await raw.arrayBuffer()), sample.bytes);

    const json = await post(h, `/api/v1/items/${item.id}/download`, 'reader');
    assert.equal(json.status, 404);
    assert.equal((await json.json() as { error: { message: string } }).error.message, 'This MCItem uses a file download.');
    assert.equal((await post(h, `/api/v1/items/${item.id}/open-ticket`, 'reader')).status, 404);
  }
  const step = await upload(h, 'foreign-step', 'named.stp', encoder.encode(STEP.replace("(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'))", "(('CONFIG_CONTROL_DESIGN'))")));
  assert.equal(step.json.item.summary['STEP schema'], 'CONFIG_CONTROL_DESIGN');
});

test('server facts replace client facts of the same name', async () => {
  const h = await createHarness();
  const sample = SAMPLES[0];
  const added = await upload(h, sample.kind, sample.fileName, sample.bytes, { summary: { Ports: 99, band: 'X' } });
  assert.equal(added.status, 201, added.text);
  assert.equal(added.json.item.summary.Ports, 1);
  assert.equal(added.json.item.summary.band, 'X');
});

test('malformed foreign files are refused with one sentence', async () => {
  const h = await createHarness();
  const cases: Array<[string, string, Uint8Array]> = [
    ['foreign-touchstone', 'a.s1p', text('# GHz S RI R 50 BOGUS\n1 0 0\n')],
    ['foreign-touchstone', 'a.s1p', text('1 0 0\n# GHz S RI R 50\n')],
    ['foreign-touchstone', 'a.s2p', text('# GHz S RI R 50\n1 0 0\n')],
    ['foreign-touchstone', 'a.s1p', text('# GHz S RI R 50\n1 0 x\n')],
    ['foreign-touchstone', 'a.ts', text('[Version] 2.0\n# GHz S RI R 50\n[Number of Ports] 1\n[Network Data]\n1 0 0\n')],
    ['foreign-kicad', 'a.kicad_pcb', text('(kicad_pcb (version 1)')],
    ['foreign-kicad', 'a.kicad_pcb', text('(module x)')],
    ['foreign-kicad', 'a.kicad_pro', text('[1, 2]')],
    ['foreign-kicad', 'a.zip', zip([{ name: 'readme.txt', data: text('x') }])],
    ['foreign-gerber', 'a.zip', zip([{ name: 'board.drl', data: text('M48') }])],
    ['foreign-gdsii', 'a.gds', gds({ oddLength: true })],
    ['foreign-gdsii', 'a.gds', gds({ endlib: false })],
    ['foreign-gdsii', 'a.gds', Uint8Array.from([...gds(), 1])],
    ['foreign-step', 'a.step', text(STEP.replace('END-ISO-10303-21;', ''))],
    ['foreign-stl', 'a.stl', binaryStl(2).subarray(0, 140)],
    ['foreign-3mf', 'a.3mf', zip([{ name: '[Content_Types].xml', data: text('<x/>') }, { name: '_rels/.rels', data: text('<x/>') }])],
    ['foreign-dxf', 'a.dxf', text('AutoCAD Binary DXF\r\n\u001a\u0000')],
    ['foreign-dxf', 'a.dxf', text('0\nSECTION\n2\n')],
    ['foreign-spice', 'a.cir', text('* only a comment\n\n')],
    ['foreign-csv-pattern', 'a.csv', text('=cmd|calc,gain\n0,1\n')],
    ['foreign-csv-pattern', 'a.csv', text('theta,gain\n0,high\n')],
    ['foreign-csv-pattern', 'a.csv', text('theta,gain\n0,1,2\n')],
    ['foreign-csv-pattern', 'a.csv', text('theta,"gain\n0,1\n')],
    ['foreign-csv-pattern', 'a.csv', text('theta,gain\n0,@SUM(1)\n')],
  ];
  for (const [kind, name, bytes] of cases) {
    const refused = await upload(h, kind, name, bytes);
    assert.equal(refused.status, 400, `${kind} ${name}: ${refused.text}`);
    const message = refused.json.error.message as string;
    assert.ok(message.length > 0 && !message.includes('\n') && /\.$/.test(message), `${kind}: ${message}`);
    // The refusal comes from the format check, not from the transport or the kind lookup.
    assert.ok(!/upload|request|kind of design|file name ending/i.test(message), `${kind}: ${message}`);
  }
  assert.deepEqual([...h.r2.objects.keys()], []);
});

test('archives are refused for unsafe paths, links, nesting, encryption, ZIP64 and size', async () => {
  const h = await createHarness();
  const layer = { data: text('%FSLAX46Y46*%\nM02*\n') };
  const cases: Array<[string, Uint8Array, number]> = [
    ['parent path', zip([{ name: '../a.gbr', ...layer }]), 400],
    ['absolute path', zip([{ name: '/a.gbr', ...layer }]), 400],
    ['backslash', zip([{ name: 'a\\b.gbr', ...layer }]), 400],
    ['empty segment', zip([{ name: 'a//b.gbr', ...layer }]), 400],
    ['symbolic link', zip([{ name: 'link.gbr', ...layer, versionMadeBy: 0x0314, external: 0o120777 * 65536 }]), 400],
    ['nested archive', zip([{ name: 'a.gbr', ...layer }, { name: 'inner.zip', data: zip([{ name: 'b.gbr', ...layer }]) }]), 400],
    ['encrypted', zip([{ name: 'a.gbr', ...layer, flags: 0x801 }]), 400],
    ['method 12', zip([{ name: 'a.gbr', ...layer, method: 12 }]), 400],
    ['257 entries', zip(Array.from({ length: 257 }, (_, i) => ({ name: `l${i}.gbr`, ...layer }))), 400],
    ['entry over 16 MiB', zip([{ name: 'a.gbr', ...layer, declaredSize: 16 * 1024 * 1024 + 1 }]), 413],
    ['total over 64 MiB', zip(Array.from({ length: 5 }, (_, i) => ({ name: `l${i}.gbr`, ...layer, declaredSize: 15 * 1024 * 1024 }))), 413],
    ['executable', zip([{ name: 'a.gbr', ...layer }, { name: 'run.exe', data: text('MZ') }]), 400],
    ['duplicate path', zip([{ name: 'a.gbr', ...layer }, { name: 'a.gbr', ...layer }]), 400],
    ['truncated directory', zip([{ name: 'a.gbr', ...layer }], { truncateDirectory: true }), 400],
    ['ZIP64 locator', zip([{ name: 'a.gbr', ...layer }], { zip64Locator: true }), 400],
    ['not a ZIP', text('PK but not really'), 400],
  ];
  for (const [label, bytes, status] of cases) {
    const refused = await upload(h, 'foreign-gerber', 'fab.zip', bytes);
    assert.equal(refused.status, status, `${label}: ${refused.text}`);
  }
  const good = await upload(h, 'foreign-gerber', 'fab.zip', zip([{ name: 'gerbers/', data: new Uint8Array(0) }, { name: 'gerbers/a.gbr', ...layer }]));
  assert.equal(good.status, 201, good.text);
});

test('file names must match the kind', async () => {
  const h = await createHarness();
  const s3p = text('# GHz S RI R 50\n' + '1 ' + Array.from({ length: 18 }, () => '0').join(' ') + '\n');
  assert.equal((await upload(h, 'foreign-touchstone', 'a.s3p', s3p)).status, 201);
  assert.equal((await upload(h, 'foreign-touchstone', 'a.s2p', s3p)).status, 400);
  const stl = await upload(h, 'foreign-stl', 'part.exe', binaryStl(1));
  assert.equal(stl.status, 400);
  assert.equal(stl.json.error.message, 'Use a file name ending in .stl.');
  const touchstone = await upload(h, 'foreign-touchstone', 'data.txt', s3p);
  assert.equal(touchstone.json.error.message, 'Use a Touchstone file name ending in .s1p to .s16p or .ts.');
  const step = await upload(h, 'foreign-step', 'CON.step', text(STEP));
  assert.equal(step.json.error.message, 'Use a file name ending in .step or .stp.');
  const oasis = await upload(h, 'foreign-oasis', 'chip.oas', text('%SEMI-OASIS\r\n'));
  assert.equal(oasis.json.error.message, 'The kind of design is not supported for a file upload.');
});
