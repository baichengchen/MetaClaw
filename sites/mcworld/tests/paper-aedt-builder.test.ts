import assert from 'node:assert/strict';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { after, before, test } from 'node:test';
import { fileURLToPath } from 'node:url';
import { checkFileUpload } from '../src/binary-upload.ts';
import { readAedtPrivacyFile, scanAedtPrivacy } from '../tools/parts/aedt-privacy.ts';
import { DISCLAIMER, buildAll, buildModel, main, parseSpec, readReferences } from '../tools/paper-aedt/build-paper-aedt.ts';
import { loadSiteUnitCell } from '../tools/paper-aedt/site-lib.ts';
import type { SiteUnitCell } from '../tools/paper-aedt/site-lib.ts';

const SPECS = fileURLToPath(new URL('../tools/paper-aedt/specs/', import.meta.url));
const REFERENCES = fileURLToPath(new URL('../../../papers/references.yaml', import.meta.url));
const GENERATED_AT = '2026-12-04T12:00:00.000Z';
let root = '';
let site: SiteUnitCell;
let refs: Map<string, string>;

before(async () => {
  root = mkdtempSync(join(tmpdir(), 'mcworld-paper-aedt-'));
  site = await loadSiteUnitCell();
  refs = readReferences(REFERENCES);
});
after(() => { if (root) rmSync(root, { recursive: true, force: true }); });

type Json = Record<string, any>;

/** A small valid compact spec: copper patch on a substrate over a copper ground (numbers are test fixtures). */
function compact(): Json {
  return {
    schema: 'metahz.paper-aedt-spec/1',
    id: 'st00000030',
    slug: 'aedt-project-fixture',
    title: 'Fixture patch cell',
    description: 'A fixture patch cell used by the builder tests.',
    paper: { title: 'AutoMS fixture', short: 'AutoMS', venue: 'ACM MobiCom 2024', year: 2024, library_pdf: 'automs.pdf', doi: '10.1145/3636534.3649347' },
    tags: ['60-ghz', 'patch'],
    notes: ['Fixture note.'],
    provenance: {
      variables: {
        f0: { basis: 'paper', source: 'p. 1' }, p: { basis: 'paper', source: 'p. 2, Fig. 1' }, h: { basis: 'paper', source: 'p. 2' },
        t: { basis: 'modelling-choice', reason: 'metal thickness not stated' }, w: { basis: 'paper', source: 'p. 2, Table 1' },
      },
      materials: { sub: { basis: 'paper', source: 'p. 2' }, cu: { basis: 'modelling-choice', reason: 'bulk copper conductivity' } },
    },
    model: {
      name: 'Fixture cell',
      variables: [
        { name: 'f0', expression: '60', unit: 'GHz' }, { name: 'p', expression: '2.5', unit: 'mm' },
        { name: 'h', expression: '0.5', unit: 'mm' }, { name: 't', expression: '0.035', unit: 'mm' }, { name: 'w', expression: '1.2', unit: 'mm' },
      ],
      materials: [
        { id: 'sub', name: 'Substrate', kind: 'dielectric', eps_r: 3, loss_tangent: 0.002, color: '#C8B27A' },
        { id: 'cu', name: 'copper', kind: 'conductor', conductivity_s_m: 5.8e7, color: '#B87333' },
      ],
      cell: { pitch_x: 'p', pitch_y: 'p' },
      bottom: 'pec',
      stack: [{ id: 'gnd', name: 'Ground', material: 'cu', thickness: 't' }, { id: 'sub', name: 'Substrate', material: 'sub', thickness: 'h' }],
      parts: [{ id: 'patch', name: 'Patch', shape: 'box', material: 'cu', center: ['0', '0', 'z_stack_top + t/2'], size: ['w', 'w', 't'] }],
      polarization: 'x',
      reference_plane_z: 'z_stack_top + t',
      analysis: { f_start: 'f0 - 3', f_stop: 'f0 + 3', points: 13 },
      sweep: { variable: 'w', start: '0.5', stop: '2', points: 4 },
    },
  };
}

/** The same cell given as a full metahz.unit-cell-project/1. */
function full(): Json {
  const spec = compact();
  delete spec.model;
  spec.provenance.variables = { f0: { basis: 'paper', source: 'p. 1' }, p: { basis: 'paper', source: 'p. 2' }, t: { basis: 'modelling-choice', reason: 'not stated' } };
  spec.project = {
    schema: 'metahz.unit-cell-project/1', name: 'Fixture project', template: 'blank', revision: 1,
    variables: [{ name: 'f0', expression: '60', unit: 'GHz' }, { name: 'p', expression: '2.5', unit: 'mm' }, { name: 't', expression: '0.035', unit: 'mm' }],
    materials: compact().model.materials,
    parts: [
      { id: 'sub', name: 'Substrate', shape: 'box', material: 'sub', center: ['0', '0', '0.25'], size: ['p', 'p', '0.5'] },
      { id: 'ring', name: 'Ring', shape: 'ring', material: 'cu', center: ['0', '0', '0.5 + t/2'], outer_radius: '1', inner_radius: '0.6', height: 't', gap_width: '0.2' },
    ],
    cell: { pitch_x: 'p', pitch_y: 'p' },
    boundaries: { xy: 'periodic', z_min: 'pec', z_top: 'open' },
    excitation: { kind: 'floquet', incidence_theta_deg: '0', polarization: 'y', reference_plane_z: '0.5 + t' },
    analysis: { f_start: 'f0 - 3', f_stop: 'f0 + 3', points: 7 },
  };
  return spec;
}

function refusal(spec: Json, pattern: RegExp): void {
  assert.throws(() => buildModel(parseSpec(spec, refs, site), site), pattern);
}

test('a compact spec compiles to an AEDT project with zero privacy hits and an MCWorld-ready item', () => {
  const model = buildModel(parseSpec(compact(), refs, site), site);
  assert.match(model.text, /^\$begin 'AnsoftProject'\n/);
  assert.equal(scanAedtPrivacy(model.text).length, 0);
  assert.equal(model.privacyHits, 0);
  // Stack layers span the whole cell and sit one above the other.
  const parts = model.spec.project.parts.map(part => part.id);
  assert.deepEqual(parts, ['gnd', 'sub', 'patch']);
  const item = model.item;
  assert.deepEqual(Object.keys(item), ['id', 'slug', 'route', 'kind', 'payload_file', 'file_name', 'title', 'description', 'tags', 'license', 'summary']);
  assert.equal(item.route, 'file');
  assert.equal(item.kind, 'aedt-project');
  assert.equal(item.license, 'CC-BY-4.0');
  assert.equal(item.payload_file, 'fixture-unit-cell.aedt');
  assert.deepEqual(item.tags, ['paper-model', 'aedt', '60-ghz', 'patch']);
  assert.ok(item.description.endsWith(DISCLAIMER));
  assert.match(item.description, /DOI: 10\.1145\/3636534\.3649347/);
  assert.match(item.description, /Modelling choices not stated in the paper: t \(metal thickness not stated\); cu \(bulk copper conductivity\)\./);
  assert.equal(item.summary.DOI, '10.1145/3636534.3649347');
  assert.equal(item.summary.Validation, 'Not solved, not validated');
  assert.equal(item.summary['Modelling choices'], 2);
  const bytes = new TextEncoder().encode(model.text) as Uint8Array<ArrayBuffer>;
  const accepted = checkFileUpload({ ...item, fileName: item.file_name }, bytes, 'aedt-project');
  assert.equal(accepted.kind, 'aedt-project');
});

test('a full unit-cell project spec is accepted and a split ring is written', () => {
  const model = buildModel(parseSpec(full(), refs, site), site);
  assert.match(model.text, /ring_gap_cut/);
  assert.equal(model.item.summary.Bottom, 'Metal plane (reflective)');
});

test('a paper without a DOI cites its reference link, and only when references.yaml has no DOI for it', () => {
  const spec = compact();
  spec.paper = { title: 'mmWall', short: 'mmWall', venue: 'USENIX NSDI 2023', year: 2023, library_pdf: 'mmwall.pdf', link: 'https://www.usenix.org/conference/nsdi23/presentation/cho-kun-woo' };
  const model = buildModel(parseSpec(spec, refs, site), site);
  assert.equal(model.item.summary['Paper link'], 'https://www.usenix.org/conference/nsdi23/presentation/cho-kun-woo');
  assert.equal(model.item.summary.DOI, undefined);
  const withDoi = compact();
  withDoi.paper.link = 'https://doi.org/10.1145/3636534.3649347';
  delete withDoi.paper.doi;
  refusal(withDoi, /only for papers without a DOI/);
});

test('specs fail closed on citation, identity and provenance problems', () => {
  const cases: [string, (spec: Json) => void, RegExp][] = [
    ['missing DOI', spec => { delete spec.paper.doi; }, /needs its DOI/],
    ['wrong DOI', spec => { spec.paper.doi = '10.1145/0000000.0000000'; }, /does not match papers\/references\.yaml/],
    ['malformed DOI', spec => { spec.paper.doi = 'doi:10.1145/x'; }, /bare DOI/],
    ['unknown paper', spec => { spec.paper.library_pdf = 'missing.pdf'; }, /not listed in papers\/references\.yaml/],
    ['ID outside the reserved range', spec => { spec.id = 'st00000019'; }, /reserved paper starter ID/],
    ['bad slug', spec => { spec.slug = 'aedt-project-Fixture_1'; }, /aedt-project-<name>/],
    ['unknown field', spec => { spec.extra = 1; }, /field "extra" is not accepted/],
    ['both forms', spec => { spec.project = full().project; }, /exactly one of project/],
    ['missing variable provenance', spec => { delete spec.provenance.variables.w; }, /variables\.w: is missing/],
    ['paper value without source', spec => { spec.provenance.variables.w = { basis: 'paper' }; }, /needs its source/],
    ['modelling choice without reason', spec => { spec.provenance.variables.t = { basis: 'modelling-choice' }; }, /needs its reason/],
    ['missing material provenance', spec => { delete spec.provenance.materials.cu; }, /materials\.cu: is missing/],
    ['provenance for an unknown variable', spec => { spec.provenance.variables.q = { basis: 'paper', source: 'p. 1' }; }, /names no authored variable/],
    ['result claim', spec => { spec.description = 'A cell validated against the paper.'; }, /must not claim/],
  ];
  for (const [label, edit, pattern] of cases) {
    const spec = compact();
    edit(spec);
    assert.throws(() => buildModel(parseSpec(spec, refs, site), site), pattern, label);
  }
});

test('invalid geometry is refused: missing dimensions, zero or sub-micron thickness, overlaps and empty cuts', () => {
  const cases: [string, (spec: Json) => void, RegExp][] = [
    ['missing dimension', spec => { delete spec.model.parts[0].size; }, /size is required/],
    ['unknown name', spec => { spec.model.parts[0].size = ['w', 'w', 'thickness']; }, /unknown name "thickness"/],
    ['zero thickness', spec => { spec.model.variables[3].expression = '0'; }, /greater than zero/],
    ['sheet thinner than 0.1 um', spec => { spec.model.variables[3].expression = '0.00001'; }, /dimension below 0\.0001 mm/],
    ['outside the cell', spec => { spec.model.variables[4].expression = '3'; }, /extends outside the cell/],
    ['sweep state outside the cell', spec => { spec.model.sweep.stop = '2.6'; }, /At w = 2\.6: .*extends outside the cell|w = 2\.6/],
    ['overlap', spec => { spec.model.parts[0].center[2] = 'z_stack_top'; spec.model.reference_plane_z = 'z_stack_top + t'; }, /overlap; list them in allow_overlap/],
    ['cut of nothing', spec => {
      spec.model.materials.push({ id: 'air', name: 'air', kind: 'vacuum', color: '#90CAF9' });
      spec.model.parts.push({ id: 'slot', name: 'Slot', shape: 'box', material: 'air', center: ['0', '0', 'z_stack_top + 3*t'], size: ['0.2', '0.2', 't'] });
      spec.model.reference_plane_z = 'z_stack_top + 4*t';
    }, /cuts no earlier solid part/],
    ['unused material', spec => { spec.model.materials.push({ id: 'pla', name: 'PLA', kind: 'dielectric', eps_r: 2.7, color: '#FFFFFF' }); spec.provenance.materials.pla = { basis: 'paper', source: 'p. 3' }; }, /not used by any part/],
    ['reference plane below the top', spec => { spec.model.reference_plane_z = 'z_stack_top'; }, /reference plane/],
  ];
  for (const [label, edit, pattern] of cases) {
    const spec = compact();
    edit(spec);
    assert.throws(() => buildModel(parseSpec(spec, refs, site), site), pattern, label);
  }
});

test('an overlap listed with a reason and a vacuum cut through metal are accepted', () => {
  const spec = compact();
  spec.model.materials.push({ id: 'air', name: 'air', kind: 'vacuum', color: '#90CAF9' });
  spec.model.parts.push({ id: 'via', name: 'Via', shape: 'cylinder', material: 'cu', center: ['0.6', '0', 'z_sub + h/2'], radius: '0.1', height: 'h' });
  spec.model.parts.push({ id: 'slot', name: 'Slot', shape: 'box', material: 'air', center: ['0', '0', 'z_stack_top + t/2'], size: ['0.2', 'w', 't'] });
  spec.allow_overlap = [{ parts: ['sub', 'via'], reason: 'The via passes through the substrate.' }];
  const model = buildModel(parseSpec(spec, refs, site), site);
  assert.match(model.text, /'via'/);
  delete spec.allow_overlap;
  refusal(spec, /parts sub and via overlap/);
});

test('a privacy hit in the generated text refuses the model', () => {
  const spec = compact();
  spec.model.variables[1].note = 'Pitch from the fab.example.org record';
  refusal(spec, /privacy: 1 privacy hit\(s\): line \d+, column \d+: host name/);
});

test('the CLI writes models and a manifest that pass check-aedt, and refuses unsafe outputs', async () => {
  const specs = join(root, 'specs');
  mkdirSync(specs);
  writeFileSync(join(specs, 'a.json'), JSON.stringify(compact()));
  const second = full();
  second.id = 'st00000029'; second.slug = 'aedt-project-fixture-ring'; second.paper.library_pdf = 'pmsat.pdf'; second.paper.doi = '10.1145/3570361.3613257';
  writeFileSync(join(specs, 'b.json'), JSON.stringify(second));
  writeFileSync(join(specs, 'OMITTED.md'), '# not a spec\n');

  const checkOut = join(root, 'check');
  const check = await main(['--spec', specs, '--out', checkOut, '--check-only']);
  assert.equal(check.code, 0, check.lines.join('\n'));
  assert.equal(existsSync(checkOut), false);

  const out = join(root, 'out');
  const run = await main(['--spec', specs, '--out', out, '--generated-at', GENERATED_AT]);
  assert.equal(run.code, 0, run.lines.join('\n'));
  assert.deepEqual(readdirSync(out).sort(), ['fixture-ring-unit-cell.aedt', 'fixture-unit-cell.aedt', 'manifest.json']);
  const manifest = JSON.parse(readFileSync(join(out, 'manifest.json'), 'utf8'));
  assert.equal(manifest.generated_at, GENERATED_AT);
  assert.deepEqual(manifest.items.map((item: Json) => item.id), ['st00000029', 'st00000030']);
  for (const item of manifest.items) {
    assert.equal(scanAedtPrivacy(readAedtPrivacyFile(join(out, item.payload_file))).length, 0);
  }
  const { main: importParts } = await import('../tools/parts/import-parts.ts');
  const checked = await importParts(['check-aedt', '--file', join(out, 'fixture-unit-cell.aedt'), '--file', join(out, 'fixture-ring-unit-cell.aedt')]);
  assert.equal(checked.code, 0);
  assert.ok(checked.lines.every((line: string) => line.endsWith(': 0 privacy hit(s)')), checked.lines.join('\n'));

  const again = await main(['--spec', specs, '--out', out]);
  assert.equal(again.code, 2);
  assert.match(again.lines[0], /give --force/);
  assert.equal((await main(['--spec', specs, '--out', out, '--force', '--generated-at', GENERATED_AT])).code, 0);

  const inRepo = await main(['--spec', specs, '--out', fileURLToPath(new URL('../tools/paper-aedt/out', import.meta.url))]);
  assert.equal(inRepo.code, 2);
  assert.match(inRepo.lines[0], /outside the repository/);

  writeFileSync(join(specs, 'c.json'), JSON.stringify({ ...compact(), slug: 'aedt-project-other', paper: { ...compact().paper, library_pdf: 'llama.pdf' } }));
  const duplicate = await main(['--spec', specs, '--check-only']);
  assert.equal(duplicate.code, 1);
  assert.match(duplicate.lines[0], /c\.json: paper\.library_pdf|share the id st00000030/);

  assert.equal((await main(['--spec', specs])).code, 2);
  assert.equal((await main(['--spec', specs, '--check-only', '--bogus'])).code, 2);
});

test('every retained paper spec builds with zero privacy hits', async () => {
  const result = await buildAll({ spec: SPECS, checkOnly: true, generatedAt: GENERATED_AT });
  assert.ok(result.models.length >= 1);
  const ids = result.models.map(model => Number(model.item.id.slice(2)));
  assert.ok(ids.every(id => id >= 20 && id <= 30));
  for (const model of result.models) {
    assert.equal(scanAedtPrivacy(model.text).length, 0, model.item.slug);
    assert.ok(model.item.description.endsWith(DISCLAIMER), model.item.slug);
  }
});
