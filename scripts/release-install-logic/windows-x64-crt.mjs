import { execFileSync } from 'node:child_process';
import { readFileSync, readdirSync, statSync } from 'node:fs';
import path from 'node:path';
import { deflateRawSync } from 'node:zlib';

const FILES = Object.freeze(['msvcp140.dll', 'vcruntime140.dll', 'vcruntime140_1.dll']);
const CRT_FOLDER = 'Microsoft.VC143.CRT';
const REDISTRIBUTION = 'https://learn.microsoft.com/en-us/visualstudio/releases/2022/redistribution#visual-c-runtime-files';
const INSTALL_REQUIREMENT = 'Install Visual Studio 2022 Build Tools with the MSVC v143 x64/x86 build tools on the packaging computer.';
const DEFINE = 'METACLAW_WINDOWS_X64_CRT';
export const WINDOWS_X64_CRT_DEFINE_INPUT = `<define:${DEFINE}>`;

function visualStudio2022Roots() {
  if (process.platform !== 'win32') throw Error('Windows x64 CRT packaging requires a Windows build computer.');
  const programFiles = process.env['ProgramFiles(x86)'] || process.env.ProgramFiles || 'C:/Program Files (x86)';
  const vswhere = path.join(programFiles, 'Microsoft Visual Studio', 'Installer', 'vswhere.exe');
  try {
    return execFileSync(vswhere, ['-products', '*', '-version', '[17.0,18.0)', '-property', 'installationPath', '-utf8'],
      { encoding: 'utf8', windowsHide: true, timeout: 15_000 }).split(/\r?\n/).map(line => line.trim()).filter(Boolean);
  } catch (error) {
    throw Error(`Could not locate Visual Studio 2022 through its installer. ${INSTALL_REQUIREMENT}`, { cause: error });
  }
}

function versionOrder(a, b) {
  return b.version.localeCompare(a.version, 'en', { numeric: true }) || a.folder.localeCompare(b.folder, 'en');
}

function assertX64Dll(bytes, file) {
  if (bytes.length >= 64 && bytes.toString('ascii', 0, 2) === 'MZ') {
    const pe = bytes.readUInt32LE(60);
    if (pe >= 64 && pe + 26 <= bytes.length && bytes.readUInt32LE(pe) === 0x4550
        && bytes.readUInt16LE(pe + 4) === 0x8664 && (bytes.readUInt16LE(pe + 22) & 0x2000)
        && bytes.readUInt16LE(pe + 24) === 0x20b) return;
  }
  throw Error(`Expected an x64 PE32+ CRT DLL: ${file}`);
}

export function loadWindowsX64Crt(installationRoots = visualStudio2022Roots()) {
  const candidates = installationRoots.flatMap(installation => {
    const redist = path.join(installation, 'VC', 'Redist', 'MSVC');
    if (!statSync(redist, { throwIfNoEntry: false })?.isDirectory()) return [];
    return readdirSync(redist, { withFileTypes: true })
      .filter(entry => entry.isDirectory() && /^14\.\d+\.\d+(?:\.\d+)?$/.test(entry.name))
      .map(({ name: version }) => ({ version, folder: path.join(redist, version, 'x64', CRT_FOLDER) }));
  }).sort(versionOrder);
  const source = candidates.find(({ folder }) => FILES.every(name =>
    statSync(path.join(folder, name), { throwIfNoEntry: false })?.isFile()));
  if (!source) throw Error(`Visual Studio 2022 did not supply a complete x64 ${CRT_FOLDER} redist. ${INSTALL_REQUIREMENT}`);

  const files = [];
  const payload = FILES.map(name => {
    const file = path.join(source.folder, name);
    const original = readFileSync(file);
    assertX64Dll(original, file);
    const compressed = deflateRawSync(original, { level: 9 });
    files.push({ name, bytes: original.length, deflatedBytes: compressed.length });
    return { name, data: compressed.toString('base64') };
  });
  return {
    payload,
    provenance: { vendor: 'Microsoft', component: 'Visual Studio 2022 VC143 x64 CRT',
      redist: `VC/Redist/MSVC/${source.version}/x64/${CRT_FOLDER}`, redistribution: REDISTRIBUTION, files },
  };
}

export function selectWindowsX64Crt(distribution = process.env.METACLAW_WINDOWS_CRT_SOURCE ?? 'system') {
  if (distribution === 'application-local') return loadWindowsX64Crt();
  if (distribution !== 'system') throw Error('Expected METACLAW_WINDOWS_CRT_SOURCE to be application-local or system.');
  return {
    payload: undefined,
    provenance: { source: 'system-prerequisite', vendor: 'Microsoft', architecture: 'x64',
      url: 'https://aka.ms/vs/17/release/vc_redist.x64.exe', files: [] },
  };
}

export function windowsX64CrtDefines(entry, payload) {
  if (path.basename(entry) !== 'install.ts') return {};
  return { [DEFINE]: payload === undefined ? 'undefined' : JSON.stringify(payload) };
}
