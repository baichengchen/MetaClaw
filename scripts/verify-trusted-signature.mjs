import { spawnSync } from 'node:child_process';
import { X509Certificate } from 'node:crypto';
import { closeSync, fstatSync, openSync, readSync } from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { parseArgs } from 'node:util';

// The PE security data directory is a file offset, including for PE32+.
// Read only the headers and WIN_CERTIFICATE entries, never the whole installer.
export function readEmbeddedSignatures(file) {
  const fd = openSync(file, 'r');
  try {
    const size = fstatSync(fd).size;
    function read(offset, length) {
      if (offset + length > size) throw new Error('Truncated PE image');
      const buffer = Buffer.alloc(length);
      if (readSync(fd, buffer, 0, length, offset) !== length) throw new Error('Incomplete PE read');
      return buffer;
    }
    const dos = read(0, 64);
    if (dos.toString('ascii', 0, 2) !== 'MZ') throw new Error('Missing DOS header');
    const peOffset = dos.readUInt32LE(60);
    const pe = read(peOffset, 24);
    if (pe.readUInt32LE(0) !== 0x4550) throw new Error('Missing PE header');
    const optional = read(peOffset + pe.length, pe.readUInt16LE(20));
    const directories = new Map([[0x10b, 96], [0x20b, 112]]).get(optional.readUInt16LE());
    if (!directories) throw new Error('Unknown PE optional header');
    if (optional.readUInt32LE(directories - 4) < 5) return [];
    const offset = optional.readUInt32LE(directories + 4 * 8);
    const length = optional.readUInt32LE(directories + 4 * 8 + 4);
    if (offset === 0 && length === 0) return [];
    if (!offset || offset % 8 || !length || length > 16 * 1024 * 1024) {
      throw new Error('Invalid PE certificate table');
    }
    const table = read(offset, length);
    const signatures = [];
    for (let pos = 0; pos < table.length;) {
      const entrySize = table.readUInt32LE(pos);
      const next = pos + Math.ceil(entrySize / 8) * 8;
      if (entrySize <= 8 || next > length || signatures.length >= 16 ||
          table.readUInt16LE(pos + 4) !== 0x200 || table.readUInt16LE(pos + 6) !== 2) {
        throw new Error('Unsupported WIN_CERTIFICATE entry');
      }
      signatures.push(table.subarray(pos + 8, pos + entrySize));
      pos = next;
    }
    return signatures;
  } finally {
    closeSync(fd);
  }
}

// /tw accepts legacy Authenticode countersignatures too. Ask Crypt32 to
// verify the RFC 3161 token against these exact SignerInfo signature bytes.
// The native trust verdict still comes from SignTool under Authenticode policy.
const inspectCms = String.raw`
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Security
Add-Type -Namespace MetaClaw -Name Timestamp -MemberDefinition @'
    [DllImport("crypt32.dll")]
    public static extern bool CryptVerifyTimeStampSignature(
        byte[] token, uint tokenSize, byte[] data, uint dataSize, IntPtr extraStore,
        out IntPtr context, IntPtr signer, IntPtr store);
    [DllImport("crypt32.dll")]
    public static extern void CryptMemFree(IntPtr context);
    // Prefixes from CRYPT_TIMESTAMP_CONTEXT and CRYPT_TIMESTAMP_INFO (wincrypt.h).
    [StructLayout(LayoutKind.Sequential)]
    struct Context { public uint Size; public IntPtr Encoded, Info; }
    [StructLayout(LayoutKind.Sequential)]
    struct Blob { public uint Size; public IntPtr Data; }
    [StructLayout(LayoutKind.Sequential)]
    struct Algorithm { public IntPtr Oid; public Blob Parameters; }
    [StructLayout(LayoutKind.Sequential)]
    struct Info {
        public uint Version; public IntPtr Policy; public Algorithm Algorithm;
        public Blob Imprint, SerialNumber;
        public System.Runtime.InteropServices.ComTypes.FILETIME Time;
    }
    public static DateTime TokenTime(IntPtr context) {
        Context ctx = (Context)Marshal.PtrToStructure(context, typeof(Context));
        Info info = (Info)Marshal.PtrToStructure(ctx.Info, typeof(Info));
        long ticks = ((long)info.Time.dwHighDateTime << 32) | (uint)info.Time.dwLowDateTime;
        return DateTime.FromFileTime(ticks);
    }
'@
$results = [Collections.Generic.List[object]]::new()
$roots = [Security.Cryptography.X509Certificates.X509Store]::new('AuthRoot', 'LocalMachine')
$roots.Open('ReadOnly, OpenExistingOnly')
function Read-Signature([byte[]]$bytes) {
    if ($results.Count -ge 16) { throw 'Too many embedded signatures' }
    $cms = [Security.Cryptography.Pkcs.SignedCms]::new()
    $cms.Decode($bytes)
    if ($cms.ContentInfo.ContentType.Value -ne '1.3.6.1.4.1.311.2.1.4' -or $cms.SignerInfos.Count -ne 1) {
        throw 'Expected one Authenticode signer per SignedData'
    }
    $signer = $cms.SignerInfos[0]
    $leaf = $signer.Certificate
    if (!$leaf) { throw 'Missing embedded signer certificate' }
    $attrs = $signer.UnsignedAttributes
    $tokens = @($attrs | Where-Object { $_.Oid.Value -in '1.3.6.1.4.1.311.3.3.1', '1.2.840.113549.1.9.16.2.14' })
    $validToken = $false
    if ($tokens.Count -eq 1 -and $tokens[0].Values.Count -eq 1 -and $signer.CounterSignerInfos.Count -eq 0) {
        $token = $tokens[0].Values[0].RawData
        $data = $signer.GetSignature()
        $ctx = [IntPtr]::Zero
        try {
            $validToken = [MetaClaw.Timestamp]::CryptVerifyTimeStampSignature(
                $token, $token.Length, $data, $data.Length, [IntPtr]::Zero, [ref]$ctx, [IntPtr]::Zero, [IntPtr]::Zero)
            if ($validToken) { $timestamp = [MetaClaw.Timestamp]::TokenTime($ctx) }
        } finally {
            if ($ctx -ne [IntPtr]::Zero) { [MetaClaw.Timestamp]::CryptMemFree($ctx) }
        }
    }
    $chain = [Security.Cryptography.X509Certificates.X509Chain]::new()
    try {
        # SignTool performs Authenticode and revocation verification. Identify
        # the public root at the signed time, including for now-expired leaves.
        $chain.ChainPolicy.RevocationMode = 'NoCheck'
        if ($validToken) { $chain.ChainPolicy.VerificationTime = $timestamp }
        $null = $chain.ChainPolicy.ApplicationPolicy.Add([Security.Cryptography.Oid]::new('1.3.6.1.5.5.7.3.3'))
        $chain.ChainPolicy.ExtraStore.AddRange($cms.Certificates)
        $validPath = $chain.Build($leaf)
        $last = $chain.ChainElements.Count - 1
        $publicRoot = $false
        if ($validPath -and $last -gt 0) {
            $rootDer = $chain.ChainElements[$last].Certificate.GetRawCertDataString()
            $publicRoot = $roots.Certificates.GetRawCertDataString() -ccontains $rootDer
        }
        $results.Add([pscustomobject]@{
            publisher = $leaf.GetNameInfo('SimpleName', $false)
            certificate = [Convert]::ToBase64String($leaf.RawData)
            publicRoot = $publicRoot
            rfc3161 = $validToken
        })
    } finally {
        $chain.Dispose()
    }
    foreach ($nested in $attrs) {
        if ($nested.Oid.Value -eq '1.3.6.1.4.1.311.2.4.1') {
            foreach ($value in $nested.Values) { Read-Signature $value.RawData }
        }
    }
}
try {
    foreach ($entry in (ConvertFrom-Json -InputObject ([Console]::In.ReadToEnd()))) {
        Read-Signature ([Convert]::FromBase64String($entry))
    }
    ConvertTo-Json -InputObject $results.ToArray() -Compress
} finally {
    $roots.Close()
}
`;

const nativeOptions = { encoding: 'utf8', windowsHide: true, timeout: 120_000, maxBuffer: 2 * 1024 * 1024 };

function inspectSigners(entries) {
  if (entries.length === 0) return [];
  const powershell = path.join(process.env.SystemRoot, 'System32/WindowsPowerShell/v1.0/powershell.exe');
  const command = Buffer.from(inspectCms, 'utf16le').toString('base64');
  const result = spawnSync(powershell, ['-NoLogo', '-NoProfile', '-NonInteractive', '-EncodedCommand', command], {
    ...nativeOptions, input: JSON.stringify(entries.map(bytes => bytes.toString('base64'))),
  });
  if (result.error || result.status !== 0) throw new Error('Windows could not inspect the embedded Authenticode signature');
  return JSON.parse(result.stdout).map(({ certificate, ...signer }) => {
    const leaf = new X509Certificate(Buffer.from(certificate, 'base64'));
    return { ...signer, selfSigned: leaf.subject === leaf.issuer && leaf.verify(leaf.publicKey) };
  });
}

export function classifySignature({ output, exitCode, signers, expectedPublisher }) {
  const refuse = reason => ({ status: 'untrusted', reason });
  const lines = output.replace(/\r/g, '');
  if (signers.length === 0 && exitCode === 1 && /^SignTool Error: No signature found\.?\s*$/im.test(lines)) {
    return { status: 'unsigned', reason: 'No embedded Authenticode signature' };
  }
  const errors = lines.match(/^SignTool Error:/gim) ?? [];
  const soleRootError = errors.length === 1 && /^Number of errors:[ \t]+1[ \t]*$/im.test(lines) &&
    /SignTool Error: A certificate chain processed, but terminated in a root certificate which is not trusted by the trust provider\./i.test(lines.replace(/\s+/g, ' '));
  if (signers.length === 1 && signers[0].selfSigned &&
      ((exitCode === 0 && errors.length === 0) || (exitCode === 1 && soleRootError))) {
    return { status: 'self_signed', reason: 'The publisher certificate is self-signed' };
  }
  if (exitCode !== 0) return refuse(`SignTool verification returned ${exitCode}`);
  if (!expectedPublisher?.trim() || !signers.length) return refuse('Missing publisher or embedded signature');
  if (signers.some(signer => signer.publisher !== expectedPublisher)) return refuse('Unexpected publisher');
  if (signers.some(signer => signer.publicRoot !== true || signer.selfSigned !== false)) return refuse('Missing public issuer chain');
  if (signers.some(signer => signer.rfc3161 !== true)) return refuse('Missing or invalid RFC 3161 timestamp');

  // Current English Windows SDK output contains a section for each /all
  // signature and final counters. An unknown format or missing section fails.
  const summary = /^Number of signatures successfully verified:[ \t]+(\d+)[ \t]*$/im.exec(lines);
  if (Number(summary?.[1]) !== signers.length || !/^Number of warnings:[ \t]+0[ \t]*$/im.test(lines) ||
      !/^Number of errors:[ \t]+0[ \t]*$/im.test(lines) || /^SignTool (?:Error|Warning):/im.test(lines)) {
    return refuse('Incomplete or unsuccessful SignTool summary');
  }
  const sections = lines.split(/^Signature Index:[ \t]+/im).slice(1);
  if (sections.length !== signers.length) return refuse('SignTool and embedded signature counts differ');
  for (const [index, section] of sections.entries()) {
    const chain = /^Signing Certificate Chain:[ \t]*\n([\s\S]*?)^The signature is timestamped:[ \t]+\S[^\n]*\n/im.exec(section);
    const subjects = chain ? [...chain[1].matchAll(/^[ \t]+Issued to:[ \t]+(.+?)\s*$/gim)] : [];
    const ordinal = /^(\d+)(?:[ \t]+\([^\n]*\))?[ \t]*\n/.exec(section);
    if (Number(ordinal?.[1]) !== index || subjects.length < 2 || subjects.at(-1)[1] !== expectedPublisher ||
        !/^Timestamp Verified by:[ \t]*\n\s*Issued to:[ \t]+\S/im.test(section)) {
      return refuse('Incomplete signing chain, leaf publisher or verified timestamp in SignTool output');
    }
  }
  return { status: 'trusted_public', publisher: expectedPublisher, signatures: signers.length };
}

export function verifyTrustedSignature(file, signtool, expectedPublisher) {
  if (process.platform !== 'win32' || !signtool || !path.isAbsolute(signtool) || !expectedPublisher?.trim()) {
    throw new Error('Verification requires Windows, an absolute SignTool path and an expected publisher');
  }
  const target = path.resolve(file);
  const result = spawnSync(signtool, ['verify', '/pa', '/all', '/tw', '/v', target], nativeOptions);
  if (result.error || result.signal) throw new Error('SignTool failed to run to completion');
  return classifySignature({
    output: `${result.stdout}\n${result.stderr}`, exitCode: result.status,
    signers: inspectSigners(readEmbeddedSignatures(target)), expectedPublisher,
  });
}

if (process.argv[1] && pathToFileURL(path.resolve(process.argv[1])).href === import.meta.url) {
  try {
    const { values, positionals } = parseArgs({
      options: { signtool: { type: 'string' }, 'expected-publisher': { type: 'string' } }, allowPositionals: true,
    });
    if (positionals.length !== 1) throw new Error('Expected exactly one signed executable path');
    const verdict = verifyTrustedSignature(positionals[0], values.signtool, values['expected-publisher']);
    console.log(JSON.stringify(verdict));
    process.exitCode = verdict.status === 'trusted_public' ? 0 : 1;
  } catch (error) {
    console.error(JSON.stringify({ status: 'untrusted', reason: error.message }));
    process.exitCode = 1;
  }
}
