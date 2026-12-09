param(
    [Parameter(Mandatory = $true)][string]$FilePath,
    [ValidateSet('Sign', 'Verify')][string]$Mode = 'Sign',
    [string]$ReportPath = '',
    [string]$PublicCertificatePath = '',
    [string]$NodeExecutable = 'node'
)
$ErrorActionPreference = 'Stop'
Import-Module Microsoft.PowerShell.Security, PKI -ErrorAction Stop
$artifact = Get-Item -LiteralPath $FilePath
if ($artifact.PSIsContainer -or $artifact.Extension -ne '.exe' -or
    ($artifact.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
    throw 'Signing requires a regular Windows EXE.'
}
$sdkRoot = Join-Path ${env:ProgramFiles(x86)} 'Windows Kits/10/bin'
$signTool = Get-ChildItem -LiteralPath $sdkRoot -Directory |
    Where-Object { $_.Name -match '^\d+\.\d+\.\d+\.\d+$' } |
    Sort-Object { [version]$_.Name } -Descending |
    ForEach-Object { Join-Path $_.FullName 'x64/signtool.exe' } |
    Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
if (!$signTool) { throw 'Windows SDK x64 SignTool is required.' }

# This is a signing identity only. Never install it into a trust store.
$friendlyName = 'MetaClaw Installer Self-Signing'
$certificates = @(Get-ChildItem -Path Cert:\CurrentUser\My |
    Where-Object { $_.FriendlyName -eq $friendlyName -and $_.Subject -eq 'CN=MetaClaw' -and
        $_.Issuer -eq $_.Subject -and $_.HasPrivateKey -and
        $_.NotBefore -le (Get-Date) -and $_.NotAfter -gt (Get-Date) })
if ($certificates.Count -gt 1) { throw 'Multiple active MetaClaw signing identities found; select one before signing.' }
if ($certificates.Count -eq 0) {
    if ($Mode -eq 'Verify') { throw 'The local MetaClaw signing identity is unavailable.' }
    $certificate = New-SelfSignedCertificate -Type CodeSigningCert -Subject 'CN=MetaClaw' `
        -FriendlyName $friendlyName -CertStoreLocation Cert:\CurrentUser\My `
        -Provider 'Microsoft Software Key Storage Provider' -KeyAlgorithm RSA -KeyLength 3072 `
        -HashAlgorithm SHA256 -KeyUsage DigitalSignature -KeyExportPolicy NonExportable `
        -NotAfter (Get-Date).AddYears(3)
} else { $certificate = $certificates[0] }

if ($Mode -eq 'Sign') {
    $before = Get-AuthenticodeSignature -LiteralPath $artifact.FullName
    if ($before.Status -ne 'NotSigned') { throw 'Refusing to replace an existing or invalid signature; sign an unsigned copy.' }
    # The store identifier is passed internally; neither it nor native verbose
    # output is printed. No private key is exported or placed in this checkout.
    $nativeOutput = & $signTool sign /q /s My /sha1 $certificate.Thumbprint /fd SHA256 `
        /tr 'http://timestamp.digicert.com' /td SHA256 $artifact.FullName 2>&1
    if ($LASTEXITCODE -ne 0) { throw 'Authenticode signing or RFC 3161 timestamping failed; artifact is not publishable.' }
}

$signature = Get-AuthenticodeSignature -LiteralPath $artifact.FullName
if (!$signature.SignerCertificate -or !$signature.TimeStamperCertificate -or
    [Convert]::ToBase64String($signature.SignerCertificate.RawData) -ne [Convert]::ToBase64String($certificate.RawData)) {
    throw 'The artifact lacks the expected MetaClaw signature and timestamp.'
}
if ($signature.Status -notin @('Valid', 'NotTrusted', 'UnknownError')) {
    throw "Authenticode verification rejected the artifact: $($signature.Status)."
}
$ErrorActionPreference = 'Continue'
$verificationOutput = (& $signTool verify /debug /pa /all $artifact.FullName 2>&1 | Out-String)
$verificationExit = $LASTEXITCODE
$ErrorActionPreference = 'Stop'
# A self-signed root is deliberately not Windows-trusted. Accept precisely that
# chain failure, while refusing altered files, invalid signatures and timestamps.
$untrustedRoot = $verificationOutput -match '0x800[bB]0109|A certificate chain processed, but terminated in a root'
$oneError = $verificationOutput -match 'Number of errors:\s+1\s'
if ($verificationExit -ne 0 -and
    !($verificationExit -eq 1 -and $untrustedRoot -and $oneError -and
      $verificationOutput -notmatch '0x80096010|0x80096004|0x800[bB]0101|0x800[bB]010c')) {
    throw 'SignTool did not verify the signature with only the expected untrusted-root result.'
}
if ($PublicCertificatePath) {
    $publicPath = [IO.Path]::GetFullPath($PublicCertificatePath)
    [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($publicPath)) | Out-Null
    Export-Certificate -Cert $certificate -FilePath $publicPath -Type CERT -Force | Out-Null
}
# Signing/verification has completed above. This helper only formats those fixed
# fields using the same owned YAML codec as the release readers.
$receiptArgs = @((Join-Path $PSScriptRoot 'signing-receipt.mjs'),
    [DateTime]::UtcNow.ToString('yyyy-MM-ddTHH:mm:ss.fffZ'), $artifact.FullName,
    ((Get-Item -LiteralPath $artifact.FullName).Length).ToString(),
    $signature.Status.ToString(), $verificationExit.ToString(),
    $(if ($ReportPath) { [IO.Path]::GetFullPath($ReportPath) } else { '-' }))
[Console]::OutputEncoding = New-Object Text.UTF8Encoding($false)
& $NodeExecutable @receiptArgs
if ($LASTEXITCODE -ne 0) { throw 'Could not retain the verified signing receipt.' }
