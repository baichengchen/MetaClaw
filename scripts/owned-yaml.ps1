# Own-data adapter. Parsing is delegated to the canonical Python/Node codec.
# The primitive carrier below is data only: no expression or object deserializer.
$script:MetaClawYamlBridgeRoot = $PSScriptRoot

# BEGIN GENERATED METACLAW YAML DATA WRITER

function ConvertTo-MetaClawYamlScalar($Value) {
    if ($null -eq $Value) { return 'null' }
    if ($Value -is [bool]) { return $Value.ToString().ToLowerInvariant() }
    if ($Value -is [byte] -or $Value -is [int16] -or $Value -is [uint16] -or
        $Value -is [int32] -or $Value -is [uint32] -or $Value -is [int64] -or $Value -is [uint64]) {
        return $Value.ToString([Globalization.CultureInfo]::InvariantCulture)
    }
    if ($Value -is [datetime]) { $Value = $Value.ToString('o') }
    if ($Value -isnot [string]) { throw 'Only flat scalar inspection fields are supported' }
    $encoded = [Text.StringBuilder]::new()
    [void]$encoded.Append('"')
    foreach ($character in $Value.ToCharArray()) {
        $codepoint = [int]$character
        if ($codepoint -eq 34) { [void]$encoded.Append('\"') }
        elseif ($codepoint -eq 92) { [void]$encoded.Append('\\') }
        elseif ($codepoint -lt 32 -or $codepoint -eq 133 -or $codepoint -eq 8232 -or $codepoint -eq 8233) {
            [void]$encoded.Append(('\u{0:x4}' -f $codepoint))
        } else { [void]$encoded.Append($character) }
    }
    [void]$encoded.Append('"')
    return $encoded.ToString()
}
function ConvertTo-MetaClawYamlRecords([object[]]$Records) {
    if ($Records.Count -eq 0) { Write-Output '[]'; return }
    foreach ($record in $Records) {
        Write-Output '-'
        foreach ($property in $record.PSObject.Properties) {
            if ($property.Name -notmatch '^[A-Za-z][A-Za-z0-9_]*$') { throw 'Unsupported inspection field name' }
            Write-Output ('  ' + $property.Name + ': ' + (ConvertTo-MetaClawYamlScalar $property.Value))
        }
    }
}

function Add-MetaClawYamlNode($Value, [int]$Depth, [Text.StringBuilder]$Builder, [ref]$Nodes) {
    $Nodes.Value += 1
    if ($Depth -gt 64 -or $Nodes.Value -gt 1000000) { throw 'YAML data limit exceeded' }
    $indent = '  ' * $Depth
    if ($Value -is [Collections.IDictionary]) {
        if ($Value.Count -eq 0) { [void]$Builder.AppendLine($indent + '{}'); return }
        foreach ($key in $Value.Keys) {
            if ($key -isnot [string]) { throw 'YAML record keys must be strings' }
            [void]$Builder.AppendLine($indent + (ConvertTo-MetaClawYamlScalar $key) + ':')
            Add-MetaClawYamlNode $Value[$key] ($Depth + 1) $Builder $Nodes
        }
    } elseif ($Value -is [Array] -or $Value -is [Collections.IList]) {
        if ($Value.Count -eq 0) { [void]$Builder.AppendLine($indent + '[]'); return }
        foreach ($item in $Value) {
            [void]$Builder.AppendLine($indent + '-')
            Add-MetaClawYamlNode $item ($Depth + 1) $Builder $Nodes
        }
    } else {
        if ($Value -is [double] -or $Value -is [single]) {
            if ([double]::IsNaN($Value) -or [double]::IsInfinity($Value)) { throw 'Nonfinite YAML data is forbidden' }
            $scalar = $Value.ToString('R', [Globalization.CultureInfo]::InvariantCulture)
            if ($scalar -notmatch '[.eE]') { $scalar += '.0' }
        } else { $scalar = ConvertTo-MetaClawYamlScalar $Value }
        [void]$Builder.AppendLine($indent + $scalar)
    }
    if ($Builder.Length -gt 16777216) { throw 'YAML document is too large' }
}
function ConvertTo-MetaClawYamlDocument($Value) {
    $builder = [Text.StringBuilder]::new()
    $nodes = 0
    Add-MetaClawYamlNode $Value 0 $builder ([ref]$nodes)
    $document = $builder.ToString().Replace("`r`n", "`n")
    if ([Text.UTF8Encoding]::new($false, $true).GetByteCount($document) -gt 16777216) {
        throw 'YAML document is too large'
    }
    return $document
}
# END GENERATED METACLAW YAML DATA WRITER

function Read-MetaClawPrimitiveNode([string[]]$Lines, [ref]$Index, [int]$Depth = 0) {
    if ($Depth -gt 64 -or $Index.Value -ge $Lines.Count -or $Index.Value -gt 1000000) { throw 'Invalid primitive data bounds' }
    $line = $Lines[$Index.Value]; $Index.Value += 1
    if (!$line.Length) { throw 'Empty primitive frame' }
    $body = $line.Substring(1)
    switch -CaseSensitive ($line.Substring(0, 1)) {
        'N' { if ($body) { throw 'Invalid null frame' }; return $null }
        'B' { if ($body -notin @('0', '1')) { throw 'Invalid boolean frame' }; return ($body -eq '1') }
        'S' { return [Text.UTF8Encoding]::new($false, $true).GetString([Convert]::FromBase64String($body)) }
        'I' {
            if ($body -cnotmatch '^-?(0|[1-9][0-9]*)$') { throw 'Invalid integer frame' }
            $integer = [Numerics.BigInteger]::Parse($body, [Globalization.CultureInfo]::InvariantCulture)
            if ($integer -ge [int64]::MinValue -and $integer -le [int64]::MaxValue) { return [int64]$integer }
            return $integer
        }
        'F' {
            if ($body -cnotmatch '^-?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?$') { throw 'Invalid float frame' }
            $number = [double]::Parse($body, [Globalization.CultureInfo]::InvariantCulture)
            if ([double]::IsNaN($number) -or [double]::IsInfinity($number)) { throw 'Nonfinite frame' }
            return $number
        }
        { $_ -ceq 'A' -or $_ -ceq 'M' } {
            if ($body -cnotmatch '^(0|[1-9][0-9]*)$' -or [long]$body -gt 1000000) { throw 'Invalid container frame' }
            $count = [int]$body
            if ($line.StartsWith('A')) {
                $items = [Collections.Generic.List[object]]::new()
                for ($i = 0; $i -lt $count; $i++) { $items.Add((Read-MetaClawPrimitiveNode $Lines $Index ($Depth + 1))) }
                return ,$items.ToArray()
            }
            $mapping = [Collections.Generic.Dictionary[string,object]]::new([StringComparer]::Ordinal)
            for ($i = 0; $i -lt $count; $i++) {
                $key = Read-MetaClawPrimitiveNode $Lines $Index ($Depth + 1)
                if ($key -isnot [string] -or $mapping.ContainsKey($key)) { throw 'Invalid or duplicate primitive key' }
                $mapping.Add($key, (Read-MetaClawPrimitiveNode $Lines $Index ($Depth + 1)))
            }
            return ,$mapping
        }
        default { throw 'Unknown primitive frame' }
    }
}

function ConvertFrom-MetaClawYamlDocument {
    param([Parameter(Mandatory)][AllowEmptyString()][string]$Text, [string]$PythonCommand, [string[]]$PythonPrefix = @())
    if ([Text.Encoding]::UTF8.GetByteCount($Text) -gt 16777216) { throw 'YAML document is too large' }
    $savedEncoding = $OutputEncoding
    try {
        $OutputEncoding = [Text.UTF8Encoding]::new($false)
        if ($PythonCommand) {
            $lines = @($Text | & $PythonCommand @PythonPrefix -I -B -S (Join-Path $script:MetaClawYamlBridgeRoot 'owned-yaml-bridge.py') decode)
        } else {
            $lines = @($Text | & (Get-Command node -ErrorAction Stop).Source (Join-Path $script:MetaClawYamlBridgeRoot 'owned-yaml-bridge.mjs') decode)
        }
        if ($LASTEXITCODE -ne 0 -or $lines.Count -lt 2 -or $lines[0] -cne 'metaclaw.powershell-data/1') { throw 'Canonical YAML decoder rejected the document' }
    } finally { $OutputEncoding = $savedEncoding }
    $index = 1
    $value = Read-MetaClawPrimitiveNode $lines ([ref]$index)
    if ($index -ne $lines.Count) { throw 'Trailing primitive data' }
    return ,$value
}

function Read-MetaClawYamlState([string]$Path, [switch]$ImportLegacy) {
    if (Test-Path -LiteralPath $Path) {
        $item = Get-Item -LiteralPath $Path -Force
        if ($item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -or $item.Length -gt 16777216) { throw 'Unsafe or oversized current state' }
        $record = ConvertFrom-MetaClawYamlDocument -Text ([IO.File]::ReadAllText($Path, [Text.Encoding]::UTF8))
        if ($record -isnot [Collections.IDictionary] -or $record.Count -ne 2 -or $record.schema -cne 'metaclaw.launcher-state/2' -or $record.payload -isnot [Collections.IDictionary]) { throw 'Invalid current launcher state' }
        return $record.payload
    }
    $original = [IO.Path]::ChangeExtension($Path, '.json')
    if ($ImportLegacy -and (Test-Path -LiteralPath $original)) {
        $item = Get-Item -LiteralPath $original -Force
        if ($item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -or $item.Length -gt 16777216) { throw 'Unsafe or oversized original state' }
        $record = ConvertFrom-MetaClawYamlDocument -Text ([IO.File]::ReadAllText($original, [Text.Encoding]::UTF8))
        if ($record -isnot [Collections.IDictionary]) { throw 'Invalid original launcher state' }
        return $record
    }
    return $null
}

function Write-MetaClawYamlState([string]$Path, [Collections.IDictionary]$Value) {
    if ([IO.Path]::GetExtension($Path) -cne '.yaml') { throw 'Current state requires .yaml' }
    if (Test-Path -LiteralPath $Path) {
        $item = Get-Item -LiteralPath $Path -Force
        if ($item.PSIsContainer -or ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) { throw 'State destination must be regular' }
    }
    $text = ConvertTo-MetaClawYamlDocument @{ schema = 'metaclaw.launcher-state/2'; payload = $Value }
    $temporary = "$Path.$PID.$([Guid]::NewGuid().ToString('N')).tmp"
    try {
        [IO.File]::WriteAllText($temporary, $text, [Text.UTF8Encoding]::new($false))
        if ([IO.File]::Exists($Path)) { [IO.File]::Replace($temporary, $Path, [NullString]::Value) }
        else { [IO.File]::Move($temporary, $Path) }
    } finally { if ([IO.File]::Exists($temporary)) { [IO.File]::Delete($temporary) } }
}

function Invoke-MetaClawYamlRequest([string]$Uri, [hashtable]$Headers = @{}, [int]$TimeoutSec = 15) {
    $requestHeaders = @{}
    foreach ($key in $Headers.Keys) { $requestHeaders[$key] = $Headers[$key] }
    $requestHeaders['Accept'] = 'application/yaml'
    $response = Invoke-WebRequest -Uri $Uri -Headers $requestHeaders -TimeoutSec $TimeoutSec -UseBasicParsing
    if ([string]$response.Headers['Content-Type'] -notmatch '^application/yaml(?:\s*;|$)') { throw 'Owned endpoint did not return application/yaml' }
    return ConvertFrom-MetaClawYamlDocument -Text ([string]$response.Content)
}
