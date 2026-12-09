"""Small PowerShell flat-record output boundary, read by the canonical codec.

Windows inspection helpers emit only named scalar columns; no arbitrary object
graphs, properties, methods or constructors are serialized. This is source text
for owned scripts, never executed during module import.
"""

FLAT_RECORD_WRITER = r'''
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
'''

# Shared source projection for closed nested records in owned PowerShell tools.
# It only accepts dictionaries, arrays and explicit scalar types; no arbitrary
# property getters, object constructors, YAML tags or serialization callbacks.
DATA_DOCUMENT_WRITER = FLAT_RECORD_WRITER + r'''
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
'''
