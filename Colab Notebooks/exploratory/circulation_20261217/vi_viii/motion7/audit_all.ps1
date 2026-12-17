# Для совместной проверки исходного набора и двух отдельных серий У1.
$ErrorActionPreference = 'Stop'
foreach ($row in Get-Content -LiteralPath (Join-Path $PSScriptRoot 'pilot.sha256')) {
    $expected, $name = $row -split '  '
    if ((Get-FileHash -LiteralPath (Join-Path $PSScriptRoot $name)).Hash -ne $expected) {
        throw "pilot SHA-256 $name"
    }
}
$root = Join-Path $PSScriptRoot 'private'
$all = @(Get-ChildItem -LiteralPath $root -Recurse -File)
$size = ($all | Measure-Object -Property Length -Sum).Sum
if ($size -ge 8000000000) { throw 'disk limit' }
Write-Output "bytes $size"
$hashes = @{base=@(); xy7=@(); expanded=@()}
foreach ($f in $all) {
    if ($f.Extension -ne '.mat') { continue }
    $acl = Get-Acl -LiteralPath $f.FullName
    if ($acl.AreAccessRulesProtected -or @($acl.Access | Where-Object {
        -not $_.IsInherited -or $_.AccessControlType -eq 'Deny'
    }).Count -or -not $acl.Access.Count) {
        throw "ACL $($f.Name)"
    }
    $group = $f.Directory.Parent.Name
    if ($group -eq 'private') { $group = 'base' }
    if (-not $hashes.ContainsKey($group)) { throw 'unregistered file' }
    $digest = (Get-FileHash -LiteralPath $f.FullName).Hash.ToLowerInvariant()
    $hashes[$group] += "$digest  $($f.Directory.Name)/$($f.Name)"
}
$counts = @{base=396; xy7=40; expanded=42}
foreach ($key in 'base','xy7','expanded') {
    $sorted = [string[]]$hashes[$key]
    if ($sorted.Count -ne $counts[$key]) { throw "MAT count $key" }
    [Array]::Sort($sorted, [StringComparer]::Ordinal)
    $raw = [Text.Encoding]::UTF8.GetBytes([string]::Join("`n", $sorted) + "`n")
    $hash = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($raw)).ToLowerInvariant()
    if ($key -eq 'base' -and $hash -ne 'd714cb5965137ca28fde35a4faee55b7576c4567616e036682d1a303aedfbd5c') {
        throw 'original VII inputs changed'
    }
    Write-Output "$key $($sorted.Count) $hash"
}
