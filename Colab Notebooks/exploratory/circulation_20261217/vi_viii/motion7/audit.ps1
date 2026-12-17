# Только чтение. В выводе нет путей и имён учётных записей.
$ErrorActionPreference = 'Stop'
foreach ($row in Get-Content -LiteralPath (Join-Path $PSScriptRoot 'pilot.sha256')) {
    $expected, $name = $row -split '  '
    $hash = (Get-FileHash -LiteralPath (Join-Path $PSScriptRoot $name)).Hash
    if ($expected -ne $hash) { throw "pilot SHA-256 $name" }
}
$root = Join-Path $PSScriptRoot 'private'
$files = @(Get-ChildItem -LiteralPath $root -Recurse -File)
$mat = @($files | Where-Object { $_.Extension -eq '.mat' })
$bytes = ($files | Measure-Object -Property Length -Sum).Sum
# По 39 состояний на опору, минус три отказа. Две квадратуры и 12 регионов.
if (($mat.Count -ne 396) -or ($bytes -ge 8000000000)) { throw 'incomplete MAT set or disk limit' }
$entries = foreach ($f in $mat) {
    $acl = Get-Acl -LiteralPath $f.FullName
    if ($acl.AreAccessRulesProtected -or @($acl.Access | Where-Object {
        -not $_.IsInherited -or $_.AccessControlType -eq 'Deny'
    }).Count -or -not $acl.Access.Count) {
        throw "ACL $($f.Name)"
    }
    $digest = (Get-FileHash -LiteralPath $f.FullName).Hash.ToLowerInvariant()
    "$digest  $($f.Directory.Name)/$($f.Name)"
}
$sorted = [string[]]$entries
[Array]::Sort($sorted, [StringComparer]::Ordinal)
$raw = [Text.Encoding]::UTF8.GetBytes([string]::Join("`n", $sorted) + "`n")
[PSCustomObject]@{
    Files = $mat.Count
    BytesPrivate = $bytes
    MAT_SHA256 = [Convert]::ToHexString([Security.Cryptography.SHA256]::HashData($raw)).ToLowerInvariant()
}
