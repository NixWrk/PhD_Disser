# Однопоточная сборка того же подсчёта попаданий IV. Открывать проект MATLAB не нужно.
$ErrorActionPreference = 'Stop'
$root = Join-Path $PSScriptRoot 'private'
$src = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../../hidden_ct_20261215/motion_series/electric/occupancy.cpp')).Path
if ((Get-FileHash -LiteralPath $src).Hash -ne '18a4e3d5f2702de8767786ccaed6f2f6a06278687f88b75ae5a11434e19a5f54') {
    throw 'occupancy.cpp SHA-256'
}
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'MSVC x64' }
$vc = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
New-Item -ItemType Directory -Force -Path $root | Out-Null
Push-Location -LiteralPath $root
try {
    $env:TMP = $root
    $env:TEMP = $root
    $env:CL = ''
    $env:_CL_ = ''
    $env:VARS_VII = $vc
    $env:SOURCE_VII = $src
    # Без /openmp, с исключённой отметкой времени. Файлы компоновки остаются здесь.
    & cmd.exe /d /c 'call "%VARS_VII%" >nul && cl.exe /nologo /std:c++17 /EHsc /O2 /fp:precise /LD /Brepro "%SOURCE_VII%" /Fooccupancy.obj /Feoccupancy7.dll /link /INCREMENTAL:NO /Brepro'
    if ($LASTEXITCODE) { throw 'serial build' }
    $sha = (Get-FileHash -LiteralPath 'occupancy7.dll').Hash.ToLowerInvariant()
    Set-Content -LiteralPath 'occupancy7.sha256' -Value $sha -Encoding ascii
    Write-Output $sha
} finally {
    Pop-Location
}
