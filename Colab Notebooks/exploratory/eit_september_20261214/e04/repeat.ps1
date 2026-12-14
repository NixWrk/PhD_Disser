# Из каталога E04. Ранее полученные результаты не перезаписываются.
$ErrorActionPreference = 'Stop'
if (!$env:EIT_EIDORS) { throw 'Set EIT_EIDORS to the EIDORS installation path' }
$env:E04_CODE = $PSScriptRoot
$colab = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../..'))
$env:E04_ROOT = Join-Path $colab '.notebook-runs/eit_september_20261214'
$private = Join-Path $env:E04_ROOT 'e04'
$variants = @('united_exact','split_exact','fat_exact','united_old','united_cold','fat_cold','united_box','fat_box')
foreach ($variant in $variants) {
    if (Test-Path -LiteralPath (Join-Path $private $variant)) { throw "Existing calculation $variant" }
}
Push-Location -LiteralPath $PSScriptRoot
try {
    foreach ($script in @('freeze.py','fat_map.py','fat_test.py')) {
        python -X utf8 -B $script
        if ($LASTEXITCODE) { throw $script }
    }
    $env:MATLAB_PREFDIR = Join-Path $private 'prefs_repeat'
    $log = Join-Path $private 'repeat.log'
    Set-Location -LiteralPath $private
    matlab -wait -logfile $log -batch "root=getenv('E04_ROOT');code=getenv('E04_CODE');addpath(code,fileparts(code));maxNumCompThreads(6);set(0,'DefaultFigureVisible','off');addpath(fullfile(root,'arc','PrepareSTLModel'));pstl_setup_eidors(getenv('EIT_EIDORS'));eidors_msg('log_level',1);e04_run('united','exact');e04_run('split','exact');e04_run('fat','exact');e04_run('united','old');e04_run('united','cold');e04_run('fat','cold');e04_run('united','box');e04_run('fat','box');"
    if ($LASTEXITCODE) { throw 'MATLAB failed' }
    Set-Location -LiteralPath $PSScriptRoot
    foreach ($script in @('results.py','omitted.py')) {
        python -X utf8 -B $script --out (Join-Path $private 'tables')
        if ($LASTEXITCODE) { throw $script }
    }
} finally {
    Pop-Location
}
