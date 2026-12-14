param([ValidateSet("free","box","part1","part2")][string]$Mode="free")
$ErrorActionPreference='Stop'
$env:E05_CODE=$PSScriptRoot
$colab=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../..'))
$env:E04_ROOT=Join-Path $colab '.notebook-runs/eit_september_20261214'
if (!$env:EIT_EIDORS -or !(Test-Path -LiteralPath (Join-Path $env:EIT_EIDORS 'eidors/eidors_startup.m'))){throw 'Set EIT_EIDORS to the directory containing eidors/'}
$root=Join-Path $env:E04_ROOT 'e05'
$null=[IO.Directory]::CreateDirectory($root)
$env:MATLAB_PREFDIR=Join-Path $root "prefs_$Mode"
$log=Join-Path $root "$Mode-$(Get-Date -Format yyyyMMddTHHmmss).log"
if((Test-Path -LiteralPath $log) -or (Test-Path -LiteralPath (Join-Path $root $Mode))){throw 'Results already exist'}
Push-Location -LiteralPath $root
try {
    $job="e05_sweep('$Mode')"
    if ($Mode -eq 'part1') { $job='e05_forward(1)' }
    if ($Mode -eq 'part2') { $job='e05_forward(2)' }
    matlab -wait -logfile $log -batch "root=getenv('E04_ROOT');code=getenv('E05_CODE');parent=fileparts(code);addpath(code,parent,fullfile(parent,'e04'));maxNumCompThreads(4);set(0,'DefaultFigureVisible','off');addpath(fullfile(root,'arc','PrepareSTLModel'));pstl_setup_eidors(getenv('EIT_EIDORS'));eidors_msg('log_level',1);$job"
    if($LASTEXITCODE){throw 'MATLAB failed'}
} finally {
    Pop-Location
}
