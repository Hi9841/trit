# The benchmark of docs/benchmark-methodology.md, from start to report, in a plain terminal:
#
#   powershell -ExecutionPolicy Bypass -File bench\run.ps1                 all parts, first suite
#   powershell -ExecutionPolicy Bypass -File bench\run.ps1 -Only speed,words    only some of the parts
#   powershell -ExecutionPolicy Bypass -File bench\run.ps1 -Suite 2        the second suite, after a restart, another day
#   powershell -ExecutionPolicy Bypass -File bench\run.ps1 -Check          only the first phase: is all here?
#   powershell -ExecutionPolicy Bypass -File bench\run.ps1 -Plan           only the hours
#
# Ctrl+C stops it. The same command goes on: a session (at most about an hour) that was cut starts again.
# It needs no network, no variable, and no program that runs now. All results are in one file, <Out>\results.jsonl.
param(
    [ValidateSet(1, 2)][int]$Suite = 1,
    [string]$Root,          # the checkout with models\ and target\; default: the main checkout of this repository
    [string]$Files,         # the engines and models of the benchmark; default: <Root>\target\x100\arena
    [string]$Out,           # default: <Files>\result, for a dry run <Files>\dry
    [string]$Library,       # another trit_ffi.dll than that of the lock file; only for a dry run
    [string]$Only = '',     # parts of the plan, for example speed/cpu/parakeet-v3,words
    [int]$Dry = 0,          # a test of the whole run with this many clips for each case; its numbers are worth nothing
    [switch]$Check, [switch]$Plan, [switch]$SkipCheck
)
$ErrorActionPreference = 'Stop'
$bench = $PSScriptRoot
if (-not $Root) {
    # A worktree of git has a file .git with the place of the main checkout.
    $Root = Split-Path $bench
    $git = Join-Path $Root '.git'
    if (Test-Path $git -PathType Leaf) { $Root = ((Get-Content $git) -replace '^gitdir: ', '') -replace '[\\/]\.git[\\/]worktrees[\\/].*$', '' }
}
$Root = (Resolve-Path $Root).Path
if (-not $Files) { $Files = Join-Path $Root 'target\x100\arena' }
if (-not $Out) { $Out = Join-Path $Files $(if ($Dry) { 'dry' } else { 'result' }) }
$python = Join-Path $Root 'target\arena\env\Scripts\python.exe'
foreach ($place in $Files, $python) { if (-not (Test-Path $place)) { Write-Host "missing: $place"; exit 1 } }

foreach ($name in @(Get-ChildItem env: | Where-Object Name -Match '^(TRIT_|ARENA_|PYTHON|OMP_|MKL_|CUDA|WGPU_|HF_)' | ForEach-Object Name)) { Remove-Item "env:$name" }
$env:TRIT_ROOT = $Root; $env:ARENA_FILES = $Files; $env:PYTHONUTF8 = '1'; $env:PYTHONUNBUFFERED = '1'
$env:PATH = "$env:SystemRoot\System32;$env:SystemRoot;$env:SystemRoot\System32\Wbem;$env:SystemRoot\System32\WindowsPowerShell\v1.0"
$run = @($Out, '--suite', $Suite, '--dry', $Dry)
$lib = @(if ($Library) { '--library', (Resolve-Path $Library).Path })
$run += $lib
if ($Only) { $run += '--only', $Only }

Write-Host "Benchmark, suite $Suite$(if ($Dry) { ", a dry run with $Dry clips" }). Result: $Out\results.jsonl"
if ($Plan) { & $python "$bench\arena.py" plan @run; exit $LASTEXITCODE }
if (-not $SkipCheck) {
    & $python "$bench\arena.py" check @lib
    if ($LASTEXITCODE) { Write-Host 'Stopped before the first measurement.'; exit 1 }
}
if ($Check) { exit 0 }
& $python "$bench\arena.py" run @run
$ended = $LASTEXITCODE
& $python "$bench\arena_report.py" $Out
if ($LASTEXITCODE) { $ended = $LASTEXITCODE }
Write-Host "Report: $Out\report.md"
exit $ended
