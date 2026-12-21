# Run the tests in one command (see docs/TESTING_GUIDE.md).
#   .\run_tests.ps1               unit + integration (~35 s)
#   .\run_tests.ps1 -System       system tests with real models (~12 min)
#   .\run_tests.ps1 -All          everything
#   .\run_tests.ps1 -k ut05       extra arguments go straight to pytest
# Paths: set $env:UNDERSPEC_APP_DIR (folder with PIPELINE.py) / $env:UNDERSPEC_VENV to override the defaults.
# Only switches here: a positional parameter would swallow pytest arguments like --tb=line.
param(
    [switch]$System,
    [switch]$All
)

$venv = if ($env:UNDERSPEC_VENV) { $env:UNDERSPEC_VENV } else { "$HOME\venvs\underspec" }
$python = Join-Path $venv "Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Host "venv not found: $venv  (create it: docs/TESTING_GUIDE.md section 1.3)" -ForegroundColor Red
    exit 1
}
if (-not $env:UNDERSPEC_APP_DIR) { $env:UNDERSPEC_APP_DIR = "$HOME\Downloads\SHAPV5\SHAPV5" }
Write-Host "Testing code in: $env:UNDERSPEC_APP_DIR" -ForegroundColor Cyan

$marker = if ($All) { @() } elseif ($System) { @("-m", "system") } else { @("-m", "not system") }

# Using the venv's python directly is the same as activating it, and works from any folder
Push-Location $PSScriptRoot
try {
    & $python -m pytest @marker -v -rxXs @args
    $code = $LASTEXITCODE
} finally {
    Pop-Location
}
exit $code
