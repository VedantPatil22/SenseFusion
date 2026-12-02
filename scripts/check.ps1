# Quality gate: lint, format check and tests with coverage, always using the project venv.
# Usage (from the repo root):  powershell -ExecutionPolicy Bypass -File scripts\check.ps1 [-Fast]
#   -Fast  runs unit tests only (skips integration tests that read data/ or start the app).
param([switch]$Fast)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path $py)) { throw "Project venv not found at $py. See README 'Setup'." }

Push-Location $root
try {
    & $py -m ruff check .
    if ($LASTEXITCODE) { throw 'ruff check failed' }
    & $py -m ruff format --check .
    if ($LASTEXITCODE) { throw 'ruff format --check failed (run: .venv\Scripts\python -m ruff format .)' }
    $pytestArgs = @('--cov', '--cov-report=term-missing')
    if ($Fast) { $pytestArgs += @('-m', 'not integration') }
    & $py -m pytest @pytestArgs
    if ($LASTEXITCODE) { throw 'pytest failed' }
    Write-Host 'All checks passed.'
} finally {
    Pop-Location
}
