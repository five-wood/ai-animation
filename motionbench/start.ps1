param([int]$Port=8790)
$ErrorActionPreference='Stop'
# Run in the directory containing the motionbench Python package.
Push-Location (Split-Path -Parent $PSScriptRoot)
try {
    Write-Host "MotionBench: http://127.0.0.1:$Port/"
    python -m motionbench.server --port $Port
    exit $LASTEXITCODE
} finally { Pop-Location }
