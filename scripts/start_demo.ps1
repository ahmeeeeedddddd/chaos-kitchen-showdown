$ErrorActionPreference = "Stop"
Write-Host "Running pre-demo smoke check..." -ForegroundColor Cyan
python scripts/demo_smoke_check.py
if ($LASTEXITCODE -ne 0) {
    Write-Error "Smoke check failed. Resolve errors before starting demo."
    exit 1
}

Write-Host "Starting FastAPI backend on http://127.0.0.1:8000 ..." -ForegroundColor Green
$backend = Start-Process -FilePath "python" -ArgumentList "-m", "uvicorn", "backend.s5_server.api_server:app", "--port", "8000" -PassThru

Write-Host "Starting Vite frontend on http://localhost:8080 ..." -ForegroundColor Green
Push-Location interface
try {
    npm run dev
} finally {
    Pop-Location
    if ($backend -and !$backend.HasExited) {
        Stop-Process -Id $backend.Id -Force
    }
}
