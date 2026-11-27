param(
  [string]$ProjectRoot = "C:\Users\HP\company-chatbot"
)
$ErrorActionPreference = "Stop"

$Source = $PSScriptRoot
$Target = Join-Path $ProjectRoot "scientific-pdf-service"
if (!(Test-Path $ProjectRoot)) { throw "Project root not found: $ProjectRoot" }

# The previous attempt used Python 3.15 because `py -3` selects the newest
# installed Python. These pinned dependencies have compatible Windows wheels
# for Python 3.12, so require that interpreter explicitly.
$Launcher = Get-Command py -ErrorAction SilentlyContinue
if (!$Launcher) { throw "Python Launcher 'py' was not found. Install Python 3.12 (64-bit) with the Python Launcher, then retry." }
& py -3.12 --version
if ($LASTEXITCODE -ne 0) {
  throw "Python 3.12 was not found. Install Python 3.12 (64-bit), then rerun this installer. Do not use Python 3.15 for this package."
}

$Stamp = Get-Date -Format "yyyyMMdd-HHmmss"
$Backup = Join-Path $ProjectRoot "backups\phase2-python312-$Stamp"
New-Item -ItemType Directory -Path $Backup -Force | Out-Null

# Preserve the prior service folder, including its .env and any local data.
if (Test-Path $Target) {
  Copy-Item $Target (Join-Path $Backup "scientific-pdf-service") -Recurse -Force
} else {
  New-Item -ItemType Directory -Path $Target -Force | Out-Null
}

# Refresh only package-managed source files. Preserve local .env and data.
$Preserve = @(".venv", "data", ".env", "__pycache__", ".pytest_cache")
Get-ChildItem -LiteralPath $Source -Force |
  Where-Object { $Preserve -notcontains $_.Name } |
  ForEach-Object { Copy-Item $_.FullName $Target -Recurse -Force }

if (!(Test-Path (Join-Path $Target ".env"))) {
  Copy-Item (Join-Path $Target ".env.example") (Join-Path $Target ".env")
}

# Rebuild the virtual environment with the explicitly selected interpreter.
$Venv = Join-Path $Target ".venv"
if (Test-Path $Venv) { Remove-Item $Venv -Recurse -Force }
& py -3.12 -m venv $Venv
if ($LASTEXITCODE -ne 0) { throw "Python 3.12 virtual environment creation failed." }

$VenvPython = Join-Path $Venv "Scripts\python.exe"
& $VenvPython --version
if ($LASTEXITCODE -ne 0) { throw "Could not run the Python 3.12 virtual environment." }

& $VenvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw "pip upgrade failed." }

# Fail rather than silently compiling large native packages from source.
& $VenvPython -m pip install --only-binary=:all: -r (Join-Path $Target "requirements.txt")
if ($LASTEXITCODE -ne 0) {
  throw "Dependency installation failed. The installer requires compatible Python 3.12 Windows wheels; original service backup is at $Backup."
}

Push-Location $Target
try {
  & $VenvPython -m pytest -q
  if ($LASTEXITCODE -ne 0) { throw "Phase 2 tests failed. Backup: $Backup" }
} finally { Pop-Location }

Write-Host ""
Write-Host "4SightAI Phase 2 installed with Python 3.12." -ForegroundColor Green
Write-Host "Service: $Target"
Write-Host "Backup: $Backup"
Write-Host "Existing .env, data, Node backend, MongoDB and PDFs were preserved."
Write-Host ""
Write-Host "Start with:"
Write-Host "cd `"$Target`""
Write-Host ".\.venv\Scripts\Activate.ps1"
Write-Host "uvicorn app.main:app --host 127.0.0.1 --port 8100"
