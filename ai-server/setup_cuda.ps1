<#
.SYNOPSIS
    Sets up PyTorch with NVIDIA CUDA GPU support for the Chess Assistant AI Server.
.DESCRIPTION
    Checks nvidia-smi and Python, creates/uses ai-server\.venv (or falls back to system Python
    when -UseSystemPython is passed), installs PyTorch with CUDA 12.4 wheels, and verifies
    torch.cuda.is_available() and GPU device detection.
#>
param(
    [switch]$UseSystemPython
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvDir = Join-Path $ScriptDir ".venv"

Write-Host "=== Chess Assistant PyTorch CUDA Setup ===" -ForegroundColor Cyan

# 1. Check NVIDIA GPU / nvidia-smi
Write-Host "`n[1/4] Checking NVIDIA GPU (nvidia-smi)..." -ForegroundColor Yellow
$nvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($null -ne $nvidiaSmi) {
    & nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
} else {
    Write-Warning "nvidia-smi not found. CUDA GPU acceleration may not be available (will fall back to CPU)."
}

# 2. Check Python
Write-Host "`n[2/4] Checking Python installation..." -ForegroundColor Yellow
$pythonCmd = Get-Command python -ErrorAction SilentlyContinue
if ($null -eq $pythonCmd) {
    $pythonCmd = Get-Command py -ErrorAction SilentlyContinue
}
if ($null -eq $pythonCmd) {
    Write-Error "Python 3.10+ is required but was not found in PATH. Install Python from https://www.python.org/downloads/."
    exit 1
}
& $pythonCmd.Source --version

# 3. Create / select Python environment
$targetPython = $pythonCmd.Source
if (-not $UseSystemPython) {
    Write-Host "`n[3/4] Setting up virtual environment at $VenvDir..." -ForegroundColor Yellow
    if (-not (Test-Path $VenvDir)) {
        & $pythonCmd.Source -m venv $VenvDir
    }
    $venvPython = Join-Path $VenvDir "Scripts\python.exe"
    if (Test-Path $venvPython) {
        $targetPython = $venvPython
    } else {
        Write-Warning "Could not locate $venvPython; falling back to system Python."
    }
} else {
    Write-Host "`n[3/4] Using system Python ($targetPython)..." -ForegroundColor Yellow
}

# 4. Install PyTorch with CUDA
Write-Host "`n[4/4] Installing PyTorch with CUDA support..." -ForegroundColor Yellow
& $targetPython -m pip install --upgrade pip
& $targetPython -m pip install torch --index-url https://download.pytorch.org/whl/cu124

# Verify CUDA availability
Write-Host "`n=== Verifying PyTorch CUDA Installation ===" -ForegroundColor Cyan
& $targetPython -c @"
import torch
cuda_ok = torch.cuda.is_available()
print(f'PyTorch version : {torch.__version__}')
print(f'CUDA available  : {cuda_ok}')
if cuda_ok:
    print(f'GPU device      : {torch.cuda.get_device_name(0)}')
    print(f'CUDA version    : {torch.version.cuda}')
else:
    print('Running on CPU (no CUDA GPU detected by PyTorch).')
"@

Write-Host "`nSetup complete! Start the server with:" -ForegroundColor Green
Write-Host "  `"$targetPython`" `"$(Join-Path $ScriptDir 'server.py')`"" -ForegroundColor White
