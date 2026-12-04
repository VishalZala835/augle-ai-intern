param([switch]$UseCuda)

$ErrorActionPreference = "Stop"
$Python = ".\.venv\Scripts\python.exe"
$env:HF_HOME = Join-Path $PSScriptRoot ".cache\huggingface"
$env:TRANSFORMERS_CACHE = Join-Path $env:HF_HOME "hub"
if (-not (Test-Path $Python)) {
    py -3.12 -m venv .venv
}
if (-not (Test-Path $Python)) { throw "Could not create Python 3.12 virtual environment" }

function Install-Group([string]$Name, [string[]]$Packages, [string]$Index = "https://pypi.org/simple", [string]$ExtraIndex = "") {
    Write-Host "Installing group: $Name"
    $pipArgs = @("-m", "pip", "install", "--retries", "10", "--timeout", "60", "--index-url", $Index)
    if ($ExtraIndex) { $pipArgs += @("--extra-index-url", $ExtraIndex) }
    $pipArgs += $Packages
    & $Python @pipArgs
    if ($LASTEXITCODE -ne 0) { throw "Install failed for '$Name'. Rerun this script after network access recovers; pip skips already satisfied pins." }
}

# Use official PyTorch wheel indexes. CUDA 12.4 is opt-in because its Windows
# wheel is about 2.51 GB; PyTorch 2.5.1 supports CPython 3.12.
$HasNvidia = $false
try { nvidia-smi -L *> $null; $HasNvidia = ($LASTEXITCODE -eq 0) } catch { $HasNvidia = $false }
if ($HasNvidia -and $UseCuda) {
    Install-Group "PyTorch CUDA 12.4" @("torch==2.5.1", "torchvision==0.20.1", "numpy==2.1.3", "Pillow==11.0.0") "https://download.pytorch.org/whl/cu124" "https://pypi.org/simple"
} else {
    if ($HasNvidia) { Write-Host "Using CPU PyTorch to avoid the 2.51 GB CUDA wheel. Pass -UseCuda to opt into CUDA 12.4." }
    Install-Group "PyTorch CPU" @("torch==2.5.1", "torchvision==0.20.1", "numpy==2.1.3", "Pillow==11.0.0") "https://download.pytorch.org/whl/cpu" "https://pypi.org/simple"
}
& $Python -c "import torch, torchvision; print('PyTorch', torch.__version__, 'torchvision', torchvision.__version__, 'CUDA available:', torch.cuda.is_available())"
if ($LASTEXITCODE -ne 0) { throw "PyTorch import verification failed" }
$CudaAvailable = (& $Python -c "import torch; print(int(torch.cuda.is_available()))")
if ($UseCuda -and $HasNvidia -and $CudaAvailable -ne "1") {
    Write-Host "CUDA runtime is unavailable in this Python environment; switching to official CPU wheels."
    Install-Group "PyTorch CPU fallback" @("torch==2.5.1", "torchvision==0.20.1", "numpy==2.1.3", "Pillow==11.0.0") "https://download.pytorch.org/whl/cpu" "https://pypi.org/simple"
    & $Python -c "import torch, torchvision; print('PyTorch CPU fallback:', torch.__version__, torchvision.__version__, 'CUDA available:', torch.cuda.is_available())"
    if ($LASTEXITCODE -ne 0) { throw "PyTorch CPU fallback verification failed" }
}

Install-Group "Core image and data" @("numpy==2.1.3", "opencv-python-headless==4.10.0.84", "Pillow==11.0.0", "scipy==1.14.1", "requests==2.32.3", "tqdm==4.67.1", "jsonschema==4.23.0")
Install-Group "Browser and foundation model" @("playwright==1.49.1", "transformers==4.46.3", "accelerate==1.1.1")
$env:PLAYWRIGHT_BROWSERS_PATH = Join-Path $PSScriptRoot ".playwright-browsers"
& $Python -m playwright install chromium
if ($LASTEXITCODE -ne 0) { throw "Playwright Chromium install failed" }
Install-Group "RAG, tracking, and LLM" @("sentence-transformers==3.3.1", "tensorboard==2.18.0", "openai==1.55.3")

& $Python -c "import cv2, numpy, PIL, requests, tqdm, transformers, sentence_transformers, tensorboard, openai; print('All dependency groups imported successfully')"
if ($LASTEXITCODE -ne 0) { throw "Final dependency import verification failed" }
Write-Host "All pinned dependency groups installed and verified."
