$ErrorActionPreference = "Stop"
$Python = ".\.venv\Scripts\python.exe"
$env:PLAYWRIGHT_BROWSERS_PATH = Join-Path $PSScriptRoot ".playwright-browsers"
$env:HF_HOME = Join-Path $PSScriptRoot ".cache\huggingface"
$env:TRANSFORMERS_CACHE = Join-Path $env:HF_HOME "hub"
& $Python collect_and_annotate.py --count 150
if ($LASTEXITCODE -ne 0) { throw "Image collection and annotation failed" }
& $Python -m unittest discover -s tests -v
if ($LASTEXITCODE -ne 0) { throw "Tests failed" }
& $Python train.py --annotations data/annotations.json --epochs 30 --batch-size 4 --size 384
if ($LASTEXITCODE -ne 0) { throw "Training failed" }
& $Python llm_auditor.py --coco data/annotations.json --metrics metrics.json
if ($LASTEXITCODE -ne 0) { throw "Auditor demonstration failed" }
