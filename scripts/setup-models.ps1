<#
.SYNOPSIS
    Downloads SigLIP 2 NaFlex ONNX weights and ONNX Runtime for Windows (GPU/CPU).

.DESCRIPTION
    Fetches the verified `siglip2-base-patch16-naflex-v1` contract files:
      - Vision encoder (NaFlex dynamic aspect ratio): onnx-community/siglip2-base-patch16-naflex-ONNX
      - Text encoder + tokenizer:                     listlessbird/siglip2-base-patch16-naflex-text-onnx
      - ONNX Runtime DLL (CUDA GPU or CPU/DirectML):  microsoft/onnxruntime

.EXAMPLE
    # Default FP16 weights + Windows CUDA GPU ONNX Runtime
    .\scripts\setup-models.ps1

.EXAMPLE
    # Use China mirror (hf-mirror.com) and CPU/DirectML runtime
    $env:HF_ENDPOINT = "https://hf-mirror.com"
    .\scripts\setup-models.ps1 -Quant fp16 -Runtime cpu
#>
param(
    [ValidateSet("fp16", "fp32", "int8")]
    [string]$Quant = "fp16",

    [ValidateSet("gpu", "cpu")]
    [string]$Runtime = "gpu",

    [string]$ModelDir = ".\models\siglip2-base-patch16-naflex-v1",
    [string]$RuntimeDir = ".\runtime\onnxruntime",
    [string]$OrtVersion = "1.25.1",
    [string]$HfEndpoint = $(if ($env:HF_ENDPOINT) { $env:HF_ENDPOINT } else { "https://huggingface.co" }),
    [ValidateSet("", "wd-eva02-large-tagger-v3", "wd-swinv2-tagger-v3", "wd-v1-4-moat-tagger-v2", "wd-v1-4-convnext-tagger-v2", "wd-v1-4-convnextv2-tagger-v2")]
    [string]$WdModel = "",
    [string]$WdModelDir = ".\models\wd-tagger",
    [switch]$SkipRuntime
)

$ErrorActionPreference = "Stop"
$HfEndpoint = $HfEndpoint.TrimEnd("/")

function Download-File {
    param([string]$Url, [string]$Dest)
    $parent = Split-Path -Parent $Dest
    if ($parent -and -not (Test-Path $parent)) {
        New-Item -ItemType Directory -Force -Path $parent | Out-Null
    }
    if (Test-Path $Dest) {
        Write-Host "[skip] already exists: $Dest" -ForegroundColor DarkGray
        return
    }
    Write-Host "[download] $Url -> $Dest" -ForegroundColor Cyan
    if (Get-Command curl.exe -ErrorAction SilentlyContinue) {
        & curl.exe -fL --retry 3 --progress-bar -o "$Dest.part" "$Url"
        if ($LASTEXITCODE -ne 0) { throw "curl failed downloading $Url" }
        Move-Item -Force "$Dest.part" "$Dest"
    } else {
        Invoke-WebRequest -Uri $Url -OutFile "$Dest.part" -UseBasicParsing
        Move-Item -Force "$Dest.part" "$Dest"
    }
}

Write-Host "=== Atujii SigLIP 2 NaFlex Setup (Windows) ===" -ForegroundColor Green
Write-Host "  Model dir   : $ModelDir"
Write-Host "  Quantization: $Quant"
Write-Host "  HF endpoint : $HfEndpoint"

$visionRepo = "onnx-community/siglip2-base-patch16-naflex-ONNX"
$textRepo   = "listlessbird/siglip2-base-patch16-naflex-text-onnx"

switch ($Quant) {
    "fp32" {
        $visionOnnx = "vision_model.onnx"
        $visionData = "vision_model.onnx_data"
        $textOnnx   = "text_model.onnx"
    }
    "int8" {
        # NaFlex vision repo publishes q4/fp16/fp32; pair q4 vision with int8 text for low-RAM hosts
        $visionOnnx = "vision_model_q4.onnx"
        $visionData = "vision_model_q4.onnx_data"
        $textOnnx   = "text_model_int8.onnx"
    }
    default {
        $visionOnnx = "vision_model_fp16.onnx"
        $visionData = "vision_model_fp16.onnx_data"
        $textOnnx   = "text_model_fp16.onnx"
    }
}

# 1. Tokenizer + Text Encoder
Download-File "$HfEndpoint/$textRepo/resolve/main/tokenizer.json" (Join-Path $ModelDir "tokenizer.json")
Download-File "$HfEndpoint/$textRepo/resolve/main/$textOnnx" (Join-Path $ModelDir $textOnnx)

# 2. NaFlex Vision Encoder (.onnx + companion .onnx_data must stay in the same directory)
$onnxSubdir = Join-Path $ModelDir "onnx"
Download-File "$HfEndpoint/$visionRepo/resolve/main/onnx/$visionOnnx" (Join-Path $onnxSubdir $visionOnnx)
Download-File "$HfEndpoint/$visionRepo/resolve/main/onnx/$visionData" (Join-Path $onnxSubdir $visionData)

# 3. ONNX Runtime DLL (from official Microsoft NuGet package registry)
if (-not $SkipRuntime) {
    $nugetPkg = if ($Runtime -eq "gpu") { "microsoft.ml.onnxruntime.gpu.windows" } else { "microsoft.ml.onnxruntime" }
    $nupkgUrl = "https://api.nuget.org/v3-flatcontainer/$nugetPkg/$OrtVersion/$nugetPkg.$OrtVersion.nupkg"
    $zipPath  = Join-Path $RuntimeDir "$nugetPkg.$OrtVersion.zip"
    $extractDir = Join-Path $RuntimeDir "_ort_extract"
    $dllPath  = Join-Path $RuntimeDir "onnxruntime.dll"

    if (-not (Test-Path $dllPath)) {
        Download-File $nupkgUrl $zipPath
        Write-Host "[extract] $zipPath -> $RuntimeDir" -ForegroundColor Cyan
        if (Test-Path $extractDir) { Remove-Item -Recurse -Force $extractDir }
        Expand-Archive -Path $zipPath -DestinationPath $extractDir -Force
        Copy-Item -Force (Join-Path $extractDir "runtimes\win-x64\native\*.dll") $RuntimeDir
        Remove-Item -Recurse -Force $extractDir
        Remove-Item -Force $zipPath
    } else {
        Write-Host "[skip] ONNX Runtime DLL already exists: $dllPath" -ForegroundColor DarkGray
    }

    $absDll = (Resolve-Path $dllPath).Path.Replace("\", "/")
    Write-Host ""
    Write-Host "Setup complete! Set in config.toml [ai]:" -ForegroundColor Green
    Write-Host "  onnx_model_dir = `"$($ModelDir.Replace('\', '/'))`""
    Write-Host "  onnx_runtime_dylib_path = `"$absDll`""
    Write-Host "Then verify with: cargo run -p atujii-node -- doctor"
}

# 4. Optional WD14 / WD-v3 ONNX Tagger
if ($WdModel) {
    $wdSources = @{
        "wd-eva02-large-tagger-v3"     = @{ repo = "SmilingWolf/wd-eva02-large-tagger-v3"; onnx = "model.onnx"; csv = "selected_tags.csv" }
        "wd-swinv2-tagger-v3"          = @{ repo = "SmilingWolf/wd-swinv2-tagger-v3";      onnx = "model.onnx"; csv = "selected_tags.csv" }
        "wd-v1-4-moat-tagger-v2"       = @{ repo = "honmo/wd14-collection";                onnx = "wd-v1-4-moat-tagger-v2.onnx"; csv = "wd-v1-4-moat-tagger-v2.csv" }
        "wd-v1-4-convnext-tagger-v2"   = @{ repo = "honmo/wd14-collection";                onnx = "wd-v1-4-convnext-tagger-v2.onnx"; csv = "wd-v1-4-convnext-tagger-v2.csv" }
        "wd-v1-4-convnextv2-tagger-v2" = @{ repo = "honmo/wd14-collection";                onnx = "wd-v1-4-convnextv2-tagger-v2.onnx"; csv = "wd-v1-4-convnextv2-tagger-v2.csv" }
    }
    $src = $wdSources[$WdModel]
    $wdOnnxDest = Join-Path $WdModelDir "$WdModel.onnx"
    $wdCsvDest  = Join-Path $WdModelDir "$WdModel.csv"
    Download-File "$HfEndpoint/$($src.repo)/resolve/main/$($src.onnx)" $wdOnnxDest
    Download-File "$HfEndpoint/$($src.repo)/resolve/main/$($src.csv)" $wdCsvDest
    Write-Host ""
    Write-Host "WD Tagger ready! Enable in config.toml [ai.wd_tagger]:" -ForegroundColor Green
    Write-Host "  enabled = true"
    Write-Host "  model_dir = `"$($WdModelDir.Replace('\', '/'))`""
    Write-Host "Then tag existing images with: atujii-node tag-wd"
}
