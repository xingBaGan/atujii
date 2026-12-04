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
    [string]$OrtVersion = "1.23.2",
    [string]$HfEndpoint = $(if ($env:HF_ENDPOINT) { $env:HF_ENDPOINT } else { "https://huggingface.co" }),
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

# 3. ONNX Runtime DLL
if (-not $SkipRuntime) {
    $pkgName = if ($Runtime -eq "gpu") { "onnxruntime-win-x64-gpu-$OrtVersion" } else { "onnxruntime-win-x64-$OrtVersion" }
    $zipUrl  = "https://github.com/microsoft/onnxruntime/releases/download/v$OrtVersion/$pkgName.zip"
    $zipPath = Join-Path $RuntimeDir "$pkgName.zip"
    $dllPath = Join-Path $RuntimeDir "onnxruntime.dll"

    if (-not (Test-Path $dllPath)) {
        Download-File $zipUrl $zipPath
        Write-Host "[extract] $zipPath -> $RuntimeDir" -ForegroundColor Cyan
        Expand-Archive -Path $zipPath -DestinationPath $RuntimeDir -Force
        Copy-Item -Force (Join-Path $RuntimeDir "$pkgName\lib\*.dll") $RuntimeDir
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
