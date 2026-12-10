<#
 Start llama.cpp's llama-server for the classifier (model loaded once, shared by all callers).

 Usage:
   .\scripts\run_llama_server.ps1                          # defaults: bf16 model (original precision), 8 slots, 8 threads
   .\scripts\run_llama_server.ps1 -Model F:\models\qwen2.5-1.5b-instruct-q4_k_m.gguf    # the 4-bit file instead
   .\scripts\run_llama_server.ps1 -Parallel 4 -Threads 8   # fewer slots
   .\scripts\run_llama_server.ps1 -Gpu                     # offload all layers (needs a CUDA/Vulkan build)

 Then run the classifier service against it:
   $env:CLASSIFIER_BACKEND="server"; $env:CLASSIFIER_LLM_URL="http://127.0.0.1:8080/v1"
   uvicorn services.classifier_api:app --port 8000

 Settings that matter
   -Parallel  slots = requests decoded simultaneously. The weights are shared; each slot only adds its KV cache.
   -CtxPerSlot context tokens per slot. A line prompt is ~500 tokens plus ~120 generated; 1024 is enough.
   -Threads   CPU threads for generation. Leave a few cores for the API; do not exceed physical cores.
#>
param(
    [string]$LlamaDir = $(if ($env:LLAMA_CPP_DIR) { $env:LLAMA_CPP_DIR } else { "F:\llama.cpp\bin" }),
    [string]$Model    = $(if ($env:LLAMA_MODEL)   { $env:LLAMA_MODEL }   else { "F:\models\qwen2.5-1.5b-instruct-bf16.gguf" }),
    [int]$Port = 8080,
    [int]$Parallel = 8,
    [int]$CtxPerSlot = 1024,
    [int]$Threads = 8,
    [switch]$Gpu
)
$exe = Join-Path $LlamaDir "llama-server.exe"
if (-not (Test-Path $exe))   { throw "llama-server.exe not found in $LlamaDir (set -LlamaDir or LLAMA_CPP_DIR)" }
if (-not (Test-Path $Model)) { throw "model file not found: $Model (set -Model or LLAMA_MODEL)" }

$argsList = @("-m", $Model, "--host", "127.0.0.1", "--port", $Port,
              "-np", $Parallel, "-c", ($CtxPerSlot * $Parallel), "-t", $Threads,
              "--alias", [System.IO.Path]::GetFileNameWithoutExtension($Model))
if ($Gpu) { $argsList += @("-ngl", "99") }
Write-Host "llama-server: $Parallel slot(s) x $CtxPerSlot ctx, $Threads threads, port $Port"
& $exe @argsList
