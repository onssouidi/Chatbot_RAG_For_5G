$ErrorActionPreference = 'Stop'
$workspace = Split-Path -Parent $PSScriptRoot
$server = Join-Path $workspace 'work\llama\llama-server.exe'
$model = Join-Path $workspace 'work\models\qwen2.5-0.5b-instruct-q4_k_m.gguf'
if (-not (Test-Path -LiteralPath $server) -or -not (Test-Path -LiteralPath $model)) {
    throw 'The llama.cpp runtime or Qwen model is missing from the workspace work folder.'
}
& $server --model $model --alias qwen2.5-0.5b-instruct --host 127.0.0.1 --port 8086 --ctx-size 8192 --parallel 1 --threads 4 --n-gpu-layers 0
exit $LASTEXITCODE

