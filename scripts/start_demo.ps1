param([string]$PythonExe)
$ErrorActionPreference = 'Stop'
$workspace = Split-Path -Parent $PSScriptRoot
$bundled = 'C:\Program Files\WindowsApps\OpenAI.CodexPrimaryRuntime.v26-1205-1369-0_26.1205.1369.0_x64__3k8sg7r9htsxt\dependencies\python\python.exe'
if (-not $PythonExe) {
    if (Test-Path -LiteralPath $bundled) {
        $PythonExe = $bundled
        $env:PYTHONPATH = Join-Path $workspace 'work\search_deps'
    } else {
        $PythonExe = 'python'
    }
}
$env:HF_HUB_OFFLINE = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
& $PythonExe (Join-Path $workspace 'src\demo.py')
exit $LASTEXITCODE

