param([string]$PythonExe)
$ErrorActionPreference = 'Stop'
$launcher = Join-Path $PSScriptRoot 'scripts\start_demo.ps1'
if ($PythonExe) {
    & $launcher -PythonExe $PythonExe
} else {
    & $launcher
}
exit $LASTEXITCODE
