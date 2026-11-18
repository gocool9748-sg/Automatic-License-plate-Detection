# Runs anpr.py and starts it again whenever it exits (crash, lost GPU, ...).
# Started at boot by the scheduled task from install_windows.ps1.
param(
    [string]$Python = "",
    [string]$Config = ""
)

$Repo = Split-Path -Parent $PSScriptRoot
if (-not $Python) {
    $candidates = @("$Repo\awiros_venv\Scripts\python.exe", "$Repo\venv\Scripts\python.exe", "$Repo\.venv\Scripts\python.exe")
    $Python = ($candidates | Where-Object { Test-Path $_ } | Select-Object -First 1)
    if (-not $Python) { $Python = "python" }
}
if (-not $Config) { $Config = "$Repo\config\anpr.yaml" }

$LogDir = "$Repo\outputs\logs"
New-Item -ItemType Directory -Force $LogDir | Out-Null
$env:PYTHONUNBUFFERED = "1"
$delay = 5

while ($true) {
    $started = Get-Date
    Add-Content "$LogDir\service.log" "$(Get-Date -Format s) starting anpr.py"
    & $Python "$Repo\anpr.py" --config $Config --headless *>> "$LogDir\service_console.log"
    $code = $LASTEXITCODE
    $ran = ((Get-Date) - $started).TotalSeconds
    Add-Content "$LogDir\service.log" "$(Get-Date -Format s) anpr.py exited with code $code after $([int]$ran) s"
    if ($ran -gt 120) { $delay = 5 } else { $delay = [Math]::Min($delay * 2, 120) }
    Start-Sleep -Seconds $delay
}
