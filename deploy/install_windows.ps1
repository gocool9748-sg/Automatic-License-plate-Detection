# Install anpr.py as a Windows scheduled task that starts at boot (before
# anyone logs in) and is restarted if it ever stops.
#
# Run in an ADMINISTRATOR PowerShell from the project folder:
#   powershell -ExecutionPolicy Bypass -File deploy\install_windows.ps1
#   powershell -ExecutionPolicy Bypass -File deploy\install_windows.ps1 -Python C:\path\to\python.exe
#
# Remove:  Unregister-ScheduledTask -TaskName ANPR-Gate -Confirm:$false
# Logs:    outputs\logs\ (anpr_<camera>.log, service.log)
param(
    [string]$Python = "",
    [string]$User = "SYSTEM"
)

$Repo = Split-Path -Parent $PSScriptRoot
$Wrapper = "$Repo\deploy\run_forever.ps1"
$argList = "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$Wrapper`""
if ($Python) { $argList += " -Python `"$Python`"" }

$action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument $argList -WorkingDirectory $Repo
$trigger = New-ScheduledTaskTrigger -AtStartup
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit ([TimeSpan]::Zero) -RestartCount 999 -RestartInterval (New-TimeSpan -Minutes 1) `
    -StartWhenAvailable -MultipleInstances IgnoreNew
$principal = New-ScheduledTaskPrincipal -UserId $User -LogonType ServiceAccount -RunLevel Highest

Register-ScheduledTask -TaskName "ANPR-Gate" -Action $action -Trigger $trigger -Settings $settings `
    -Principal $principal -Description "ANPR main gate (all cameras) - see docs/ANPR.md" -Force | Out-Null
Start-ScheduledTask -TaskName "ANPR-Gate"
Write-Host "Installed and started task ANPR-Gate. Logs: $Repo\outputs\logs"
