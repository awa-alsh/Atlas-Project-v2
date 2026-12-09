# Keeps the unattended jobs alive. Starts nothing that is already running.
#
# -Mode engine (default): the research engine of spec V2.0.16
#     python -m atlas research discover ...                 stop file: research\engine\STOP
#     this script                                           stop file: research\engine\STOP_WATCHDOG
#     report: research\engine\REPORT.md                     logs: research\engine\logs
#
# -Mode screen (default): the autonomous idea loop and the validation of what passes it
#     python -m atlas research auto ...                     stop file: research\screen\STOP
#     python -m atlas report validate-screen --watch ...    stop file: research\screen\STOP_VALIDATE
#     python -m atlas report book --every 20                stop file: research\screen\STOP_BOOK
#     this script                                           stop file: research\screen\STOP_WATCHDOG
#
# -Mode search: the earlier continuous search and its report refresh (stopped by spec V1.5.6)
#     python -m atlas research local --resume ...           stop file: research\discovery\STOP
#     python -m atlas report refresh ...                    stop file: research\discovery\STOP_REFRESH
#     this script                                           stop file: research\discovery\STOP_WATCHDOG
#
# -Mode quotes: the log of the spread the practice account is quoted at each hourly close (spec V2.0.21)
#     python scripts\log_quote_spreads.py                   stop file: research\audit\quotes\STOP
#     this script                                           stop file: research\audit\quotes\STOP_WATCHDOG
#     log: research\audit\quotes\quote_spreads.jsonl        logs: research\audit\quotes\logs
#     The logger writes its own stop file when its four weeks are done, so it is not started again after that.
#
# Once a minute it checks for each job and starts it again if its process has gone.
# It does not restart a job whose stop file exists. While it runs it asks Windows
# not to go to sleep; that request ends with the script.
# It places no orders and reads no credentials. The quote logger it starts in -Mode quotes
# reads the OANDA token from .env to ask the practice host for a quote; it has no order endpoint.

param(
    [ValidateSet("engine", "screen", "search", "quotes")][string]$Mode = "engine",
    [int]$Workers = 4,
    [int]$RefreshMinutes = 60,
    [string]$Model = "qwen3.5:9b",
    [int]$MaxRestarts = 30
)

$ErrorActionPreference = "Continue"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$python = Join-Path $repo ".venv\Scripts\python.exe"

if ($Mode -eq "engine") {
    # The research engine of spec V2.0.16. It is safe to restart: research memory skips what was already tested.
    $state = Join-Path $repo "research\engine"
    $jobs = @(
        @{ name = "engine"; pattern = "atlas research discover"; stop = "STOP"; args = @("-m", "atlas", "research", "discover", "--data", "data/snapshot", "--model", $Model) }
    )
} elseif ($Mode -eq "screen") {
    $state = Join-Path $repo "research\screen"
    $jobs = @(
        @{ name = "ideas"; pattern = "atlas research auto"; stop = "STOP"; args = @("-m", "atlas", "research", "auto", "--data", "data/snapshot", "--model", $Model) },
        @{ name = "validate"; pattern = "atlas report validate-screen"; stop = "STOP_VALIDATE"; args = @("-m", "atlas", "report", "validate-screen", "--data", "data/snapshot", "--watch") },
        @{ name = "book"; pattern = "atlas report book"; stop = "STOP_BOOK"; args = @("-m", "atlas", "report", "book", "--data", "data/snapshot", "--every", "20") }
    )
} elseif ($Mode -eq "quotes") {
    # The log of quoted spreads of spec V2.0.21: read-only, the practice host only, one line an hour for four weeks.
    $state = Join-Path $repo "research\audit\quotes"
    $jobs = @(
        @{ name = "quotes"; pattern = "log_quote_spreads"; stop = "STOP"; args = @("scripts\log_quote_spreads.py") }
    )
} else {
    $state = Join-Path $repo "research\discovery"
    $jobs = @(
        @{ name = "search"; pattern = "atlas research local"; stop = "STOP"; args = @("-m", "atlas", "research", "local", "--resume", "--data", "data/snapshot", "--workers", "$Workers") },
        @{ name = "refresh"; pattern = "atlas report refresh"; stop = "STOP_REFRESH"; args = @("-m", "atlas", "report", "refresh", "--data", "data/snapshot", "--every", "$RefreshMinutes") }
    )
}
$logs = Join-Path $state "logs"
New-Item -ItemType Directory -Force -Path $logs | Out-Null

Add-Type -Namespace Atlas -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
# ES_CONTINUOUS | ES_SYSTEM_REQUIRED
[Atlas.Power]::SetThreadExecutionState([uint32]2147483649) | Out-Null

function Test-Running([string]$pattern) {
    $found = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match $pattern }
    return [bool]$found
}

function Start-Logged([string]$name, [string[]]$arguments) {
    $stamp = (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ")
    $out = Join-Path $logs "${name}_$stamp.log"
    Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $repo -WindowStyle Hidden `
        -RedirectStandardOutput $out -RedirectStandardError (Join-Path $logs "${name}_$stamp.err.log") | Out-Null
    Write-Output ("{0}Z started {1}; log {2}" -f (Get-Date).ToUniversalTime().ToString("HH:mm:ss"), $name, $out)
}

$restarts = @{}
foreach ($job in $jobs) { $restarts[$job.name] = 0 }
Write-Output ("{0}Z watchdog running in {1} mode" -f (Get-Date).ToUniversalTime().ToString("HH:mm:ss"), $Mode)
while (-not (Test-Path (Join-Path $state "STOP_WATCHDOG"))) {
    foreach ($job in $jobs) {
        if (-not (Test-Path (Join-Path $state $job.stop)) -and -not (Test-Running $job.pattern) -and $restarts[$job.name] -lt $MaxRestarts) {
            $restarts[$job.name] += 1
            Start-Logged $job.name $job.args
        }
    }
    Start-Sleep -Seconds 60
}
Write-Output "watchdog stopped by the stop file"
