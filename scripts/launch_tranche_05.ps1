$ErrorActionPreference = 'Stop'

$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$python = Join-Path $repo '.venv\Scripts\python.exe'
$planPath = Join-Path $repo 'artifacts\full_study_tranche_05_plan.json'
$logDir = Join-Path $repo 'artifacts\logs'
$stdout = Join-Path $logDir 'tranche_05_stdout.log'
$stderr = Join-Path $logDir 'tranche_05_stderr.log'
$events = Join-Path $logDir 'full_study_tranche_05_events.jsonl'
$status = Join-Path $logDir 'full_study_tranche_05_status.json'
$executionPath = Join-Path $logDir 'full_study_tranche_05_execution.json'
$gpuSamples = Join-Path $logDir 'tranche_05_gpu_samples.csv'
$launcherPath = Join-Path $logDir 'tranche_05_launcher.json'

Set-Location $repo
$plan = Get-Content -LiteralPath $planPath -Raw | ConvertFrom-Json
$selected = @($plan.cells | Select-Object -First 144)
$pairs = @($selected | ForEach-Object { "$($_.model_key)|$($_.agent_id)" } | Sort-Object -Unique)
$conditions = @($selected | Select-Object -ExpandProperty condition -Unique)
$instances = @($selected | Select-Object -ExpandProperty instance_id -Unique)
$repositories = @($instances | ForEach-Object { ($_ -split '__', 2)[0] } | Sort-Object -Unique)
if ($selected.Count -ne 144 -or $pairs.Count -ne 6 -or $conditions.Count -ne 3 -or
    $instances.Count -ne 8 -or $repositories.Count -ne 8) {
    throw 'Tranche 05 is not the frozen balanced 144-cell selection'
}
if (git status --porcelain) { throw 'Repository must be clean before launch' }
$commit = (git rev-parse HEAD).Trim()
$startedAt = [DateTimeOffset]::UtcNow.ToString('o')

$runArgs = @(
    'scripts/run_full_study.py', '--execute', '--manage-server', '--max-cells', '144',
    '--plan', 'artifacts/full_study_tranche_05_plan.json',
    '--protocol', 'artifacts/swebench_core_protocol_freeze.amendment02.json',
    '--tasks', 'artifacts/study_task_manifest.amendment02.json',
    '--conditions', 'artifacts/study_condition_manifest.amendment02.json',
    '--events', 'artifacts/logs/full_study_tranche_05_events.jsonl',
    '--status-out', 'artifacts/logs/full_study_tranche_05_status.json'
)
$process = Start-Process -FilePath $python -ArgumentList $runArgs -WorkingDirectory $repo `
    -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru

$execution = [ordered]@{
    schema_version = 1
    tranche_id = 'swebench-core-v1.5-amendment-02-progressive-144'
    status = 'RUNNING'
    started_at_utc = $startedAt
    launcher_pid = $process.Id
    frozen_commit = $commit
    plan = 'artifacts/full_study_tranche_05_plan.json'
    requested_cells = 144
    task_count = 8
    model_agent_pairs = 6
    conditions = 3
    repositories = $repositories
    replacement_manifest_sha256 = 'a2073ae859d1f70d9ec87cbed4d68120152d0b025cdfa14ee00897874be0a48f'
}
$execution | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $executionPath -Encoding utf8

$monitorScript = Join-Path $repo 'scripts\monitor_tranche_resources.ps1'
$monitorStdout = Join-Path $logDir 'tranche_05_monitor_stdout.log'
$monitorStderr = Join-Path $logDir 'tranche_05_monitor_stderr.log'
$monitorArgs = "-NoProfile -ExecutionPolicy Bypass -File `"$monitorScript`" " +
    "-ProcessId $($process.Id) -OutputPath `"$gpuSamples`" -IntervalSeconds 30"
$monitor = Start-Process -FilePath 'powershell.exe' -ArgumentList $monitorArgs -WorkingDirectory $repo `
    -WindowStyle Hidden -RedirectStandardOutput $monitorStdout `
    -RedirectStandardError $monitorStderr -PassThru

$launcher = [ordered]@{
    schema_version = 1
    status = 'LAUNCHED'
    launched_at_utc = $startedAt
    launcher_pid = $process.Id
    monitor_pid = $monitor.Id
    frozen_commit = $commit
    stdout_log = 'artifacts/logs/tranche_05_stdout.log'
    stderr_log = 'artifacts/logs/tranche_05_stderr.log'
    runtime_status = 'artifacts/logs/full_study_tranche_05_status.json'
    gpu_samples = 'artifacts/logs/tranche_05_gpu_samples.csv'
}
$launcher | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $launcherPath -Encoding utf8
$launcher | ConvertTo-Json -Depth 4
