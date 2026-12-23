$ErrorActionPreference = 'Stop'

$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$python = Join-Path $repo '.venv\Scripts\python.exe'
$planPath = Join-Path $repo 'artifacts\full_study_tranche_12_amendment04_plan.json'
$preflightPath = Join-Path $repo 'artifacts\full_study_tranche_12_amendment04_preflight.json'
$secretScanPath = Join-Path $repo 'artifacts\full_study_tranche_12_prelaunch_secret_scan.json'
$logDir = Join-Path $repo 'artifacts\logs'
$stdout = Join-Path $logDir 't12_amendment04.stdout.log'
$stderr = Join-Path $logDir 't12_amendment04.stderr.log'
$events = Join-Path $logDir 't12_amendment04_events.jsonl'
$status = Join-Path $logDir 't12_amendment04_status.json'
$executionPath = Join-Path $logDir 't12_amendment04_execution.json'
$gpuSamples = Join-Path $logDir 't12_amendment04_gpu_samples.csv'
$launcherPath = Join-Path $logDir 't12_amendment04_launcher.json'

Set-Location $repo
if (git status --porcelain) { throw 'Repository must be clean before launch' }

$plan = Get-Content -LiteralPath $planPath -Raw | ConvertFrom-Json
$preflight = Get-Content -LiteralPath $preflightPath -Raw | ConvertFrom-Json
$selected = @($plan.cells | Select-Object -First 144)
$runIds = @($selected | Select-Object -ExpandProperty run_id)
$pairs = @($selected | ForEach-Object { "$($_.model_key)|$($_.agent_id)" } | Sort-Object -Unique)
$conditions = @($selected | Select-Object -ExpandProperty condition -Unique)
$planHash = (Get-FileHash -LiteralPath $planPath -Algorithm SHA256).Hash.ToLowerInvariant()

if ($plan.tranche_id -ne 'T12' -or $plan.status -ne 'READY' -or $plan.cells.Count -ne 1440) {
    throw 'T12 plan is not a complete runner-compatible frozen matrix'
}
if ($preflight.status -ne 'PASS_NOT_LAUNCHED' -or $preflight.plan_sha256 -ne $planHash) {
    throw 'T12 preflight is absent, failed, or does not bind the current plan hash'
}
if ($selected.Count -ne 144 -or ($runIds | Sort-Object -Unique).Count -ne 144) {
    throw 'T12 selection is incomplete or duplicated'
}
if ($pairs.Count -ne 6 -or $conditions.Count -ne 1 -or $conditions[0] -ne 'clean') {
    throw 'T12 selection is not the frozen clean-condition six-pair tranche'
}
if (-not $preflight.checks.train_cal_only -or $preflight.checks.test_cells -ne 0 -or
    $preflight.checks.accepted_run_overlap -ne 0 -or
    $preflight.checks.governed_original_overlap -ne 0 -or
    $preflight.checks.existing_terminal_record_overlap -ne 0 -or
    $preflight.checks.duplicate_run_ids -ne 0 -or
    -not $preflight.checks.balanced_model_agent_counts) {
    throw 'T12 frozen selection checks do not pass'
}

$secretScan = Get-Content -LiteralPath $secretScanPath -Raw | ConvertFrom-Json
if (-not $secretScan.passed) { throw 'Prelaunch secret scan failed' }
& git ls-files --error-unmatch -- $secretScanPath.Replace("$repo\", '').Replace('\', '/') *> $null
if ($LASTEXITCODE -ne 0) { throw 'Prelaunch secret scan must be committed' }

$gpu = & nvidia-smi --query-gpu=name,memory.total,memory.used,temperature.gpu `
    --format=csv,noheader,nounits
if ($LASTEXITCODE -ne 0 -or -not $gpu) { throw 'GPU readiness check failed' }
$dockerVersion = & docker info --format '{{.ServerVersion}}'
if ($LASTEXITCODE -ne 0 -or -not $dockerVersion) { throw 'Docker readiness check failed' }

$commit = (git rev-parse HEAD).Trim()
$startedAt = [DateTimeOffset]::UtcNow.ToString('o')
$runArgs = @(
    'scripts/run_full_study.py', '--execute', '--manage-server', '--max-cells', '144',
    '--plan', 'artifacts/full_study_tranche_12_amendment04_plan.json',
    '--protocol', 'artifacts/protocol_amendments/swebench-core-v1.5-amendment-04-staged-agentless-context-guard.json',
    '--tasks', 'artifacts/study_task_manifest.amendment02.json',
    '--conditions', 'artifacts/study_condition_manifest.amendment02.json',
    '--events', 'artifacts/logs/t12_amendment04_events.jsonl',
    '--status-out', 'artifacts/logs/t12_amendment04_status.json'
)
$process = Start-Process -FilePath $python -ArgumentList $runArgs -WorkingDirectory $repo `
    -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru

$execution = [ordered]@{
    schema_version = 1
    tranche_id = 'T12'
    status = 'RUNNING'
    started_at_utc = $startedAt
    launcher_pid = $process.Id
    frozen_commit = $commit
    plan = 'artifacts/full_study_tranche_12_amendment04_plan.json'
    plan_sha256 = $planHash
    requested_cells = 144
    train_cells = 96
    calibration_cells = 48
    test_cells = 0
    model_agent_pairs = 6
    condition = 'clean'
    gpu_observation = $gpu
    docker_server_version = $dockerVersion
    secret_scan = 'artifacts/full_study_tranche_12_prelaunch_secret_scan.json'
}
$execution | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $executionPath -Encoding utf8

$monitorScript = Join-Path $repo 'scripts\monitor_tranche_resources.ps1'
$monitorStdout = Join-Path $logDir 't12_amendment04_monitor_stdout.log'
$monitorStderr = Join-Path $logDir 't12_amendment04_monitor_stderr.log'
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
    plan_sha256 = $planHash
    stdout_log = 'artifacts/logs/t12_amendment04.stdout.log'
    stderr_log = 'artifacts/logs/t12_amendment04.stderr.log'
    runtime_status = 'artifacts/logs/t12_amendment04_status.json'
    gpu_samples = 'artifacts/logs/t12_amendment04_gpu_samples.csv'
}
$launcher | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $launcherPath -Encoding utf8
$launcher | ConvertTo-Json -Depth 4
