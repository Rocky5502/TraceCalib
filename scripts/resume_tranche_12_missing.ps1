$ErrorActionPreference = 'Stop'

$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$python = Join-Path $repo '.venv\Scripts\python.exe'
$planPath = Join-Path $repo 'artifacts\full_study_tranche_12_amendment04_plan.json'
$logDir = Join-Path $repo 'artifacts\logs'
$stdout = Join-Path $logDir 't12_resume_missing.stdout.log'
$stderr = Join-Path $logDir 't12_resume_missing.stderr.log'
$events = 'artifacts/logs/t12_resume_missing_events.jsonl'
$status = 'artifacts/logs/t12_resume_missing_status.json'
$executionPath = Join-Path $logDir 't12_resume_missing_execution.json'

Set-Location $repo
if (git status --porcelain) { throw 'Repository must be clean before T12 continuation' }

$plan = Get-Content -LiteralPath $planPath -Raw | ConvertFrom-Json
$selected = @($plan.cells | Select-Object -First 144)
$missing = @($selected | Where-Object {
    -not (Test-Path -LiteralPath (Join-Path $repo "artifacts\runs\$($_.run_id)\run_record.json"))
})
$expected = @(
    'study-gemma-3-12b-it-mini-swe-agent-clean-seed-20260827-django-django-15499',
    'study-gemma-3-12b-it-mini-swe-agent-clean-seed-20260827-django-django-16661',
    'study-gemma-3-12b-it-mini-swe-agent-clean-seed-20260827-matplotlib-matplotlib-25287',
    'study-gemma-3-12b-it-mini-swe-agent-clean-seed-20260827-matplotlib-matplotlib-26208',
    'study-gemma-3-12b-it-mini-swe-agent-clean-seed-20260827-mwaskom-seaborn-3069',
    'study-gemma-3-12b-it-mini-swe-agent-clean-seed-20260827-pytest-dev-pytest-5631',
    'study-gemma-3-12b-it-mini-swe-agent-clean-seed-20260827-pytest-dev-pytest-5840',
    'study-gemma-3-12b-it-mini-swe-agent-clean-seed-20260827-scikit-learn-scikit-learn-10844'
)
if ($missing.Count -ne 8 -or (Compare-Object ($missing.run_id | Sort-Object) ($expected | Sort-Object))) {
    throw 'T12 continuation boundary changed; expected exactly the eight never-started cells'
}

$args = @(
    'scripts/run_full_study.py', '--execute', '--manage-server', '--max-cells', '144',
    '--plan', 'artifacts/full_study_tranche_12_amendment04_plan.json',
    '--protocol', 'artifacts/protocol_amendments/swebench-core-v1.5-amendment-04-staged-agentless-context-guard.json',
    '--tasks', 'artifacts/study_task_manifest.amendment02.json',
    '--conditions', 'artifacts/study_condition_manifest.amendment02.json',
    '--events', $events, '--status-out', $status
)
$process = Start-Process -FilePath $python -ArgumentList $args -WorkingDirectory $repo `
    -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru

$execution = [ordered]@{
    schema_version = 1
    tranche_id = 'T12'
    status = 'RESUMED_MISSING_ONLY'
    started_at_utc = [DateTimeOffset]::UtcNow.ToString('o')
    launcher_pid = $process.Id
    frozen_commit = (git rev-parse HEAD).Trim()
    plan_sha256 = (Get-FileHash -LiteralPath $planPath -Algorithm SHA256).Hash.ToLowerInvariant()
    preserved_existing_records = 136
    authorized_missing_cells = @($missing.run_id)
    rerun_existing_inference = $false
    test_cells = 0
}
$execution | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $executionPath -Encoding utf8
$execution | ConvertTo-Json -Depth 4
