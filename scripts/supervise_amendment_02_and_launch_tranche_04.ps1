param(
    [int]$GenericScreenPid = 10888,
    [int]$PollSeconds = 30
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
Set-Location -LiteralPath $repo
$python = (Resolve-Path '.venv\Scripts\python.exe').Path
$logDir = Join-Path $repo 'artifacts\logs'
New-Item -ItemType Directory -Path $logDir -Force | Out-Null
$supervisorLog = Join-Path $logDir 'amendment_02_supervisor.log'
$supervisorStatus = Join-Path $logDir 'amendment_02_supervisor_status.json'

function Write-SupervisorEvent {
    param([string]$Stage, [string]$Status, [string]$Detail = '')
    $row = [ordered]@{
        captured_at_utc = [DateTimeOffset]::UtcNow.ToString('o')
        stage = $Stage
        status = $Status
        detail = $Detail
    }
    $line = $row | ConvertTo-Json -Compress
    Add-Content -LiteralPath $supervisorLog -Value $line -Encoding utf8
    $row | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath $supervisorStatus -Encoding utf8
}

function Invoke-PythonStep {
    param(
        [string]$Stage,
        [string[]]$Arguments,
        [int[]]$AllowedExitCodes = @(0)
    )
    Write-SupervisorEvent -Stage $Stage -Status 'STARTED'
    & $python @Arguments *>> $supervisorLog
    $exitCode = $LASTEXITCODE
    if ($exitCode -notin $AllowedExitCodes) {
        throw "$Stage failed with exit code $exitCode"
    }
    Write-SupervisorEvent -Stage $Stage -Status 'COMPLETED' -Detail "exit_code=$exitCode"
    return $exitCode
}

try {
    Write-SupervisorEvent -Stage 'generic_outcome_blind_screen' -Status 'WAITING' -Detail "pid=$GenericScreenPid"
    while (Get-Process -Id $GenericScreenPid -ErrorAction SilentlyContinue) {
        Start-Sleep -Seconds $PollSeconds
    }
    $genericStatusPath = 'artifacts\protocol_amendments\full_replacement_precomputation_status.json'
    $genericStatus = Get-Content -LiteralPath $genericStatusPath -Raw | ConvertFrom-Json
    if ($genericStatus.status -eq 'RUNNING') {
        throw 'Generic replacement screen exited without a terminal status'
    }
    Write-SupervisorEvent -Stage 'generic_outcome_blind_screen' -Status 'PRESERVED_TERMINAL' -Detail $genericStatus.status

    $reserved = @(
        '--reserved-instance', 'pydata__xarray-6744',
        '--reserved-instance', 'pydata__xarray-4966',
        '--reserved-instance', 'pydata__xarray-6599',
        '--reserved-instance', 'pydata__xarray-6938'
    )
    Invoke-PythonStep -Stage 'focused_governance_tests' -Arguments @(
        '-m', 'pytest',
        'tests/test_freeze_protocol_amendment_02.py',
        'tests/test_freeze_amendment_02_ambiguity_candidates.py',
        'tests/test_prepare_amendment_02_screen_candidates.py',
        'tests/test_screen_amendment_02_candidates.py',
        'tests/test_precompute_full_context_replacements.py',
        'tests/test_plan_progressive_balanced_tranche.py', '-q'
    ) | Out-Null

    $baseScreenArguments = @(
        'scripts/precompute_full_context_replacements.py',
        '--status-out', 'artifacts/protocol_amendments/amendment_02_base_precomputation_status.json'
    ) + $reserved
    Invoke-PythonStep -Stage 'reservation_aware_base_screen' -Arguments $baseScreenArguments | Out-Null

    $baseManifestArguments = @(
        'scripts/freeze_full_context_replacement_manifest.py',
        '--output', 'artifacts/protocol_amendments/amendment_02_base_replacement_manifest.json'
    ) + $reserved
    Invoke-PythonStep -Stage 'compile_reserved_base_manifest' -Arguments $baseManifestArguments -AllowedExitCodes @(2) | Out-Null

    $base = Get-Content -LiteralPath 'artifacts\protocol_amendments\amendment_02_base_replacement_manifest.json' -Raw | ConvertFrom-Json
    $expectedBlockers = @(
        'pydata__xarray-3993|clean',
        'pydata__xarray-3993|retrieval_degradation',
        'pydata__xarray-3993|ambiguous_specification',
        'pydata__xarray-6721|ambiguous_specification'
    ) | Sort-Object
    $actualBlockers = @($base.blockers | ForEach-Object { "$($_.source_instance_id)|$($_.condition)" } | Sort-Object)
    if ($base.status -ne 'BLOCKED_INCOMPLETE' -or
        [int]$base.assigned_cell_count -ne 54 -or
        [int]$base.unassigned_cell_count -ne 18 -or
        (Compare-Object $expectedBlockers $actualBlockers)) {
        throw 'Reservation-aware base manifest did not expose exactly the four governed Amendment 02 gaps'
    }
    Write-SupervisorEvent -Stage 'compile_reserved_base_manifest' -Status 'VALIDATED_54_PLUS_18'

    Invoke-PythonStep -Stage 'amendment_02_identical_context_screens' -Arguments @(
        'scripts/screen_amendment_02_candidates.py'
    ) | Out-Null
    Invoke-PythonStep -Stage 'freeze_amendment_02' -Arguments @(
        'scripts/freeze_protocol_amendment_02.py'
    ) | Out-Null

    $manifestPath = 'artifacts\frozen\full_replacement_manifest.json'
    $manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
    if ($manifest.status -ne 'FROZEN' -or
        [int]$manifest.replacement_cell_count -ne 72 -or
        [int]$manifest.cross_repository_cell_count -ne 0 -or
        [int]$manifest.level_3_cell_count -ne 0 -or
        [int]$manifest.level_4_cell_count -ne 0 -or
        [int]$manifest.human_approved_ambiguity_cell_count -ne 6) {
        throw 'Frozen replacement manifest failed authorized-scope validation'
    }

    Invoke-PythonStep -Stage 'full_test_suite' -Arguments @('-m', 'pytest', '-q') | Out-Null
    Invoke-PythonStep -Stage 'ruff' -Arguments @('-m', 'ruff', 'check', 'scripts', 'tests') | Out-Null
    Invoke-PythonStep -Stage 'plan_balanced_72' -Arguments @(
        'scripts/plan_progressive_balanced_tranche.py',
        '--plan', 'artifacts/full_study_plan.amendment02.json',
        '--prior-audit', 'artifacts/full_study_tranche_03_acceptance_audit.json',
        '--task-count', '4',
        '--tranche-id', 'swebench-core-v1.5-amendment-02-progressive-72',
        '--tranche-kind', 'balanced_progressive_72',
        '--out', 'artifacts/full_study_tranche_04_plan.json'
    ) | Out-Null

    $tranche = Get-Content -LiteralPath 'artifacts\full_study_tranche_04_plan.json' -Raw | ConvertFrom-Json
    $selected = @($tranche.cells | Select-Object -First 72)
    $pairs = @($selected | ForEach-Object { "$($_.model_key)|$($_.agent_id)" } | Sort-Object -Unique)
    $conditions = @($selected | Select-Object -ExpandProperty condition -Unique)
    $instances = @($selected | Select-Object -ExpandProperty instance_id -Unique)
    $repositories = @($instances | ForEach-Object { ($_ -split '__', 2)[0] } | Sort-Object -Unique)
    if ($selected.Count -ne 72 -or $pairs.Count -ne 6 -or $conditions.Count -ne 3 -or
        $instances.Count -ne 4 -or $repositories.Count -ne 4) {
        throw 'The 72-cell tranche is not balanced across four repository-distinct tasks'
    }

    Invoke-PythonStep -Stage 'prelaunch_secret_scan' -Arguments @(
        'scripts/secret_scan_repository.py',
        '--out', 'artifacts/protocol_amendments/amendment_02_prelaunch_secret_scan.json'
    ) | Out-Null

    $execution = [ordered]@{
        schema_version = 1
        tranche_id = 'swebench-core-v1.5-amendment-02-progressive-72'
        status = 'READY_TO_LAUNCH'
        prepared_at_utc = [DateTimeOffset]::UtcNow.ToString('o')
        plan = 'artifacts/full_study_tranche_04_plan.json'
        requested_cells = 72
        task_count = 4
        model_agent_pairs = 6
        conditions = 3
        repositories = $repositories
        protocol = 'artifacts/swebench_core_protocol_freeze.amendment02.json'
        replacement_manifest = 'artifacts/frozen/full_replacement_manifest.json'
        replacement_manifest_sha256 = (Get-FileHash -LiteralPath $manifestPath -Algorithm SHA256).Hash.ToLowerInvariant()
        note = 'Operational PID and runtime status are written only to ignored logs after the clean-tree launch guard passes.'
    }
    $execution | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath 'artifacts\full_study_tranche_04_execution.json' -Encoding utf8

    git add -A
    if ($LASTEXITCODE -ne 0) { throw 'git add failed' }
    git commit -m 'Freeze Amendment 02 and prepare balanced 72-cell tranche' *>> $supervisorLog
    if ($LASTEXITCODE -ne 0) { throw 'git commit failed' }
    if (git status --porcelain) { throw 'Repository is not clean after Amendment 02 commit' }
    $commit = (git rev-parse HEAD).Trim()
    Write-SupervisorEvent -Stage 'freeze_commit' -Status 'COMPLETED' -Detail $commit

    $stdout = Join-Path $logDir 'tranche_04_stdout.log'
    $stderr = Join-Path $logDir 'tranche_04_stderr.log'
    $runArgs = @(
        'scripts/run_full_study.py', '--execute', '--manage-server', '--max-cells', '72',
        '--plan', 'artifacts/full_study_tranche_04_plan.json',
        '--protocol', 'artifacts/swebench_core_protocol_freeze.amendment02.json',
        '--tasks', 'artifacts/study_task_manifest.amendment02.json',
        '--conditions', 'artifacts/study_condition_manifest.amendment02.json',
        '--events', 'artifacts/logs/full_study_tranche_04_events.jsonl',
        '--status-out', 'artifacts/logs/full_study_tranche_04_status.json'
    )
    $process = Start-Process -FilePath $python -ArgumentList $runArgs -WorkingDirectory $repo -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
    $launcher = [ordered]@{
        schema_version = 1
        tranche_id = 'swebench-core-v1.5-amendment-02-progressive-72'
        status = 'LAUNCHED'
        launched_at_utc = [DateTimeOffset]::UtcNow.ToString('o')
        launcher_pid = $process.Id
        frozen_commit = $commit
        stdout_log = 'artifacts/logs/tranche_04_stdout.log'
        stderr_log = 'artifacts/logs/tranche_04_stderr.log'
        runtime_status = 'artifacts/logs/full_study_tranche_04_status.json'
    }
    $launcher | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $logDir 'tranche_04_launcher.json') -Encoding utf8
    Write-SupervisorEvent -Stage 'tranche_04' -Status 'LAUNCHED' -Detail "pid=$($process.Id);commit=$commit"
}
catch {
    Write-SupervisorEvent -Stage 'supervisor' -Status 'FAILED_STOPPED_NO_SCALE' -Detail $_.Exception.Message
    exit 1
}
