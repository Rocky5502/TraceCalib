param(
    [string]$Manifest = 'artifacts/study_image_feasibility.candidate.json',
    [string]$Distribution = 'Ubuntu-24.04',
    [string]$ArtifactRoot = 'artifacts/images',
    [string]$CacheRoot = 'data/docker/oci-cache',
    [string]$EventLog = 'artifacts/logs/study_image_pull.jsonl',
    [ValidateRange(1, 10)]
    [int]$MaxAttempts = 3,
    [ValidateRange(0, 100)]
    [int]$Limit = 0
)

$ErrorActionPreference = 'Stop'
$projectRoot = [IO.Path]::GetFullPath((Get-Location))
$pullScript = Join-Path $projectRoot 'scripts\pull_epoch_image_windows.ps1'
$manifestPath = Join-Path $projectRoot $Manifest
$artifactRootPath = Join-Path $projectRoot $ArtifactRoot
$eventLogPath = Join-Path $projectRoot $EventLog
$eventLogRoot = Split-Path -Parent $eventLogPath
New-Item -ItemType Directory -Path $artifactRootPath, $eventLogRoot -Force | Out-Null

function Write-Event([hashtable]$Event) {
    $payload = [ordered]@{ captured_at_utc = [DateTime]::UtcNow.ToString('o') }
    foreach ($key in $Event.Keys) {
        $payload[$key] = $Event[$key]
    }
    [IO.File]::AppendAllText(
        $eventLogPath,
        (($payload | ConvertTo-Json -Compress) + [Environment]::NewLine),
        [Text.UTF8Encoding]::new($false)
    )
}

$study = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
if ($study.status -ne 'PASS' -or $study.available_count -ne $study.task_count) {
    throw 'Study image feasibility manifest is not a complete PASS'
}
$rows = @($study.rows | Sort-Object instance_id)
if ($Limit -gt 0) {
    $rows = @($rows | Select-Object -First $Limit)
}

$completed = 0
$skipped = 0
$failed = 0
Write-Event @{ event = 'batch_started'; requested = $rows.Count }
foreach ($row in $rows) {
    $instanceId = [string]$row.instance_id
    $artifactPath = Join-Path $artifactRootPath "$instanceId.json"
    if (Test-Path -LiteralPath $artifactPath) {
        $existing = Get-Content -LiteralPath $artifactPath -Raw | ConvertFrom-Json
        if ($existing.manifest_digest -eq $row.manifest_digest) {
            $skipped += 1
            Write-Event @{ event = 'image_skipped_verified'; instance_id = $instanceId }
            continue
        }
    }

    $succeeded = $false
    for ($attempt = 1; $attempt -le $MaxAttempts; $attempt++) {
        Write-Event @{
            event = 'image_attempt_started'
            instance_id = $instanceId
            attempt = $attempt
        }
        try {
            & $pullScript -InstanceId $instanceId -Distribution $Distribution `
                -ArtifactRoot $ArtifactRoot -CacheRoot $CacheRoot
            $succeeded = $true
            $completed += 1
            Write-Event @{
                event = 'image_completed'
                instance_id = $instanceId
                attempt = $attempt
            }
            break
        } catch {
            Write-Event @{
                event = 'image_attempt_failed'
                instance_id = $instanceId
                attempt = $attempt
                error_type = $_.Exception.GetType().Name
                message = $_.Exception.Message
            }
        }
    }
    if (-not $succeeded) {
        $failed += 1
        Write-Event @{ event = 'image_failed'; instance_id = $instanceId }
    }
}

Write-Event @{
    event = 'batch_finished'
    requested = $rows.Count
    completed = $completed
    skipped = $skipped
    failed = $failed
}
Write-Host "Study image acquisition finished: completed=$completed skipped=$skipped failed=$failed"
if ($failed -gt 0) {
    exit 2
}
