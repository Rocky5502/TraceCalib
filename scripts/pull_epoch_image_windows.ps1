param(
    [Parameter(Mandatory = $true)]
    [ValidatePattern('^[A-Za-z0-9_.-]+__[A-Za-z0-9_.-]+$')]
    [string]$InstanceId,
    [string]$Distribution = 'Ubuntu-24.04',
    [string]$ArtifactRoot = 'artifacts/images',
    [string]$CacheRoot = 'data/docker/oci-cache'
)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Net.Http
$repository = "epoch-research/swe-bench.eval.x86_64.$InstanceId"
$sourceImage = "ghcr.io/${repository}:latest"
$localImage = 'swebench/sweb.eval.x86_64.' + $InstanceId.Replace('__', '_1776_') + ':latest'

function Convert-ToWslPath([string]$WindowsPath) {
    if ($WindowsPath -notmatch '^([A-Za-z]):\\(.*)$') {
        throw "Unsupported Windows path: $WindowsPath"
    }
    return '/mnt/' + $Matches[1].ToLowerInvariant() + '/' + $Matches[2].Replace('\', '/')
}

function Invoke-WslCommand(
    [string[]]$Arguments,
    [switch]$AsRoot
) {
    $stderrPath = [IO.Path]::GetTempFileName()
    $previousErrorActionPreference = $ErrorActionPreference
    try {
        # Windows PowerShell 5.1 turns WSL's harmless localhost-proxy warning on
        # stderr into a terminating NativeCommandError when the script uses Stop.
        # Capture stderr explicitly and use the native exit code as the authority.
        $ErrorActionPreference = 'Continue'
        $wslArguments = if ($AsRoot) {
            @('-u', 'root') + $Arguments
        } else {
            $Arguments
        }
        $output = @(& wsl.exe @wslArguments 2> $stderrPath)
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $previousErrorActionPreference
    }
    $stderrText = if (Test-Path -LiteralPath $stderrPath) {
        Get-Content -LiteralPath $stderrPath -Raw
    } else {
        ''
    }
    Remove-Item -LiteralPath $stderrPath -Force -ErrorAction SilentlyContinue
    if ($exitCode -ne 0) {
        throw "WSL command failed ($exitCode): $stderrText"
    }
    return $output
}

function Get-Sha256Hex([string]$Path) {
    $sha256 = [Security.Cryptography.SHA256]::Create()
    $stream = [IO.File]::OpenRead($Path)
    try {
        return ([BitConverter]::ToString($sha256.ComputeHash($stream)) -replace '-', `
            '').ToLowerInvariant()
    } finally {
        $stream.Dispose()
        $sha256.Dispose()
    }
}

function Test-Descriptor([string]$Path, [int64]$Size, [string]$HexDigest) {
    if (-not (Test-Path -LiteralPath $Path)) {
        return $false
    }
    if ((Get-Item -LiteralPath $Path).Length -ne $Size) {
        return $false
    }
    return (Get-Sha256Hex $Path) -eq $HexDigest
}

function Receive-ResumableBlob(
    [string]$Uri,
    [string]$Path,
    [string]$BearerToken,
    [int64]$ExpectedSize
) {
    $handler = [Net.Http.HttpClientHandler]::new()
    $handler.UseProxy = $false
    $client = [Net.Http.HttpClient]::new($handler)
    $client.Timeout = [TimeSpan]::FromMinutes(45)
    try {
        for ($attempt = 1; $attempt -le 8; $attempt++) {
            $currentSize = if (Test-Path -LiteralPath $Path) {
                [int64](Get-Item -LiteralPath $Path).Length
            } else {
                [int64]0
            }
            if ($currentSize -gt $ExpectedSize) {
                $currentSize = 0
            }
            $request = [Net.Http.HttpRequestMessage]::new([Net.Http.HttpMethod]::Get, $Uri)
            $request.Headers.Authorization = [Net.Http.Headers.AuthenticationHeaderValue]::new(
                'Bearer', $BearerToken
            )
            if ($currentSize -gt 0) {
                $request.Headers.Range = [Net.Http.Headers.RangeHeaderValue]::new(
                    $currentSize, $null
                )
                Write-Host "Resuming at byte $currentSize (attempt $attempt/8)"
            }
            $response = $null
            $inputStream = $null
            $outputStream = $null
            try {
                # Windows PowerShell 5.1 loads a .NET Framework HttpClient that
                # does not expose the synchronous Send method. Use the async
                # API synchronously so response streaming remains compatible.
                $response = $client.SendAsync(
                    $request,
                    [Net.Http.HttpCompletionOption]::ResponseHeadersRead
                ).GetAwaiter().GetResult()
                $response.EnsureSuccessStatusCode() | Out-Null
                $append = $currentSize -gt 0 -and (
                    [int]$response.StatusCode -eq 206
                )
                if ($currentSize -gt 0 -and -not $append) {
                    Write-Host 'Registry ignored the range request; restarting this blob'
                    $currentSize = 0
                }
                $mode = if ($append) { [IO.FileMode]::Append } else { [IO.FileMode]::Create }
                $inputStream = $response.Content.ReadAsStreamAsync().GetAwaiter().GetResult()
                $outputStream = [IO.FileStream]::new(
                    $Path, $mode, [IO.FileAccess]::Write, [IO.FileShare]::None
                )
                $inputStream.CopyTo($outputStream, 4MB)
            } catch {
                Write-Warning "Blob transfer attempt $attempt failed: $($_.Exception.Message)"
            } finally {
                if ($outputStream) { $outputStream.Dispose() }
                if ($inputStream) { $inputStream.Dispose() }
                if ($response) { $response.Dispose() }
                $request.Dispose()
            }
            if ((Test-Path -LiteralPath $Path) -and (
                (Get-Item -LiteralPath $Path).Length -eq $ExpectedSize
            )) {
                return
            }
            if ($attempt -lt 8) {
                Start-Sleep -Seconds ([Math]::Min([Math]::Pow(2, $attempt), 16))
            }
        }
    } finally {
        $client.Dispose()
        $handler.Dispose()
    }
    throw "Blob transfer did not reach expected size $ExpectedSize after 8 attempts"
}

$registryHandler = [Net.Http.HttpClientHandler]::new()
$registryHandler.UseProxy = $false
$registryClient = [Net.Http.HttpClient]::new($registryHandler)
$registryClient.Timeout = [TimeSpan]::FromMinutes(2)
$tokenResponse = $null
$manifestResponse = $null
$manifestRequest = $null
try {
    $tokenUri = "https://ghcr.io/token?scope=repository:${repository}:pull"
    $tokenResponse = $registryClient.GetAsync($tokenUri).GetAwaiter().GetResult()
    $tokenResponse.EnsureSuccessStatusCode() | Out-Null
    $tokenText = $tokenResponse.Content.ReadAsStringAsync().GetAwaiter().GetResult()
    $token = ($tokenText | ConvertFrom-Json).token
    if (-not $token) {
        throw 'GHCR returned no pull token'
    }
    $manifestUri = "https://ghcr.io/v2/${repository}/manifests/latest"
    $manifestRequest = [Net.Http.HttpRequestMessage]::new(
        [Net.Http.HttpMethod]::Get,
        $manifestUri
    )
    $manifestRequest.Headers.Authorization = [Net.Http.Headers.AuthenticationHeaderValue]::new(
        'Bearer', $token
    )
    $manifestRequest.Headers.Accept.ParseAdd(
        'application/vnd.docker.distribution.manifest.v2+json'
    )
    $manifestResponse = $registryClient.SendAsync($manifestRequest).GetAwaiter().GetResult()
    $manifestResponse.EnsureSuccessStatusCode() | Out-Null
    $manifestBytes = $manifestResponse.Content.ReadAsByteArrayAsync().GetAwaiter().GetResult()
    $manifestDigest = @($manifestResponse.Headers.GetValues('Docker-Content-Digest'))[0]
} finally {
    if ($manifestResponse) { $manifestResponse.Dispose() }
    if ($manifestRequest) { $manifestRequest.Dispose() }
    if ($tokenResponse) { $tokenResponse.Dispose() }
    $registryClient.Dispose()
    $registryHandler.Dispose()
}
$manifestText = [Text.Encoding]::UTF8.GetString($manifestBytes)
$manifest = $manifestText | ConvertFrom-Json
if ($manifest.schemaVersion -ne 2 -or -not $manifest.config.digest -or -not $manifest.layers) {
    throw 'Unexpected GHCR manifest contract'
}
if ($manifestDigest -notmatch '^sha256:([a-f0-9]{64})$') {
    throw "Unexpected manifest digest: $manifestDigest"
}
$manifestHex = $Matches[1]
$sha256 = [Security.Cryptography.SHA256]::Create()
try {
    $manifestHash = ([BitConverter]::ToString(
        $sha256.ComputeHash($manifestBytes)
    ) -replace '-', '').ToLowerInvariant()
} finally {
    $sha256.Dispose()
}
if ($manifestHash -ne $manifestHex) {
    throw 'Manifest SHA-256 verification failed'
}

$existing = @(
    Invoke-WslCommand @('-d', $Distribution, '--', 'ctr', '-n', 'moby', 'content', 'ls', '-q') -AsRoot |
        ForEach-Object { $_.Trim() } |
        Where-Object { $_ }
)
$existingSet = [Collections.Generic.HashSet[string]]::new(
    [string[]]$existing,
    [StringComparer]::OrdinalIgnoreCase
)
$descriptors = @($manifest.config) + @($manifest.layers)
$downloaded = 0
$downloadedBytes = [int64]0
$verified = @()
$resolvedCacheRoot = if ([IO.Path]::IsPathRooted($CacheRoot)) {
    [IO.Path]::GetFullPath($CacheRoot)
} else {
    [IO.Path]::GetFullPath((Join-Path (Get-Location) $CacheRoot))
}
$blobCacheRoot = Join-Path $resolvedCacheRoot 'downloaded-blobs'
$stageRoot = Join-Path $resolvedCacheRoot "staging\$InstanceId"
$blobRoot = Join-Path $stageRoot 'blobs\sha256'
New-Item -ItemType Directory -Path $blobRoot, $blobCacheRoot -Force | Out-Null

foreach ($descriptor in $descriptors) {
    $digest = [string]$descriptor.digest
    $expectedSize = [int64]$descriptor.size
    if ($digest -notmatch '^sha256:([a-f0-9]{64})$') {
        throw "Unexpected content digest: $digest"
    }
    $hexDigest = $Matches[1]
    $tempBlob = Join-Path $blobCacheRoot "$hexDigest.blob"
    $acquired = $false

    if (-not (Test-Descriptor $tempBlob $expectedSize $hexDigest)) {
        if ($existingSet.Contains($digest)) {
            $wslBlob = Convert-ToWslPath $tempBlob
            $exportCommand = "ctr -n moby content get '$digest' > '$wslBlob'"
            Invoke-WslCommand @('-d', $Distribution, '--', 'bash', '-lc', $exportCommand) -AsRoot |
                Out-Null
        }
        if (-not (Test-Descriptor $tempBlob $expectedSize $hexDigest)) {
            $blobUri = "https://ghcr.io/v2/${repository}/blobs/${digest}"
            Write-Host "Downloading verified content $digest ($expectedSize bytes)"
            Receive-ResumableBlob -Uri $blobUri -Path $tempBlob `
                -BearerToken $token -ExpectedSize $expectedSize
            $acquired = $true
        }
    } else {
        Write-Host "Reusing verified temporary content $digest"
    }
    if (-not (Test-Descriptor $tempBlob $expectedSize $hexDigest)) {
        throw "Content verification failed for $digest"
    }

    $stageBlob = Join-Path $blobRoot $hexDigest
    if (-not (Test-Path -LiteralPath $stageBlob)) {
        New-Item -ItemType HardLink -Path $stageBlob -Target $tempBlob | Out-Null
    }
    if ($acquired) {
        $downloaded += 1
        $downloadedBytes += $expectedSize
    }
    $verified += [ordered]@{
        digest = $digest
        size = $expectedSize
        acquired_from_registry = $acquired
    }
}

$manifestBlob = Join-Path $blobRoot $manifestHex
[IO.File]::WriteAllBytes($manifestBlob, $manifestBytes)
$index = [ordered]@{
    schemaVersion = 2
    manifests = @(
        [ordered]@{
            mediaType = [string]$manifest.mediaType
            digest = $manifestDigest
            size = $manifestBytes.Length
            annotations = [ordered]@{ 'org.opencontainers.image.ref.name' = 'latest' }
        }
    )
}
[IO.File]::WriteAllText(
    (Join-Path $stageRoot 'index.json'),
    (($index | ConvertTo-Json -Depth 5 -Compress) + [Environment]::NewLine),
    [Text.UTF8Encoding]::new($false)
)
[IO.File]::WriteAllText(
    (Join-Path $stageRoot 'oci-layout'),
    "{`"imageLayoutVersion`":`"1.0.0`"}`n",
    [Text.UTF8Encoding]::new($false)
)

$wslStage = Convert-ToWslPath $stageRoot
$importCommand = "tar -C '$wslStage' -cf - . | ctr -n moby images import " +
    "--base-name 'ghcr.io/$repository' --no-unpack --local -"
Invoke-WslCommand @('-d', $Distribution, '--', 'bash', '-lc', $importCommand) -AsRoot | Out-Null
if ($LASTEXITCODE -ne 0) {
    throw "Leased OCI import failed for $sourceImage"
}
Invoke-WslCommand @('-d', $Distribution, '--', 'docker', 'pull', $sourceImage) -AsRoot | Out-Null
if ($LASTEXITCODE -ne 0) {
    throw "Docker pull finalization failed for $sourceImage"
}
Invoke-WslCommand @('-d', $Distribution, '--', 'docker', 'tag', $sourceImage, $localImage) -AsRoot |
    Out-Null
if ($LASTEXITCODE -ne 0) {
    throw "Docker tag failed for $localImage"
}

$artifact = [ordered]@{
    schema_version = 1
    captured_at_utc = [DateTime]::UtcNow.ToString('o')
    acquisition_method = 'verified_windows_download_oci_lease_import'
    instance_id = $InstanceId
    source_image = $sourceImage
    local_harness_image = $localImage
    manifest_digest = $manifestDigest
    manifest_media_type = [string]$manifest.mediaType
    compressed_content_bytes = [int64](($descriptors | Measure-Object size -Sum).Sum)
    downloaded_content_count = $downloaded
    downloaded_content_bytes = $downloadedBytes
    content = $verified
}
New-Item -ItemType Directory -Path $ArtifactRoot -Force | Out-Null
$artifactPath = Join-Path $ArtifactRoot "$InstanceId.json"
[IO.File]::WriteAllText(
    (Join-Path (Get-Location) $artifactPath),
    (($artifact | ConvertTo-Json -Depth 5) + [Environment]::NewLine),
    [Text.UTF8Encoding]::new($false)
)
Write-Host "Verified image $sourceImage as $manifestDigest"
Write-Host "Harness tag $localImage"
Write-Host "Artifact $artifactPath"
