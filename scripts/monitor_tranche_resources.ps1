param(
    [Parameter(Mandatory = $true)]
    [int]$ProcessId,
    [Parameter(Mandatory = $true)]
    [string]$OutputPath,
    [int]$IntervalSeconds = 30
)

$resolvedOutput = [System.IO.Path]::GetFullPath($OutputPath)
$parent = Split-Path -Parent $resolvedOutput
New-Item -ItemType Directory -Force -Path $parent | Out-Null
"sampled_at_utc,gpu_name,memory_total_mib,memory_used_mib,temperature_c,utilization_percent" |
    Set-Content -LiteralPath $resolvedOutput -Encoding utf8

while (Get-Process -Id $ProcessId -ErrorAction SilentlyContinue) {
    $timestamp = (Get-Date).ToUniversalTime().ToString("o")
    $sample = & nvidia-smi `
        --query-gpu=name,memory.total,memory.used,temperature.gpu,utilization.gpu `
        --format=csv,noheader,nounits
    if ($LASTEXITCODE -eq 0 -and $sample) {
        "$timestamp,$sample" | Add-Content -LiteralPath $resolvedOutput -Encoding utf8
    }
    Start-Sleep -Seconds $IntervalSeconds
}
