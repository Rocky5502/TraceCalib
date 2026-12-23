$ErrorActionPreference = "Stop"
$log = Join-Path $PSScriptRoot "..\artifacts\wsl_install.log"
Start-Transcript -Path $log -Force
try {
    wsl.exe --install --no-distribution
    if ($LASTEXITCODE -ne 0) {
        throw "wsl --install returned exit code $LASTEXITCODE"
    }
}
finally {
    Stop-Transcript
}
