# Run by dot sourcing: . .\Paths.ps1
# Only sets paths for this terminal. No downloads.
Set-Location $PSScriptRoot
$env:TEMP = $env:TMP = "$PSScriptRoot\temp"
$env:PIP_CACHE_DIR = "$PSScriptRoot\cache\pip"
$env:HF_HOME = "$PSScriptRoot\cache\hf"
$env:TORCH_HOME = "$PSScriptRoot\cache\torch"
$env:PIP_DISABLE_PIP_VERSION_CHECK = '1'
New-Item -ItemType Directory -Force -Path $env:TEMP,$env:PIP_CACHE_DIR,"$PSScriptRoot\models\v3" | Out-Null
