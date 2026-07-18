param(
  [Parameter(Mandatory=$true)][string]$ModelDir,
  [string]$Profile = "configs/k3-release-gates.yaml",
  [string]$ArtifactDir = "artifacts"
)
$ErrorActionPreference = "Stop"
New-Item -ItemType Directory -Force -Path $ArtifactDir | Out-Null
k3ctl inspect $ModelDir --output "$ArtifactDir/k3-inventory.json"
k3ctl validate-checkpoint $ModelDir --profile $Profile --output "$ArtifactDir/k3-gate.json"
k3ctl plan configs/k3-nvl72.yaml --inventory "$ArtifactDir/k3-inventory.json" --output "$ArtifactDir/k3-plan.json"
Write-Host "release gates passed; artifacts are in $ArtifactDir"
