[CmdletBinding()]
param([Parameter(Mandatory)][string]$OutputDirectory,[string]$Name='anima-cpu-win-windows-x64-avx2')
$ErrorActionPreference='Stop'
if($Name -notmatch '^[A-Za-z0-9._-]+$'){throw 'Invalid archive name'}
$root=$PSScriptRoot
New-Item -ItemType Directory -Force $OutputDirectory|Out-Null
$dist=(Resolve-Path -LiteralPath $OutputDirectory).Path
$stage=Join-Path $dist $Name
$zip=Join-Path $dist "$Name.zip"
if((Test-Path $stage) -or (Test-Path $zip)){throw 'Package destination exists; choose a new name or output directory'}
New-Item -ItemType Directory -Path $stage|Out-Null
foreach($f in @('sd-cli.exe','anima-gui.exe','README.md','LICENSE','NOTICE.md','SOURCE-REVISIONS.txt','install-models-win.bat','install-snapref-win.bat','install-lllite-win.bat','install-models-win.ps1','install-lllite-win.ps1')){
  Copy-Item -LiteralPath (Join-Path $root $f) -Destination $stage
}
Copy-Item -LiteralPath (Join-Path $root 'licenses') -Destination $stage -Recurse
Copy-Item -LiteralPath (Join-Path $root 'docs') -Destination $stage -Recurse
New-Item -ItemType Directory -Path (Join-Path $stage 'gui')|Out-Null
Copy-Item -LiteralPath (Join-Path $root 'gui/README.md') -Destination (Join-Path $stage 'gui')
Compress-Archive -LiteralPath $stage -DestinationPath $zip -CompressionLevel Optimal
$hash=(Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash.ToLowerInvariant()
"$hash  $Name.zip"|Set-Content -LiteralPath "$zip.sha256" -Encoding ascii
Write-Output "PACKAGE_OK $zip"
