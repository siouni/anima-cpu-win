[CmdletBinding()]
param([ValidateRange(1,32)][int]$Jobs=4)
$ErrorActionPreference='Stop'
$root=$PSScriptRoot
$dep=Join-Path $root 'gui/deps'
New-Item -ItemType Directory -Force $dep|Out-Null
$zip=Join-Path $dep 'wxWidgets-3.2.12.zip'
$sha='1F7EC935DDDBBA5CF454795DC255EF1E21C668533F5A5951A6034F2949C80433'
if(!(Test-Path -LiteralPath $zip)){
  curl.exe --fail --location --retry 3 --output "$zip.part" 'https://github.com/wxWidgets/wxWidgets/releases/download/v3.2.12/wxWidgets-3.2.12.zip'
  if($LASTEXITCODE){throw 'wxWidgets download failed'}
  if((Get-FileHash "$zip.part" -Algorithm SHA256).Hash -ne $sha){throw 'wxWidgets SHA256 mismatch'}
  Move-Item -LiteralPath "$zip.part" -Destination $zip
}
if((Get-FileHash $zip -Algorithm SHA256).Hash -ne $sha){throw 'wxWidgets SHA256 mismatch'}
$wx=Join-Path $dep 'wxWidgets-3.2.12'
if(!(Test-Path -LiteralPath (Join-Path $wx 'CMakeLists.txt'))){
  New-Item -ItemType Directory -Force $wx|Out-Null
  tar.exe -xf $zip -C $wx
  if($LASTEXITCODE -or !(Test-Path -LiteralPath (Join-Path $wx 'CMakeLists.txt'))){throw 'wxWidgets extraction failed'}
}
$b=Join-Path $root 'build/gui'
cmake -S (Join-Path $root 'gui') -B $b -G 'Visual Studio 17 2022' -A x64 "-DCMAKE_CXX_FLAGS=/MP$Jobs"
if($LASTEXITCODE){throw 'GUI configuration failed'}
cmake --build $b --config Release --target anima-gui --parallel $Jobs
if($LASTEXITCODE){throw 'GUI build failed'}
Copy-Item -LiteralPath (Join-Path $b 'bin/Release/anima-gui.exe') -Destination (Join-Path $root 'anima-gui.exe') -Force
