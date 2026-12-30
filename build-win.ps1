[CmdletBinding()]
param([ValidateRange(1,32)][int]$Jobs=4)
$ErrorActionPreference='Stop'
$root=$PSScriptRoot
$engine=Join-Path $root 'engine'
$b=Join-Path $root 'build/engine'
cmake -S $engine -B $b -G 'Visual Studio 17 2022' -A x64 "-DSD_MSVC_MP_COUNT=$Jobs" -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_AVX512=OFF -DGGML_AVX512_VBMI=OFF -DGGML_AVX512_VNNI=OFF -DGGML_AVX512_BF16=OFF -DGGML_AVX_VNNI=OFF -DGGML_LLAMAFILE=ON -DSD_CUDA=OFF -DSD_VULKAN=OFF -DSD_OPENSSL=OFF -DSD_WEBM=OFF -DSD_WEBP=OFF -DSD_SERVER_BUILD_FRONTEND=OFF -DSD_BUILD_SHARED_LIBS=OFF -DSD_BUILD_SHARED_GGML_LIB=OFF
if($LASTEXITCODE){throw 'Engine configuration failed'}
cmake --build $b --config Release --target sd-cli --parallel $Jobs
if($LASTEXITCODE){throw 'Engine build failed'}
$exe=Join-Path $b 'bin/Release/sd-cli.exe'
& $exe --version
if($LASTEXITCODE){throw 'CLI smoke failed'}
Copy-Item -LiteralPath $exe -Destination (Join-Path $root 'sd-cli.exe') -Force
