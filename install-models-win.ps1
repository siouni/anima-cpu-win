[CmdletBinding()]
param([string]$ModelDir=(Join-Path $PSScriptRoot 'models-win'),[string]$FromDirectory,[switch]$SnapRef)
$ErrorActionPreference='Stop'
New-Item -ItemType Directory -Force $ModelDir|Out-Null
$rows=@(
'qwen3-q4.gguf|383270080|7ba759e9ce54b7d059d19a64aa6f6365ac07cc522fdd33c34ccec4487f37b798|https://huggingface.co/mradermacher/Qwen3-0.6B-Base-GGUF/resolve/main/Qwen3-0.6B-Base.Q4_K_S.gguf',
'vae.safetensors|253806246|a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f|https://huggingface.co/Comfy-Org/Qwen-Image/resolve/main/split_files/vae/qwen_image_vae.safetensors',
'taew.safetensors|22642902|04766eac0221b5390b985ae3fdcca652cbb4b1e8b82b28ea7ff89dfad1b1a93f|https://raw.githubusercontent.com/madebyollin/taehv/0ad83bb8fdc48e9e94138704e939d500a3b43660/safetensors/taew2_1.safetensors')
if($SnapRef){$rows+='snapref_v3.safetensors|763737160|bb386052eb97e8339c26711c05d297fbd5e7e555dedf29ab2f01542b62bbc655|https://huggingface.co/0ppxnhximxr/snapref-v3/resolve/main/snapref_v3.safetensors'}
foreach($row in $rows){
  $name,$bytes,$sha,$url=$row.Split('|',4)
  $dest=Join-Path $ModelDir $name; $part="$dest.part"
  if(!(Test-Path -LiteralPath $dest)){
    if($FromDirectory){Copy-Item -LiteralPath (Join-Path $FromDirectory $name) -Destination $part -Force}
    elseif(!(Test-Path $part) -or (Get-Item $part).Length -ne [long]$bytes){curl.exe --fail --location --retry 3 --continue-at - --output $part $url; if($LASTEXITCODE){throw "Download failed: $name"}}
    if((Get-Item $part).Length -ne [long]$bytes -or (Get-FileHash $part).Hash -ne $sha){throw "Hash mismatch: $part"}
    Move-Item -LiteralPath $part -Destination $dest
  }
  if((Get-Item $dest).Length -ne [long]$bytes -or (Get-FileHash $dest).Hash -ne $sha){throw "Existing model failed validation: $dest"}
  Write-Output "Verified: $name"
}
foreach($name in @('anima-base-v1.0-q4.gguf','anima-turbo-v1.2b-q4.gguf')){
 if(!(Test-Path (Join-Path $ModelDir $name))){Write-Output "Obtain $name separately from the model repository, then place in $ModelDir"}
}
