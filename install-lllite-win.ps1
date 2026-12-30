[CmdletBinding()]
param([string]$ModelDir)
$ErrorActionPreference='Stop'
$root=Split-Path -Parent $MyInvocation.MyCommand.Path
if(!$ModelDir){$ModelDir=Join-Path $root 'models-win'}
$dir=Join-Path $ModelDir 'lllite'
New-Item -ItemType Directory -Force $dir | Out-Null
$manifest=@'
anima-lllite-any-test-like-v2.safetensors|16403008|8863424f04a2445815a827b22cbda557a085d2752e05fab54a2b303821a9e3b2
anima-lllite-depth-1.safetensors|7864128|81357e51cd59874b4fbdda1eb3117aa73eafe36cc7efb9cf80a152d6bc8d0602
anima-lllite-inpainting-v2.safetensors|65772872|5242e677d2be34ee70ca7c97c3b14ff5ee49838c03fc1e60ac4852a180db6ef5
anima-lllite-lineart-1.safetensors|7787888|1abfde93493445390632788339627c37c69c7792aef1e8104cf15ea5f2d379e9
anima-lllite-pose-1.safetensors|23310040|ddb543be5e74ce8ca79ae45807aa0c1328a4888e00706727c6fd7100dde7c864
anima-lllite-scribble-1.safetensors|7864128|cbc391a66cbb7e58b9007fae6f74aad91c479024589411c24bb7b70b945751c3
'@
foreach($row in $manifest.Trim().Split([char]10)){
    $name,$size,$sha=$row.Trim().Split('|')
    $dest=Join-Path $dir $name
    $part="$dest.part"
    if(Test-Path -LiteralPath $dest){
        if((Get-Item -LiteralPath $dest).Length -ne [long]$size -or (Get-FileHash -LiteralPath $dest -Algorithm SHA256).Hash -ne $sha){throw "Existing model failed validation: $dest"}
    } else {
        if(!(Test-Path -LiteralPath $part) -or (Get-Item -LiteralPath $part).Length -ne [long]$size){
            & curl.exe --fail --location --retry 3 --continue-at - --output $part "https://huggingface.co/kohya-ss/Anima-LLLite/resolve/main/$name"
            if($LASTEXITCODE){throw "Download failed: $name"}
        }
        if((Get-Item -LiteralPath $part).Length -ne [long]$size -or (Get-FileHash -LiteralPath $part -Algorithm SHA256).Hash -ne $sha){throw "Hash mismatch: $part"}
        Move-Item -LiteralPath $part -Destination $dest
    }
    Write-Output "Verified: $name"
}
