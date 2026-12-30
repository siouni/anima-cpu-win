# SnapRef v3 reference modes

SnapRef conditions generation on one or more reference images. The Windows CPU engine
supports the merged SnapRef v3 adapter, including character, style and two-character
reference modes.

## Usage

Run `install-snapref-win.bat` to install the adapter.

In the GUI, enable SnapRef and select the reference mode and images. Multiple pictures
in cs/char mode are intended to describe the same character. Style mode uses the
reference for style; describe the subject and scene in the prompt. Duo accepts one or
two reference pictures, one per character (with one picture, describe the missing
character in the prompt).

```powershell
.\sd-cli.exe --diffusion-model models-win/anima-turbo-v1.2b-q4.gguf `
  --llm models-win/qwen3-q4.gguf --vae models-win/vae.safetensors `
  --taesd models-win/taew.safetensors --mmap --attn-type flash `
  --snapref models-win/snapref_v3.safetensors --snapref-mode style `
  -r style.png `
  -p "red fox, forest" -W 512 -H 512 --steps 4 --cfg-scale 1 `
  --sampling-method euler --scheduler beta -t 4 -s 42 -o style-result.png

.\sd-cli.exe --diffusion-model models-win/anima-turbo-v1.2b-q4.gguf `
  --llm models-win/qwen3-q4.gguf --vae models-win/vae.safetensors `
  --taesd models-win/taew.safetensors --mmap --attn-type flash `
  --snapref models-win/snapref_v3.safetensors --snapref-mode duo `
  -r char1.png -r char2.png `
  -p "two characters, garden" -W 512 -H 512 --steps 4 --cfg-scale 1 `
  --sampling-method euler --scheduler beta -t 4 -s 42 -o duo.png
```

Direct CLI: `--snapref-mode cs|char|style|duo|char_duo`, with repeated `-r` arguments.
To assign different modes and strengths to each reference, see
[SnapRef Mix](snapref-mix-windows.md).

## Reference behavior and limitations

References are encoded independently; cached K/V are concatenated, not stitched. No
spatial masks or guarantees of positions are provided. Dedicated `ref_guidance` is not
included. The `char_duo` combination is experimental and not separately trained.

## Implementation

The merged v3 adapter contains cs, char, style and duo embedding rows and three extra
LoRA branches.

| Mode | Reference embedding | Reference projections | Target projections |
|---|---|---|---|
| cs | cs | base ref | base tgt |
| char | char | base ref | base tgt |
| style | style | base ref + style | base tgt |
| duo | duo | base ref + duo_ref | base tgt + duo_tgt when reading references |
| char_duo | char | base ref + duo_ref | base tgt + duo_tgt when reading references |

The adapter contains 224 style projections, 224 duo_ref projections and 112 duo_tgt
projections. Each delta is computed as up(down(x)) * alpha/rank and added after the base
stream LoRA. Branches retain separate low-rank tensors using the same Q8_0/F16/BF16/F32
settings. In the negative branch of ordinary CFG, the base target LoRA remains active
and the target mode branch is inactive. The two target views share the base tensors.

Unsupported adapter weights fail branch-mode validation. Cache keys retain the old
cs/char behavior; new branch modes include a version tag so incompatible experimental
caches cannot be reused.

Source: `engine/src/model/diffusion/anima_snapref.hpp` and `gui/main.cpp`.

## License and source

Mode semantics reference [ArcAnima/SnapRef](https://github.com/ArcAnima/SnapRef). Code
and model licenses are separate; see [project notices](../NOTICE.md) and the
[SnapRef v3 model repository](https://huggingface.co/0ppxnhximxr/snapref-v3).
