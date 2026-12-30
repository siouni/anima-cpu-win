# SnapRef Mix – native Windows CPU

Mix assigns a reference role and strength to each image, using the existing merged
SnapRef v3 adapter.

## GUI

In the left Input pane, open SnapRef, enable Use, then select **個別参照 (Mix)**. Add up to
8 active images.
Each visible reference image has its role (char / cs / style) and linear strength
(0..2) directly below its preview. Use the page buttons for additional references.
Zero excludes that picture. The two-character checkbox maps all character
roles to char_duo / duo respectively; one picture per character and at most
two character pictures, with style pictures still allowed up to eight total.
Char_duo and mixed-role combinations are experimental, not separately trained.

Fidelity (0..1) is shared by the references. At 1, negative CFG does not read
the pictures. Below 1, the negative reference strengths are multiplied by
1-fidelity. At CFG=1 there is no negative prediction, so fidelity has no effect.
Reference resolution defaults to 0.25 MP for the existing CPU-oriented GUI
(ComfyUI Mix uses 1 MP); adjust if needed. Cache is optional.

## CLI

```powershell
.\sd-cli.exe --diffusion-model models-win/anima-turbo-v1.2b-q4.gguf `
  --llm models-win/qwen3-q4.gguf --vae models-win/vae.safetensors `
  --taesd models-win/taew.safetensors --mmap --attn-type flash `
  --snapref models-win/snapref_v3.safetensors --snapref-mode mix `
  -r character.png -r style.png --snapref-mix-modes char,style `
  --snapref-mix-weights 1,0.8 --snapref-mix-fidelity 1 `
  -p "a garden" -W 512 -H 512 --steps 4 --cfg-scale 1 `
  --sampling-method euler --scheduler beta -t 4 -s 42 -o mix.png
```

With two characters, use roles char_duo / duo for the character pictures
and style for style pictures. All three per-picture roles must correspond
to the order of the `-r` arguments. CLI options:

    --snapref-mode mix --snapref-mix-modes char,style --snapref-mix-weights 1,0.8 --snapref-mix-fidelity 1 -r character.png -r style.png

Defaults when omitted: first picture char, subsequent pictures style; shared
--snapref-strength (1); fidelity 1. If explicitly provided, the modes and
weights lists must have exactly one entry per -r. Invalid roles or weights,
over eight active pictures, or more than two character references in a
two-character mix produce explicit errors. Weights zero omit reference
encoding; if all are zero, bypass the entire SnapRef adapter.
GUI skips the unused files as well; the direct CLI can still read the
original image files before the generation program filters the references.

## Engine semantics

Each picture is encoded independently in its role's embedding and branch
LoRA. For ordinary character pictures the target reads cached K/V from block
0. Style pictures are absent from the first round(10/28 * depth) blocks
(10 for 28-block Anima, 14 for 40-block variants). For each block, concatenate
only the K/V that are read and the target's own K/V; add log(linear strength)
to the reference keys' attention scores. Negative CFG multiplies that
strength by 1-fidelity. This is mathematically equivalent to the original
Mix CPU additive-mask fallback (separate cond/uncond forwards in this native
CPU implementation, rather than the original's combined GPU-batch path).
Duo target branches are unioned across active modes and added exactly once,
only for reference-reading calls; base target LoRA always applies when a
nonzero SnapRef adapter is active. No per-reference spatial masks.

Mix caches include model/adapter identity, reference content and role; strength
and fidelity are reading-time options and do not change K/V. Existing
single-mode cache keys remain unchanged. Reference-time LLLite is suppressed,
so adding/removing target-only LLLite does not invalidate the reference cache.
A separate reference-guidance (ref_guidance) algorithm is not included.

Source: `engine/src/model/diffusion/anima_snapref.hpp` and `gui/main.cpp`.

## License and source

Based on the ArcAnima/SnapRef ComfyUI Mix implementation (mix.py, mix_rules.py,
mix_attention.py): https://github.com/ArcAnima/SnapRef. See [NOTICE.md](../NOTICE.md)
and the SnapRef v3 model card for the separate code and weight licenses.
