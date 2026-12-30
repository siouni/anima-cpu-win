# Anima ControlNet-LLLite

LLLite supplies image-based conditions to Anima, such as pose, lineart, depth or
inpainting. The Windows CPU implementation reads an external control image and adapter
weights.

## Installation and usage

Run `install-lllite-win.bat` to place the adapter files in `models-win/lllite/`.

In the GUI, enable LLLite, select a model and control image, and set the strength. The
command-line equivalent is:

```powershell
.\sd-cli.exe --diffusion-model models-win/anima-base-v1.0-q4.gguf `
  --llm models-win/qwen3-q4.gguf --vae models-win/vae.safetensors `
  --taesd models-win/taew.safetensors --mmap --attn-type flash `
  --lllite models-win/lllite/anima-lllite-any-test-like-v2.safetensors `
  --control-image control.png --lllite-strength 1 `
  -p "cute orange tabby cat" -W 512 -H 512 --steps 30 --cfg-scale 4 `
  --sampling-method euler --scheduler simple -t 4 -s 42 -o controlled.png
```

Base v1.0 is the intended base for any-test-like-v2 and inpainting-v2. The older lineart/depth/pose/scribble adapters target Preview3.

### Inpainting

Use the original image as both `-i` and `--control-image`, specify a mask (white
to edit, black to keep) and denoise strength.

```powershell
.\sd-cli.exe --diffusion-model models-win/anima-base-v1.0-q4.gguf `
  --llm models-win/qwen3-q4.gguf --vae models-win/vae.safetensors `
  --taesd models-win/taew.safetensors --mmap --attn-type flash `
  --lllite models-win/lllite/anima-lllite-inpainting-v2.safetensors `
  --control-image input.png -i input.png --mask mask.png --strength 0.75 `
  -p "a cat with blue eyes" -W 512 -H 512 --steps 30 --cfg-scale 4 `
  --sampling-method euler --scheduler simple -t 4 -s 42 -o inpaint.png
```

Native CLI parameters: `--lllite <path>`, `--lllite-strength <float>` (default 1, range
-10..10), `--control-image <path>`; for 4-channel weights also pass `-i <image>`,
`--mask <mask>`, `--strength <float>`.

## Limitations

- One LLLite adapter for a single still image at a time, active throughout the denoising
  steps.
- No per-step scheduling, multiple LLLite adapters, ASPP or raw legacy unnamed weight
  format.
- Hires is not supported in combination with LLLite.
- Pose/depth/lineart maps must be supplied externally; automatic preprocessing is not
  included.
- SnapRef target-pass integration runs separately from its reference pass.

## Implementation

Native C++/ggml implementation, following the v2 named keys and equations. The original BF16
safetensors are read directly and converted in memory to F32 projections and F16
convolution weights. The RGB conditioning CNN runs once per image/resolution; condition
features are reused at each denoising call. FiLM, depth embeddings, Q/K/V, cross-Q and
MLP layer1 pre-projection corrections are supported.

## License and source

Implementation references
[kohya-ss/ComfyUI-Anima-LLLite](https://github.com/kohya-ss/ComfyUI-Anima-LLLite)
(Apache-2.0) and the
[sd-scripts training guide](https://github.com/kohya-ss/sd-scripts/blob/main/docs/anima_train_control_net_lllite.md).

Adapter weights are separately downloaded from
[kohya-ss/Anima-LLLite](https://huggingface.co/kohya-ss/Anima-LLLite), under the
CircleStone Labs Non-Commercial License as specified by the model author. See
[project notices](../NOTICE.md) for code attribution.
