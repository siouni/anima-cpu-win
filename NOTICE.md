# Source and third-party notices

Personal experimental Windows port of
[sepiablue-ai/anima-cpu](https://github.com/sepiablue-ai/anima-cpu), upstream
0e394ff0858e567723b653339bf0c8b6ed8f849c (MIT; original LICENSE retained).
- [sepiablue-ai/stable-diffusion.cpp](https://github.com/sepiablue-ai/stable-diffusion.cpp)
  c449be7456c99cf9799ea38de7a3931758d34505; upstream leejet/stable-diffusion.cpp MIT,
  SnapRef portions Apache-2.0 (LICENSE-SnapRef retained).
- [leejet/ggml](https://github.com/leejet/ggml) 5db9ef67837ac4595b7d1470ef8070bf6c69b0f3
  (MIT).
- [robustonian/anima-cpu](https://github.com/robustonian/anima-cpu) MIT; AVX2
  adaptations of fast_engine.patch and fast_ggml.patch; see docs/fork-avx2-windows.md
  for original patch hashes and modifications.
- [wxWidgets](https://github.com/wxWidgets/wxWidgets/releases/tag/v3.2.12) 3.2.12,
  wxWindows Library Licence v3.1 and bundled dependency notices in licenses/.
- Anima-LLLite implementation follows
  [kohya-ss/ComfyUI-Anima-LLLite](https://github.com/kohya-ss/ComfyUI-Anima-LLLite). See
  docs/lllite-windows.md and original project license.
- Other embedded dependency notices are retained in source headers and license files;
  see licenses/.

Windows port modifications: Win32 memory/cache, native wxWidgets GUI, portable CPU
acceleration, SnapRef modes/Mix, LLLite implementation, portable release layout. The
engine and ggml directories contain modified source code. No model weights are furnished in this code
distribution. Model license terms and attribution are provided separately with the
corresponding model distributions.
