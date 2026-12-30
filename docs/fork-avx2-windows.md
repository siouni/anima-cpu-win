# Fork speed optimizations (AVX2 Windows)

AVX2-oriented CPU optimizations for the native Windows engine.

## Implementation

`build-win.ps1` targets AVX2, FMA/F16C/BMI2.

- `engine/ggml/src/ggml-cpu/fast/kq-matmul.cpp`: adapted fork RHS layout, packed tiles, cache-local
  weight streaming and integer accumulation to eight-column YMM vectors. Q4_K uses
  unsigned weight and signed activation; each pairwise int16 accumulator is bounded even
  over 32 elements. Q6_K uses biased activation, signed weights, and exact integer bias
  correction. Reuses existing Q8_K activation quantizer. Floating point operations use
  the same FMA gating and rounding order as the previous tiled kernel.
- `SD_FAST_MATMUL=0` restores existing matmul (all other portable improvements remain
  active). Unsupported types, narrow batches, unsupported layouts and reference mode
  automatically fall back.
- Fork's parallel row quantization and scalar-repeat fill in ggml, flat BPE lookup, T5
  reuse, adaptive tensor-load progress waits and parallel PNG compression. SnapRef
  conversion parallelized for independent tensors, including the previously ported Mix
  roles.
- No direct port of the AVX512 VNNI/BF16-specific fused DiT block or AVX512 fused VAE
  convolution. Linux-specific mmap/huge-page hints not transplanted. Existing compatible
  code remains in use instead. This is not the same machine or implementation as the
  fork's Ryzen AI Max+ benchmark.

## Source and attribution

Ported from [robustonian/anima-cpu](https://github.com/robustonian/anima-cpu),
upstream `patches/fast_ggml.patch` and `patches/fast_engine.patch`, retrieved 2026-12-29.
Source patch hashes (SHA-256):

- fast_ggml.patch: 16DA2AC0BE7614EAF85EC1EF36F089C8AAE26023904C779A7265FF3AC40FFBD0
- fast_engine.patch: D30CF83005C9883CCADBFBCD482A89E400F2EC16F9F8316E49CB7D6F9F123762

See [NOTICE.md](../NOTICE.md) for license notices.
