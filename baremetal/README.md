# `ttmx` Bare-Metal Blackhole Engines (`baremetal/`)

Zero TT-Metal, zero Docker, zero PyTorch on device. Direct **C++20 + 5-RISC Blackhole Tensix firmware** (`BRISC`, `NCRISC`, `TRISC0..2`) running over KMD on Tenstorrent Blackhole (`1× P150a` & `4× Blackhole QuietBox 2`).

## Included Reference Engines

| Model | Device Firmware | Host Runtime & C ABI | CLI / Tools |
|---|---|---|---|
| **DiffusionGemma-26B-A4B-it** (256-tok block diffusion) | `src/brisc_dg.cpp`, `src/worker_dg.cpp` | `src/dg_runtime.{h,cpp}`, `src/dg_c_api.{h,cpp}` | `src/dg_cli.cpp`, `tools/convert_diffusiongemma.py`, `tools/repack_dg_bfp4.py`, `tools/ttmx_diffusion_serve.py` |
| **Qwen4-35B-A3B** (MoE + GDN + BFP4 GPTQ) | `src/brisc_q4_dec.cpp`, `src/worker_q4_dec.cpp` | `src/q4_runtime.{h,cpp}`, `src/q4_c_api.{h,cpp}` | `src/q4_cli.cpp` |
| **Inkling-2-Mini (+ 3L MTP)** (looped transformer + shared spec decode) | `src/brisc_ink_dec.cpp`, `src/worker_ink_dec.cpp` | `src/ink_runtime.{h,cpp}`, `src/ink_c_api.{h,cpp}` | `src/ink_cli.cpp` |
| **Muse-Glimmer-1.5-30B** (all-BFP4 GPTQ + LM-head) | `src/brisc_gl_dec.cpp`, `src/worker_gl_dec.cpp` | `src/gl_runtime.{h,cpp}`, `src/gl_c_api.{h,cpp}` | `src/gl_cli.cpp` |
| **NemoChonk-Nano-95B** (4-chip QB2 decode + prefill + vision) | `src/brisc_nc_{dec,pf,vis}.cpp`, `src/worker_nc_dec.cpp` | `src/nc_runtime.{h,cpp}` | `src/nc_spec_cli.cpp`, `src/nc_vis_cli.cpp` |

Also includes **`tools/quant_quality_eval.py`**: universal 4-metric quantization quality gate (**TV**, **CVaR 1% / 10%**, exact full-vocab **LDD**, and **Confident Flips ≥ 1 nat** / Preserved Continuations) supporting `q4`, `ink`, `gl`, and HuggingFace BF16 reference backends.

## Building from Source

Requires `g++` (C++20) and Tenstorrent's SFPI RISC-V cross-compiler (`/opt/tenstorrent/sfpi/compiler/bin/riscv-tt-elf-g++`):

```bash
cd baremetal

# DiffusionGemma-26B-A4B (shared library + CLI)
python3 make.py _out/dg-run _out/libdg_regen.so

# Qwen4-35B-A3B
python3 make.py _out/libqwen4_regen.so

# Inkling-2-Mini (+ MTP)
python3 make.py _out/libinkling2_regen.so

# Muse-Glimmer-1.5-30B
python3 make.py _out/libglimmer_regen.so
```

### Mandatory Forbidden RV32F Instruction Check

Blackhole Tensix RISCs do not implement RV32F `fdiv.s`, `fsqrt.s`, `fcvt.w.s`, or `rtz` in hardware. Always verify `0` forbidden instructions across all 5 ELFs after any firmware change:

```bash
for f in _out/brisc_dg.elf _out/worker_dg_*.elf; do
  n=$(/opt/tenstorrent/sfpi/compiler/bin/riscv-tt-elf-objdump -d "$f" | grep -E "fdiv\.|fsqrt\.|fcvt\.w\.s|rtz" | wc -l)
  echo "$(basename "$f"): forbidden=$n"
done
```

## License

Apache-2.0 (`LICENSE`, `NOTICE`, `THIRD_PARTY_LICENSES.md`).
