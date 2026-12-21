# Custom Kernel Provenance & Dual-Pin Compatibility Audit

All custom kernels under `nemochonk_tt/kernels/` and Python op wrappers under `nemochonk_tt/` are **standalone**: they build using only files inside this repository plus the public `tt-metal` kernel API headers (`api/compute/*`, `api/dataflow/*`, `api/compile_time_args.h`). Zero `#include` or Python imports reference `models/demos/*`, `models/tt_transformers`, or any other model tree on either pin. This invariant is enforced mechanically by `preflight_check.py` and `ttmx/tests/test_kernel_standalone.py`.

## 1. Vendored Helpers (`nemochonk_tt/kernels/vendor/llk_helpers/` & `nemochonk_tt/unified_kernel_descriptor.py`)

All vendored files below originate from Tenstorrent's `tt-metal` repository (Apache-2.0 licence; original SPDX headers preserved) at commit `8c48a109` (packaged in `ghcr.io/tenstorrent/tt-metal/tt-inference-server-src-release:0.17.0-8c48a10-f52987a`):

| Local Path | Upstream Source Path (at `tt-metal` `8c48a109`) | Licence | Local Changes |
|---|---|---|---|
| `nemochonk_tt/unified_kernel_descriptor.py` | `models/demos/deepseek_v3_b1/unified_kernel_descriptor.py` | Apache-2.0 | Injects `TTMX_TT_METAL_V86=1` define when running on `tt-metal >= 0.86.0`; otherwise verbatim. |
| `nemochonk_tt/kernels/vendor/llk_helpers/kernel_op_api.hpp` | `models/demos/deepseek_v3_b1/kernel_includes/tt_metal/include/compute_kernel_api/kernel_op_api.hpp` | Apache-2.0 | Guarded optional `kernel_profiler.hpp` includes with `__has_include` for `v0.86.0` header layout. |
| `nemochonk_tt/kernels/vendor/llk_helpers/deepseek_compute_kernel_hw_startup.h` | `models/demos/deepseek_v3_b1/kernel_includes/tt_metal/include/compute_kernel_api/deepseek_compute_kernel_hw_startup.h` | Apache-2.0 | Verbatim. |
| `nemochonk_tt/kernels/vendor/llk_helpers/custom_mm.h` | `models/demos/deepseek_v3_b1/kernel_includes/tt_metal/include/compute_kernel_api/custom_mm.h` | Apache-2.0 | Updated relative `#include "llk_api/..."` to point to local `vendor/llk_helpers/llk_api/`. |
| `nemochonk_tt/kernels/vendor/llk_helpers/llk_api/llk_math_custom_mm_api.h` | `models/demos/deepseek_v3_b1/kernel_includes/tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_math_custom_mm_api.h` | Apache-2.0 | Updated relative `#include` to `../llk_lib/llk_math_custom_mm.h`. |
| `nemochonk_tt/kernels/vendor/llk_helpers/llk_api/llk_unpack_AB_custom_mm_api.h` | `models/demos/deepseek_v3_b1/kernel_includes/tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_unpack_AB_custom_mm_api.h` | Apache-2.0 | Updated relative `#include` to `../llk_lib/llk_unpack_AB_custom_mm.h`. |
| `nemochonk_tt/kernels/vendor/llk_helpers/llk_lib/llk_math_custom_mm.h` | `models/demos/deepseek_v3_b1/kernel_includes/tt_metal/third_party/tt_llk/tt_llk_blackhole/llk_lib/llk_math_custom_mm.h` | Apache-2.0 | Verbatim. |
| `nemochonk_tt/kernels/vendor/llk_helpers/llk_lib/llk_unpack_AB_custom_mm.h` | `models/demos/deepseek_v3_b1/kernel_includes/tt_metal/third_party/tt_llk/tt_llk_blackhole/llk_lib/llk_unpack_AB_custom_mm.h` | Apache-2.0 | Verbatim. |

All other `.cpp` kernels under `nemochonk_tt/kernels/` are original NemoChonk-TT kernels (Apache-2.0, Lottolabs), with `nemochonk_experts_kernel.cpp`, `nemochonk_grouped_experts_kernel.cpp`, `nemochonk_grouped_pack.cpp`, and `nemochonk_grouped_combine.cpp` adapted from our P150 Qwen4 MoE kernels (Apache-2.0).

## 2. Dual-Pin Compute Compatibility Layer (`nemochonk_tt/kernels/tt_compute_compat.h`)

`tt-metal` `v0.86.0` (commit `33a2dc1c` / image `sha256:44e142d9...`) completed the **Compute API Split** (`tt-metal#35739`), separating one-time hardware startup from per-op short inits and removing legacy combined inits (`init_sfpu`, `unary_op_init_common`, `copy_tile_to_dst_init_short*`, `mm_init`, `transpose_wh_*`).

`tt_compute_compat.h` provides 7 inline helpers under `namespace ckernel`, selected by `-DTTMX_TT_METAL_V86=1` (emitted by `nemochonk_tt/ops.py:ttmx_v86_defines()` when `ttnn.__version__ >= 0.86` or `compute_kernel_hw_startup.h` is present):

| Helper | Pinned (`8c48a109`, v0.17.0) | Candidate (`v0.86.0+`, `TTMX_TT_METAL_V86`) | Upstream Replacement Header |
|---|---|---|---|
| `ttmx_compute_hw_startup(icb, ocb)` | `init_sfpu(icb, ocb)` | `compute_kernel_hw_startup(icb, ocb)` (called ONCE at top of `kernel_main`) | `api/compute/compute_kernel_hw_startup.h` |
| `ttmx_unary_reinit(icb, ocb)` | `unary_op_init_common(icb, ocb)` | `reconfig_data_format_srca(icb); pack_reconfig_data_format(ocb); copy_init(icb);` | `api/compute/reconfig_data_format.h`, `api/compute/tile_move_copy.h` |
| `ttmx_copy_init(cb)` | `copy_tile_to_dst_init_short(cb)` | `copy_init(cb)` | `api/compute/tile_move_copy.h` |
| `ttmx_copy_init_with_dt(old_cb, new_cb)` | `copy_tile_to_dst_init_short_with_dt(old_cb, new_cb)` | `reconfig_data_format_srca(old_cb, new_cb); copy_init(new_cb);` | `api/compute/reconfig_data_format.h`, `api/compute/tile_move_copy.h` |
| `ttmx_matmul_init(a, b, out)` | `mm_init(a, b, out)` | `reconfig_data_format(b, a); pack_reconfig_data_format(out); matmul_init(a, b);` | `api/compute/matmul.h` |
| `ttmx_transpose_init(in, out)` | `transpose_wh_init(in, out)` | `reconfig_data_format_srca(in); pack_reconfig_data_format(out); transpose_init(in);` | `api/compute/transpose.h` |
| `ttmx_transpose_tile(in, it, id)` | `transpose_wh_tile(in, it, id)` | `transpose_tile(in, it, id)` | `api/compute/transpose.h` |

## 3. Semantics Audit (`pinned` vs `v0.86.0`)

1. **FP32 destination accumulation (`DST_ACCUM_MODE`):** `copy_init` and `transpose_init` default to `template <bool is_fp32_dest_acc_en = DST_ACCUM_MODE>`, matching our `ComputeConfigDescriptor(fp32_dest_acc_en=True)` on all FP32 kernels.
2. **Rounding mode (RNE):** All BF16 output conversions continue to use explicit `typecast_tile<Float32, Float16_b>` (round-to-nearest-even) rather than `pack_tile` truncation.
3. **BF16 `-0.0` / denormal preservation & `silu_tile` 1-ULP:** In `v0.86.0`, `copy_init` keeps Src zero-substitution disabled for BF16/FP32 (`_configure_copy_zero_flag_state_`) and flushes FP8 zeros only; matmul and eltwise-binary re-establish their own defaults. `silu_tile` in FP32 differs from `pinned` by at most 1 FP32 ULP (`5.59e-9` to `2.98e-8` across `K2_GDPConv`, `K2_GDPConvL2`, `Prefill_GDPConvSplit`), while `K2_GDPSuper_M1` BF16 output and all other custom kernels are `0.000e+00` bit-exact (`raw/p1_kernel_parity_cand.json`).
4. **`custom_mm.h` promotion:** On `v0.86.0+`, `nemochonk_experts_kernel.cpp` uses the public `tt-metal` header `api/compute/experimental/custom_mm.h` (`CustomMmDestLayout::DefaultSplitAcc`), falling back to our vendored `vendor/llk_helpers/custom_mm.h` only on `pinned` (`8c48a109`). Bit-exact (`0.000e+00`) across both pins.
4. **Data-format reconfiguration:** Because `v0.86.0` `copy_init` intentionally does NOT reconfigure unpacker data types, `ttmx_copy_init_with_dt` and `ttmx_unary_reinit` explicitly call `reconfig_data_format_srca` and `pack_reconfig_data_format` before `copy_init`.
5. **Hardware NOC/VC state:** All DM-RISC kernels use plain `noc_async_read/write` + barriers or `set_state<false>` (dynamic VC) with `noc_async_read_set_trid(0)` at exit; zero static-VC state is latched on either pin.
