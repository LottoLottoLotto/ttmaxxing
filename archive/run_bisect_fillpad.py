#!/usr/bin/env python3
"""10-second proof: test fill_implicit_tile_padding directly and print exact mutated (h, p, c) ranges."""
import sys, torch, ttnn
sys.path.insert(0, "/home/ttuser/work/nemochonk")
from nemochonk_tt.lifecycle import DeviceSession
from nemochonk_tt.ops import rep_mapper

def dump_t(t):
    return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()

def test_op(md, shape, name, use_fillpad_only=False, clear_cache=False):
    rep = rep_mapper(md)
    x_h = torch.arange(1, int(torch.tensor(shape).prod().item()) + 1, dtype=torch.float32).reshape(shape) * 1e-4
    x = ttnn.from_torch(x_h, device=md, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mesh_mapper=rep)
    if clear_cache:
        md.clear_program_cache()
    if use_fillpad_only:
        y = ttnn.fill_implicit_tile_padding(x, 0.0)
    else:
        y = ttnn.sum(x, dim=-1, keepdim=True)
    x_after = dump_t(x)
    # trim to logical shape
    sl = tuple(slice(0, s) for s in shape)
    diff = (x_after[sl] - x_h).abs()
    if diff.max().item() > 0:
        nz = (diff > 0).nonzero()
        print(f"  [MUTATED {name} shape={shape} clear={clear_cache}] count={len(nz)} max_diff={diff.max():.4e}", flush=True)
        # group by (h, p)
        if len(shape) == 4:
            pairs = sorted(set((int(r[1]), int(r[2])) for r in nz))
            cols = sorted(set(int(r[3]) for r in nz))
            print(f"    (h, p) count={len(pairs)} first 12={pairs[:12]} | cols range=[{min(cols)}..{max(cols)}] n_cols={len(cols)}", flush=True)
    else:
        print(f"  [CLEAN   {name} shape={shape} clear={clear_cache}]", flush=True)
    if y is not x:
        y.deallocate(True)
    x.deallocate(True)

with DeviceSession(trace_region_size=16 * 1024 * 1024, deadline_s=90.0) as sess:
    md = sess.mesh_device
    print("=== Test A: fill_implicit_tile_padding on [1,6,11,128] -> [1,6,12,128] ===", flush=True)
    test_op(md, (1, 6, 11, 128), "fp_11", use_fillpad_only=True)
    test_op(md, (1, 6, 12, 128), "fp_12", use_fillpad_only=True)
    print("=== Test B: fill_implicit_tile_padding on [1,6,43,128] -> [1,6,44,128] ===", flush=True)
    test_op(md, (1, 6, 43, 128), "fp_43", use_fillpad_only=True)
    test_op(md, (1, 6, 44, 128), "fp_44", use_fillpad_only=True)
    print("=== Test C: fill_implicit_tile_padding with [1,6,11,64] in between ===", flush=True)
    md.clear_program_cache()
    test_op(md, (1, 6, 11, 128), "sum_11_128", use_fillpad_only=False)
    test_op(md, (1, 6, 33, 128), "sum_33_128", use_fillpad_only=False)
    test_op(md, (1, 6, 11, 64),  "sum_11_64",  use_fillpad_only=False)
    test_op(md, (1, 6, 12, 128), "sum_12_128", use_fillpad_only=False)
    print("=== Test D: same as C but clear_program_cache before [1,6,12,128] ===", flush=True)
    md.clear_program_cache()
    test_op(md, (1, 6, 11, 128), "sum_11_128", use_fillpad_only=False)
    test_op(md, (1, 6, 33, 128), "sum_33_128", use_fillpad_only=False)
    test_op(md, (1, 6, 11, 64),  "sum_11_64",  use_fillpad_only=False)
    test_op(md, (1, 6, 12, 128), "sum_12_128", use_fillpad_only=False, clear_cache=True)
