# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Moves saved prefixes (`core/prefix_store.py`) between the cards and host memory, byte for byte.

KV rows are the same on all chips. For a save, each chip copies a quarter of the blocks to a buffer that the host reads
from the four chips at once; a restore sends all of them to every chip. The recurrent state differs from chip to chip
and is read from the buffers into which the solo runner sets it aside.

Every buffer is allocated here, before any trace is captured, and `warm_up` compiles every program. So nothing here
allocates device memory or compiles while traces are live.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import ttnn

from ttmx.core.prefix_store import Part
from ttmx.kernels.kv_block_copy import PerChip, copy_blocks, raw_tiles

CHIPS = 4
WIDTH = 640  # columns of a block in the buffers: K 256, V 256, indexer keys 128
SLOTS = 128  # blocks per part: 10.5 MB, about 6 ms from the cards
LAYERS_PER_PART = 4  # of the recurrent state
Copy = Tuple[Any, int, List[Tuple[int, int]]]  # (cache, column in the buffer, [(block of the cache, slot)])


class PrefixIO:
    def __init__(self, runner, draft_pool: Optional[Tuple[Any, Any]] = None) -> None:
        """`draft_pool`: keys and values of the draft head for batches, if these draft."""
        self.pool = draft_pool
        self.runner, self.md = runner, runner.md
        self._out = raw_tiles(self.md, SLOTS // CHIPS, WIDTH)
        self._in = raw_tiles(self.md, SLOTS, WIDTH)
        self._pooled = runner._external_dsa_states is not None

    def deallocate(self) -> None:
        self._out.deallocate(True)
        self._in.deallocate(True)

    # --- blocks ---

    def _kv_copies(self, first: int, blocks: Sequence[int], part: int) -> List[Copy]:
        """A part is `SLOTS` blocks, counted over the blocks of the first layer, then those of the second, and so on."""
        if not self._pooled:  # without a shared pool, the rows of a token are at its position
            blocks = range(first, first + len(blocks))
        n, copies = len(blocks), []
        for i, layer in enumerate(self.runner.dsa_ids):
            state = self.runner.states[layer]
            slots = range(max(0, i * n - part * SLOTS), min(SLOTS, (i + 1) * n - part * SLOTS))
            pairs = [(int(blocks[slot + part * SLOTS - i * n]), slot) for slot in slots]
            if pairs:
                copies += [(state.k_cache_paged, 0, pairs), (state.v_cache_paged, 256, pairs), (state.idx_k_cache_paged, 512, pairs)]
        return copies

    def _mtp_copies(self, cut: int, part: int, blocks: Optional[Sequence[int]] = None) -> List[Copy]:
        """The draft head's rows, of its single user, or of the user of a batch whose `blocks` are given."""
        rows = range(part * SLOTS, min(cut // 64, (part + 1) * SLOTS))
        pairs = [(row if blocks is None else int(blocks[row]), row - rows.start) for row in rows]
        k, v = (self.runner.mtp.k_cache_paged, self.runner.mtp.v_cache_paged) if blocks is None else self.pool
        return [(k, 0, pairs), (v, 256, pairs)]

    def _read(self, copies: List[Copy]) -> Part:
        for cache, col, pairs in copies:
            mine = PerChip([(block, slot // CHIPS) for block, slot in pairs if slot % CHIPS == chip] for chip in range(CHIPS))
            copy_blocks(cache, self._out, mine, dst_col=col, dst_width=WIDTH)
        data = ttnn.to_torch(self._out, mesh_composer=ttnn.ConcatMeshToTensor(self.md, dim=2))
        return Part(data, data.nbytes)

    def _write(self, copies: List[Copy], part: Part) -> None:
        host = ttnn.from_torch(part.data, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.runner.rep)
        ttnn.copy_host_to_device_tensor(host, self._in)
        for cache, col, pairs in copies:
            # the host holds the slots of chip 0, then those of chip 1, and so on
            back = [(slot % CHIPS * (SLOTS // CHIPS) + slot // CHIPS, block) for block, slot in pairs]
            copy_blocks(self._in, cache, back, src_col=col, src_width=WIDTH)

    def kv_parts(self, n_blocks: int) -> int:
        return -(-n_blocks * len(self.runner.dsa_ids) // SLOTS)

    def read_kv(self, first: int, blocks: Sequence[int], part: int) -> Part:
        return self._read(self._kv_copies(first, blocks, part))

    def write_kv(self, first: int, blocks: Sequence[int], part: int, data: Part) -> None:
        self._write(self._kv_copies(first, blocks, part), data)

    # --- the state after a cut ---

    def state_reads(
        self, cut: int, last_h: Optional[torch.Tensor], blocks: Optional[Sequence[int]] = None
    ) -> List[Callable[[], Part]]:
        """The reads that bring the state to the host which `snapshot_gdp_on_device` has set aside.

        `last_h` is the hidden state of the last token if the draft head has followed the prompt, else None. `blocks` are
        the user's if it was the head for batches.
        """
        layers = self.runner.gdp_ids
        reads: List[Callable[[], Part]] = [lambda: Part(last_h, 0 if last_h is None else last_h.nbytes)]
        for at in range(0, len(layers), LAYERS_PER_PART):
            reads.append(lambda ids=layers[at : at + LAYERS_PER_PART]: self._read_layers(ids))
        if last_h is not None:
            for part in range(-(-cut // (64 * SLOTS))):
                reads.append(lambda part=part: self._read(self._mtp_copies(cut, part, blocks)))
        return reads

    def _read_layers(self, layers: Sequence[int]) -> Part:
        out, r = [], self.runner
        for mi in layers:
            tail = ttnn.to_torch(r._snap_tail3[mi], mesh_composer=ttnn.ConcatMeshToTensor(self.md, dim=0))
            # of the tail's 32 rows only the last three are history
            out.append((ttnn.from_device(r._snap_S[mi]), ttnn.from_device(r._snap_cp[mi]), tail[:, :, -3:].clone()))
        shape = r._snap_S[layers[0]].shape, r._snap_cp[layers[0]].shape
        per_layer = sum(4 * CHIPS * int(torch.Size(tuple(s)).numel()) for s in shape) + out[0][2].nbytes
        return Part(out, per_layer * len(layers))

    def resume(self, states: Dict[int, Any], cut: int, parts: Sequence[Part]) -> None:
        """Put the state of the first `cut` tokens into `states`, as if these had just been prefilled."""
        r = self.runner
        n_layers = -(-len(r.gdp_ids) // LAYERS_PER_PART)
        saved = [tensors for part in parts[1 : 1 + n_layers] for tensors in part.data]
        for mi, (S, conv, tail) in zip(r.gdp_ids, saved, strict=True):
            st = states[mi]
            ttnn.copy_host_to_device_tensor(S, st.S)
            ttnn.copy_host_to_device_tensor(conv, st.conv_packed)
            rows = torch.zeros((CHIPS, 1, 32, tail.shape[-1]), dtype=tail.dtype)
            rows[:, :, -3:] = tail
            host = ttnn.from_torch(rows, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=ttnn.ShardTensorToMesh(self.md, dim=0))
            ttnn.copy_host_to_device_tensor(host, r._snap_tail3[mi])
            r.borrow_tail(st, mi)
            st.pos = cut
        for mi in r.dsa_ids:
            states[mi].cur_len = cut
            states[mi]._host_synced_len = 0

    @staticmethod
    def has_draft_rows(parts: Sequence[Part]) -> bool:
        return parts[0].data is not None

    def resume_drafts(self, cut: int, parts: Sequence[Part], next_token: int) -> None:
        """Bring the single-user draft head to the same point. Needs `has_draft_rows`."""
        r = self.runner
        self.resume_draft_rows(cut, parts)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(parts[0].data, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mesh_mapper=r.rep), r.mtp_h_in)
        ttnn.synchronize_device(self.md)
        r.step_mtp_kv_only(next_token, cut - 1)  # the row of the last saved token also depends on the token after it

    def resume_draft_rows(self, cut: int, parts: Sequence[Part], blocks: Optional[Sequence[int]] = None) -> None:
        """Bring back the draft head's rows, for a batch to the user's `blocks`. The last one is wrong: it depends on the
        token after the cut."""
        n_layers = -(-len(self.runner.gdp_ids) // LAYERS_PER_PART)
        for part, data in enumerate(parts[1 + n_layers :]):
            self._write(self._mtp_copies(cut, part, blocks), data)

    def warm_up(self) -> None:
        """Compile every program. Reads and writes back what the caches hold."""
        blocks = list(range(1, 65)) if self._pooled else list(range(64))
        self.write_kv(0, blocks, 0, self.read_kv(0, blocks, 0))
        r = self.runner
        tail = r._snap_tail3[r.gdp_ids[0]]
        ttnn.copy(tail, tail)
        for cut in (64, min(64 * SLOTS, r.mtp._kv_cap)):  # the copy has one program for short lists and one for long ones
            self._write(self._mtp_copies(cut, 0), self._read(self._mtp_copies(cut, 0)))
