# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""How NemoChonk's prompts are cut (see `core/chunk_plan.py`), and how fast they are prefilled."""
from ttmx.core.chunk_plan import ChunkPlan

CHUNKS = ChunkPlan(sizes=(4096, 2048, 1024, 512, 256, 128, 64), one_row_limit=17)
PREFILL_TOKENS_PER_S = 4096.0  # about
