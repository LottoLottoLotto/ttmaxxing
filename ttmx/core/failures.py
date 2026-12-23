# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""What a failed step must give back before the next one runs."""
from __future__ import annotations

import traceback
from typing import List, Optional


def free_frames(exc: Optional[BaseException]) -> None:
    """Clear the local variables of all frames that `exc`, and the errors behind it, have left.

    An exception keeps them until its last reader is done with it, and with them every device tensor they hold. After an
    out-of-memory error the next request would find that memory still taken. The traceback can still be printed.
    """
    todo: List[Optional[BaseException]] = [exc]
    seen = set()
    while todo:
        e = todo.pop()
        if e is None or id(e) in seen:
            continue
        seen.add(id(e))
        traceback.clear_frames(e.__traceback__)
        todo += [e.__cause__, e.__context__]
