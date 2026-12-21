# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""TTMaxxing API layer (depends ONLY on ttmx.core and stdlib)."""

from .protocol import run_protocol_loop
from .server import EngineClient, InProcessEngine, TTMXHTTPServer, serve_in_process, serve_subprocess

__all__ = ["run_protocol_loop", "EngineClient", "InProcessEngine", "TTMXHTTPServer", "serve_in_process", "serve_subprocess"]
