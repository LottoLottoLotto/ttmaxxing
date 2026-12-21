# SPDX-FileCopyrightText: © 2026 Lottolabs
# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU fake backend for cardless CI and emx contract tests."""

from .adapter import FakeModelAdapter, FakeTokenizer

__all__ = ["FakeModelAdapter", "FakeTokenizer"]
