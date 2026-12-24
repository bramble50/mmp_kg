# -*- coding: utf-8 -*-
"""Small process helpers."""

from __future__ import annotations

import logging
import subprocess
from collections.abc import Sequence

_logger = logging.getLogger(__name__)


def run_and_log_process(cmd: Sequence[str]) -> int:
    """Run ``cmd``, streaming its combined output to the log, and return its exit code."""
    _logger.info("Running: %s", " ".join(str(c) for c in cmd))
    process = subprocess.Popen(
        [str(c) for c in cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert process.stdout is not None
    with process.stdout:
        for line in process.stdout:
            line = line.rstrip()
            if line:
                _logger.info("  %s", line)
    return process.wait()
