"""Minimal HTTP JSON client with a hard deadline and a size cap.

urllib's timeout only bounds each socket read, so a server that drips one byte
at a time can hold a call open indefinitely. This reads in chunks and enforces a
deadline for the whole exchange, plus a cap on how much it will accept.
"""

from __future__ import annotations

import json
import time
import urllib.request
from typing import Any, Optional


def request_json(url: str, *, headers: Optional[dict] = None, body: Any = None, timeout: float = 10.0, max_bytes: int = 1_000_000) -> Any:
    deadline = time.monotonic() + timeout
    data = None if body is None else json.dumps(body).encode("utf-8")
    all_headers = {"User-Agent": "model-picker", **({"Content-Type": "application/json"} if data else {}), **(headers or {})}
    req = urllib.request.Request(url, data=data, headers=all_headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        chunks, size = [], 0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"no complete response within {timeout:g}s")
            # read1 returns as soon as any bytes arrive, so the deadline is checked between drips
            sock = getattr(getattr(resp, "fp", None), "raw", None)
            sock = getattr(sock, "_sock", None)
            if sock is not None:
                sock.settimeout(max(0.05, remaining))
            chunk = resp.read1(65536)
            if not chunk:
                break
            size += len(chunk)
            if size > max_bytes:
                raise ValueError(f"response larger than {max_bytes} bytes")
            chunks.append(chunk)
    return json.loads(b"".join(chunks).decode("utf-8"))
