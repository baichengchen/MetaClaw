"""Bounded binary framing for MetaClaw-owned child process messages."""
from __future__ import annotations

import re
from typing import BinaryIO, Iterator, Any

from metaclaw_core import yaml_io

MAX_BYTES = 1_048_576
MAX_HEADER_BYTES = 64


def encode_frame(value: Any) -> bytes:
    body = yaml_io.dumps(value, max_bytes=MAX_BYTES, max_depth=24).encode('utf-8')
    return f'METACLAW-YAML/1 {len(body)}\n'.encode('ascii') + body


def read_frames(stream: BinaryIO) -> Iterator[Any]:
    """Consume complete frames; malformed input ends the stream without repair."""
    while True:
        header = stream.readline(MAX_HEADER_BYTES + 1)
        if not header:
            return
        match = re.fullmatch(rb'METACLAW-YAML/1 ([1-9][0-9]{0,6})\n', header)
        if not match or int(match[1]) > MAX_BYTES:
            raise ValueError('Invalid or oversized YAML frame header')
        remaining = int(match[1])
        chunks = []
        while remaining:
            chunk = stream.read(remaining)
            if not chunk:
                raise ValueError('Truncated YAML frame')
            chunks.append(chunk)
            remaining -= len(chunk)
        yield yaml_io.loads(b''.join(chunks), max_bytes=MAX_BYTES, max_depth=24)


def read_frame(stream: BinaryIO) -> tuple[bool, Any]:
    """Compatibility API: clean EOF is distinct from a valid null document."""
    try:
        return True, next(read_frames(stream))
    except StopIteration:
        return False, None
