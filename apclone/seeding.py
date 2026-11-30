"""Stable seed derivation.

Every random stream in the pipeline is derived from a tuple of labels, so a
branch can be re-run bit-for-bit and two branches that should share
randomness (common random numbers) get exactly the same stream.
"""

from __future__ import annotations

import hashlib


def derive_seed(*parts: object) -> int:
    """Map an arbitrary tuple of labels to a 31-bit seed, stable across runs."""
    digest = hashlib.sha256(repr(parts).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF
