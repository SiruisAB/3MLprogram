"""Shared parser and merger for pulse and bad-time intervals (seconds)."""
from __future__ import annotations

from typing import List, Sequence, Tuple


def parse_intervals(spec: str) -> List[Tuple[float, float]]:
    out: List[Tuple[float, float]] = []
    for part in str(spec or "").split(","):
        part = part.strip()
        if not part:
            continue
        if "--" in part:
            a, b = part.split("--", 1)
            t0, t1 = float(a), -float(b)
        else:
            idx = part.find("-", 1)
            if idx <= 0:
                continue
            t0, t1 = float(part[:idx]), float(part[idx + 1 :])
        if t1 > t0:
            out.append((t0, t1))
    return out


def merge_intervals(intervals: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    cleaned = sorted((float(a), float(b)) for a, b in intervals if float(b) > float(a))
    if not cleaned:
        return []
    merged: List[Tuple[float, float]] = [cleaned[0]]
    for a, b in cleaned[1:]:
        pa, pb = merged[-1]
        if a <= pb + 1e-9:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return merged
