# -*- coding: utf-8 -*-
"""Special burst configuration loading helpers."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence

from .logging_utils import log
from .session import session

SPECIAL_BURST_YAML_DEFAULT = "special_bursts.yaml"
BTI_REGISTRY_YAML_DEFAULT = "bti_registry.yaml"


def _normalize_time_segments(raw_segments: Any) -> List[Dict[str, Any]]:
    if not isinstance(raw_segments, list):
        return []

    normalized: List[Dict[str, Any]] = []
    for idx, seg in enumerate(raw_segments):
        if not isinstance(seg, dict):
            continue
        if "start" not in seg or "stop" not in seg:
            continue
        try:
            start = float(seg["start"])
            stop = float(seg["stop"])
        except Exception:
            continue
        normalized.append(
            {
                "name": str(seg.get("name", f"seg{idx + 1}")),
                "start": start,
                "stop": stop,
            }
        )
    return normalized


def _normalize_time_slices(raw_slices: Any) -> List[Dict[str, Any]]:
    if not isinstance(raw_slices, list) or len(raw_slices) % 2 != 0:
        return []

    normalized: List[Dict[str, Any]] = []
    for idx in range(0, len(raw_slices), 2):
        try:
            start = float(raw_slices[idx])
            stop = float(raw_slices[idx + 1])
        except Exception:
            return []
        normalized.append({"name": f"seg{idx // 2 + 1}", "start": start, "stop": stop})
    return normalized


def _normalize_special_burst_config(raw: Dict[str, Any]) -> Dict[str, Any]:
    burst = dict(raw)

    active_interval = burst.get("active_interval")
    if active_interval is not None:
        burst["active_interval"] = str(active_interval).strip()

    background_interval = burst.get("background_interval")
    if background_interval is not None:
        burst["background_interval"] = str(background_interval).strip()

    segments = _normalize_time_segments(burst.get("time_segments"))
    if not segments:
        segments = _normalize_time_slices(burst.get("time_slices"))
    burst["time_segments"] = segments

    exclude_raw = burst.get("exclude_intervals")
    if exclude_raw is not None:
        parsed_excl = parse_bti_intervals(exclude_raw)
        burst["exclude_intervals"] = [f"{a:g}-{b:g}" for a, b in parsed_excl]
    return burst


def parse_time_segments_text(text: str) -> List[Dict[str, Any]]:
    """Parse Streamlit text-area rows into special-burst time segments.

    Accepted row formats are ``name start stop`` and ``start stop``. Commas may
    be used instead of whitespace. Empty rows and ``#`` comments are ignored.
    """

    segments: List[Dict[str, Any]] = []
    for line_no, raw_line in enumerate(str(text).splitlines(), start=1):
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = [part for part in re.split(r"[\s,]+", line) if part]
        if len(parts) == 2:
            name = f"seg{len(segments) + 1}"
            start_text, stop_text = parts
        elif len(parts) == 3:
            name, start_text, stop_text = parts
        else:
            raise ValueError(f"第 {line_no} 行格式无效，请使用 'name start stop' 或 'start stop'")
        try:
            start = float(start_text)
            stop = float(stop_text)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"第 {line_no} 行 start/stop 必须是数字") from exc
        if stop <= start:
            raise ValueError(f"第 {line_no} 行 stop 必须大于 start")
        segments.append({"name": str(name), "start": start, "stop": stop})
    if not segments:
        raise ValueError("至少需要填写一个时间分 bin")
    return segments


def format_time_segments_text(segments: Sequence[dict]) -> str:
    """Format normalized time segments for the Streamlit editor."""

    rows: List[str] = []
    for idx, segment in enumerate(_normalize_time_segments(list(segments)), start=1):
        rows.append(
            f"{segment.get('name') or f'seg{idx}'} {float(segment['start']):g} {float(segment['stop']):g}"
        )
    return "\n".join(rows)


def upsert_special_burst_config(
    yaml_path: str | Path,
    *,
    name: str,
    bnname: str,
    active_interval: str = "",
    background_interval: str = "",
    time_segments: Sequence[dict],
    description: str = "特殊时间分段与背景窗",
) -> Dict[str, Any]:
    """Insert or replace one burst in ``special_bursts.yaml``.

    Existing rows are matched by ``bnname`` first and ``name`` second. Other
    bursts keep their order and content.
    """

    import yaml

    clean_name = str(name).strip()
    clean_bnname = str(bnname).strip()
    if not clean_name:
        raise ValueError("name 不能为空")
    if not clean_bnname:
        raise ValueError("bnname 不能为空")

    normalized_segments = _normalize_time_segments(list(time_segments))
    if not normalized_segments:
        raise ValueError("至少需要一个有效的 time_segments")

    burst: Dict[str, Any] = {
        "name": clean_name,
        "bnname": clean_bnname,
    }
    clean_description = str(description).strip()
    if clean_description:
        burst["description"] = clean_description
    clean_active = str(active_interval).strip()
    if clean_active:
        burst["active_interval"] = clean_active
    clean_background = str(background_interval).strip()
    if clean_background:
        burst["background_interval"] = clean_background
    burst["time_segments"] = normalized_segments

    path = Path(yaml_path).expanduser()
    if path.exists():
        loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    else:
        loaded = {}
    data: Dict[str, Any] = loaded if isinstance(loaded, dict) else {}
    bursts = data.get("special_bursts", [])
    if not isinstance(bursts, list):
        bursts = []

    replace_idx: Optional[int] = None
    for idx, item in enumerate(bursts):
        if isinstance(item, dict) and item.get("bnname") == clean_bnname:
            replace_idx = idx
            break
    if replace_idx is None:
        for idx, item in enumerate(bursts):
            if isinstance(item, dict) and item.get("name") == clean_name:
                replace_idx = idx
                break
    if replace_idx is None:
        bursts.append(burst)
    else:
        bursts[replace_idx] = burst

    data["special_bursts"] = bursts
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return burst


def _load_special_burst_config(yaml_path: Optional[str], bnname: str, grb_name: Optional[str] = None) -> Dict[str, Any]:
    path = Path(yaml_path or SPECIAL_BURST_YAML_DEFAULT)
    if not path.is_absolute():
        path = Path(session.result_root) / path
    if not path.exists():
        path = Path(__file__).parent / SPECIAL_BURST_YAML_DEFAULT
    if not path.exists():
        log(f"{bnname}: 未找到 special_bursts.yaml，尝试路径: {path}")
        return {}
    try:
        import yaml

        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        bursts = data.get("special_bursts", []) if isinstance(data, dict) else []
        for item in bursts:
            if not isinstance(item, dict):
                continue
            if item.get("bnname") == bnname:
                log(f"{bnname}: 命中特殊暴配置（按 bnname），name={item.get('name')}, grb_name={grb_name}")
                return item
        if grb_name:
            for item in bursts:
                if not isinstance(item, dict):
                    continue
                if item.get("name") == grb_name:
                    log(f"{bnname}: 命中特殊暴配置（按 name 回退），name={item.get('name')}, bnname={item.get('bnname')}")
                    return item
        log(f"{bnname}: special_bursts.yaml 中未命中特例，已回退目录表/默认分段")
    except Exception as exc:  # noqa: BLE001
        log(f"{bnname}: 读取特殊暴 YAML 失败: {exc}")
    return {}


def load_special_burst_config(yaml_path: Optional[str], bnname: str, grb_name: Optional[str] = None) -> Dict[str, Any]:
    """Load and normalize a special burst configuration from YAML."""

    return _normalize_special_burst_config(_load_special_burst_config(yaml_path, bnname, grb_name))


def _merge_interval_pairs(intervals: Sequence[tuple[float, float]]) -> List[tuple[float, float]]:
    cleaned = sorted((float(a), float(b)) for a, b in intervals if float(b) > float(a))
    if not cleaned:
        return []
    merged: List[tuple[float, float]] = [cleaned[0]]
    for a, b in cleaned[1:]:
        pa, pb = merged[-1]
        if a <= pb + 1e-9:
            merged[-1] = (pa, max(pb, b))
        else:
            merged.append((a, b))
    return merged


def parse_bti_intervals(raw: Any) -> List[tuple[float, float]]:
    """Parse BTI/exclude intervals from string, list of 'a-b', [a, b], or {start, stop}."""

    if raw is None:
        return []
    items = [raw] if isinstance(raw, (str, dict)) else list(raw)
    parsed: List[tuple[float, float]] = []
    for item in items:
        if isinstance(item, dict):
            try:
                t0 = float(item.get("start", item.get("tstart")))
                t1 = float(item.get("stop", item.get("tstop")))
                if t1 > t0:
                    parsed.append((t0, t1))
            except Exception:
                continue
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            try:
                t0, t1 = float(item[0]), float(item[1])
                if t1 > t0:
                    parsed.append((t0, t1))
            except Exception:
                continue
        elif isinstance(item, str):
            for part in item.split(","):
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
                    parsed.append((t0, t1))
    return _merge_interval_pairs(parsed)


def load_bti_intervals_from_registry(
    bnname: str,
    *,
    mode: str = "gbm+lat",
    registry_path: Optional[str | Path] = None,
) -> tuple[List[tuple[float, float]], str]:
    """Load official GBM/LAT BTI windows from bti_registry.yaml."""

    path = Path(registry_path) if registry_path else (Path(__file__).parent / BTI_REGISTRY_YAML_DEFAULT)
    if not path.exists():
        return [], ""
    try:
        import yaml

        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        entries = data.get("bti_bursts", []) if isinstance(data, dict) else []
        mode_norm = str(mode or "gbm+lat").strip().lower()
        use_gbm = "gbm" in mode_norm
        use_lat = "lat" in mode_norm
        for item in entries:
            if not isinstance(item, dict):
                continue
            if item.get("bnname") == bnname or item.get("name") == bnname:
                raw_pairs: List[Any] = []
                if use_gbm and item.get("gbm_bti"):
                    raw_pairs.extend(item.get("gbm_bti") or [])
                if use_lat and item.get("lat_bti"):
                    raw_pairs.extend(item.get("lat_bti") or [])
                return parse_bti_intervals(raw_pairs), str(item.get("source") or "bti_registry.yaml")
    except Exception as exc:  # noqa: BLE001
        log(f"{bnname}: 读取 BTI 注册表失败: {exc}")
    return [], ""


def resolve_bti_exclusions_for_burst(
    bnname: str,
    *,
    mode: str = "gbm+lat",
    special_cfg: Optional[Dict[str, Any]] = None,
    registry_path: Optional[str | Path] = None,
) -> tuple[List[tuple[float, float]], str]:
    """Combine official registry BTIs and special_cfg['exclude_intervals']."""

    reg_bti, reg_src = load_bti_intervals_from_registry(bnname, mode=mode, registry_path=registry_path)
    cfg_bti = parse_bti_intervals((special_cfg or {}).get("exclude_intervals"))
    merged = _merge_interval_pairs([*reg_bti, *cfg_bti])
    sources: List[str] = []
    if reg_bti and reg_src:
        sources.append(reg_src)
    if cfg_bti:
        sources.append("special_cfg.exclude_intervals")
    return merged, "; ".join(sources)


def apply_bti_exclusions_to_segments(
    segments: Sequence[dict],
    exclude_intervals: Sequence[tuple[float, float]],
    min_seg_dt: float = 0.05,
) -> tuple[List[Dict[str, Any]], List[str]]:
    """Clip or split time_segments around official BTI intervals."""

    merged_bti = _merge_interval_pairs(exclude_intervals)
    if not merged_bti:
        return [dict(s) for s in segments], []

    clean_segments: List[Dict[str, Any]] = []
    notes: List[str] = []
    for seg in segments:
        t0 = float(seg["tstart"])
        t1 = float(seg["tstop"])
        tag = str(seg.get("tag") or "seg")
        overlapping = [(max(t0, b0), min(t1, b1)) for b0, b1 in merged_bti if min(t1, b1) > max(t0, b0)]
        if not overlapping:
            clean_segments.append({"tstart": t0, "tstop": t1, "tag": tag})
            continue

        pieces: List[tuple[float, float]] = []
        cur = t0
        for b0, b1 in overlapping:
            if b0 - cur >= min_seg_dt:
                pieces.append((round(cur, 4), round(b0, 4)))
            cur = max(cur, b1)
        if t1 - cur >= min_seg_dt:
            pieces.append((round(cur, 4), round(t1, 4)))

        if not pieces:
            notes.append(f"dropped {tag}[{t0:g}-{t1:g}] inside BTI {overlapping}")
        elif len(pieces) == 1:
            p0, p1 = pieces[0]
            clean_segments.append({"tstart": p0, "tstop": p1, "tag": tag})
            notes.append(f"clipped {tag}[{t0:g}-{t1:g}] -> [{p0:g}-{p1:g}] avoiding BTI")
        else:
            for idx, (p0, p1) in enumerate(pieces, start=1):
                clean_segments.append({"tstart": p0, "tstop": p1, "tag": f"{tag}_part{idx}"})
            notes.append(f"split {tag}[{t0:g}-{t1:g}] around BTI -> {pieces}")

    return clean_segments, notes
