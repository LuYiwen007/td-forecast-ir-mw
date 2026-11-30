"""Read-only indexing of the supplied satellite data and JMA best tracks.

No image or cloud placeholder is opened while preparing manifests. Coordinates
are normalized relative to the fixed geographic map, not a moving storm crop.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
from typing import Any

MW_PRODUCTS = (2, 3, 4, 5, 6, 7, 16, 18)
GRADE_NAMES = ("TD", "TS", "STS", "TY", "ET")
GRADE_CODES = (2, 3, 4, 5, 6)
DEFAULT_GEO = {"lon_min": 109.0, "lon_max": 179.0,
               "lat_min": -15.0, "lat_max": 55.0}
_SYSTEM = re.compile(
    r"NWP(?P<id>\d{4})_(?P<name>[^_]+)_(?P<stage>\d+)_"
    r"(?P<time>\d{10})_(?:13_)?(?P<lat>-?\d+(?:\.\d+)?)_"
    r"(?P<lon>-?\d+(?:\.\d+)?)")
_TIME = re.compile(r"(?<!\d)(20\d{8})(?!\d)")


def is_cloud_placeholder(path: str | Path) -> bool:
    """macOS SF_DATALESS; do not trigger an unbounded iCloud download."""
    return bool(getattr(Path(path).stat(), "st_flags", 0) & 0x40000000)


def lonlat_to_xy(lon: float, lat: float, geo: dict | None = None) -> list[float]:
    g = geo or DEFAULT_GEO
    return [(lon - g["lon_min"]) / (g["lon_max"] - g["lon_min"]),
            (g["lat_max"] - lat) / (g["lat_max"] - g["lat_min"])]


def xy_to_lonlat(x: float, y: float, geo: dict | None = None) -> list[float]:
    g = geo or DEFAULT_GEO
    return [g["lon_min"] + x * (g["lon_max"] - g["lon_min"]),
            g["lat_max"] - y * (g["lat_max"] - g["lat_min"])]


def parse_filename(stem: str) -> list[dict[str, Any]]:
    """The filename's stage number is NOT a JMA intensity label."""
    return [{"track_id": m["id"], "name": m["name"],
             "timestamp": m["time"], "latitude": float(m["lat"]),
             "longitude": float(m["lon"]), "filename_stage": int(m["stage"])}
            for m in _SYSTEM.finditer(stem)]


def _utc_short(value: str) -> datetime:
    yy = int(value[:2])
    # This best-track archive starts in 1951. Avoid strptime's 1969 cutoff.
    year = 1900 + yy if yy >= 50 else 2000 + yy
    return datetime(year, int(value[2:4]), int(value[4:6]),
                    int(value[6:8]), tzinfo=timezone.utc)


def read_best_tracks(path: str | Path) -> dict[str, dict]:
    path = Path(path)
    if is_cloud_placeholder(path):
        raise RuntimeError(f"Download the best-track file from iCloud first: {path}")
    tracks: dict[str, dict] = {}
    active = None
    for line in path.read_text(encoding="ascii").splitlines():
        if line.startswith("66666"):
            track_id = line[6:10].strip()
            active = {"track_id": track_id, "end_flag": line[26:27].strip(),
                      "name": line[30:50].strip(),
                      "records": {}}
            tracks[track_id] = active
        elif active is not None and len(line) >= 28 and line[:8].isdigit():
            dt = _utc_short(line[:8])
            wind_text = line[33:36].strip()
            wind = int(wind_text) if wind_text.isdigit() and int(wind_text) > 0 else None
            active["records"][dt.strftime("%Y%m%d%H")] = {
                "timestamp": dt.strftime("%Y%m%d%H"), "grade": int(line[13]),
                "latitude": int(line[15:18]) / 10.0,
                "longitude": int(line[19:23]) / 10.0,
                "wind_kt": wind,
            }
    for track in tracks.values():
        track["last_timestamp"] = max(track["records"], default=None)
    return tracks


def _future_status(track: dict, future_time: str) -> str:
    if track["last_timestamp"] and track["last_timestamp"] < future_time:
        return {"0": "track_ended_dissipation", "1": "track_left_area"}.get(
            track["end_flag"], "track_ended_unknown")
    return "missing_analysis"


def _target(system: dict, track: dict, current: dict, future_time: str,
            geo: dict) -> dict:
    xy = lonlat_to_xy(current["longitude"], current["latitude"], geo)
    future = track["records"].get(future_time)
    future_xy = (lonlat_to_xy(future["longitude"], future["latitude"], geo)
                 if future else None)
    grade_valid = future is not None and future["grade"] in GRADE_CODES
    # Future displacement is supervised at the CURRENT center, so it can validly
    # point outside the current map. Keep visibility separate from label validity.
    position_valid = future_xy is not None
    future_in_view = future_xy is not None and all(0 <= c < 1 for c in future_xy)
    return {
        "track_id": system["track_id"], "name": system["name"],
        "current_xy_norm": xy, "current_latitude": current["latitude"],
        "current_longitude": current["longitude"], "current_grade": current["grade"],
        "future_xy_norm": future_xy,
        "future_latitude": future["latitude"] if future else None,
        "future_longitude": future["longitude"] if future else None,
        "future_delta_norm": ([future_xy[0] - xy[0], future_xy[1] - xy[1]]
                              if future_xy is not None else None),
        "future_grade_index": GRADE_CODES.index(future["grade"]) if grade_valid else -1,
        "future_jma_grade": future["grade"] if future else None,
        "future_wind_kt": future["wind_kt"] if future else None,
        "future_position_valid": position_valid, "future_grade_valid": grade_valid,
        "future_in_view": future_in_view,
        "future_valid": position_valid and grade_valid,
        "future_status": ("observed" if future else _future_status(track, future_time)),
    }


def _time_index(directory: Path) -> dict[str, Path]:
    result = {}
    for p in sorted(directory.iterdir()):
        if not p.is_dir() or p.name.startswith("."):
            continue
        times = set(_TIME.findall(p.name))
        if len(times) != 1:
            raise ValueError(f"Expected one timestamp in MW folder name: {p.name}")
        ts = times.pop()
        if ts in result:
            raise ValueError(f"Ambiguous MW folders at {ts}: {result[ts]} and {p}")
        result[ts] = p
    return result


def audit_omitted_current_td(systems: list[dict], timestamp: str,
                             tracks: dict[str, dict], geo: dict,
                             td_at_time: dict[str, list] | None = None) -> list[dict]:
    """Audit grade-2 systems omitted by a scene filename, never add targets.

    The course scene filenames describe development-phase TD systems. A later
    weakening storm can again have JMA grade 2 without being listed by the course.
    """
    listed = {system["track_id"] for system in systems}
    if td_at_time is None:
        candidates = [(tid, track["records"][timestamp]) for tid, track in tracks.items()
                      if timestamp in track["records"] and track["records"][timestamp]["grade"] == 2]
    else:
        candidates = td_at_time.get(timestamp, [])
    omitted = []
    for track_id, record in candidates:
        if track_id in listed:
            continue
        xy = lonlat_to_xy(record["longitude"], record["latitude"], geo)
        if not all(0 <= coordinate < 1 for coordinate in xy):
            continue
        previous_grades = [r["grade"] for ts, r in tracks[track_id]["records"].items()
                           if ts < timestamp]
        omitted.append({"track_id": track_id, "name": tracks[track_id].get("name", ""),
                        "current_xy_norm": xy,
                        "longitude": record["longitude"], "latitude": record["latitude"],
                        "jma_grade": 2,
                        "previously_grade_3_to_5": any(grade in (3, 4, 5) for grade in previous_grades),
                        "previous_max_jma_grade": max(previous_grades, default=None)})
    return omitted


def prepare_manifests(data_root: str | Path, output_dir: str | Path,
                      history_hours: int = 12, paired_only: bool = True,
                      geo: dict | None = None) -> dict:
    """Preserve the supplied splits and pair observations by exact time.

    MW product acquisition times within a PNG are not provided by this export;
    matched folder time is retained and no sensor-time precision is invented.
    """
    root, out = Path(data_root).expanduser().resolve(), Path(output_dir).resolve()
    if history_hours not in (6, 12, 18):
        raise ValueError("history_hours must be one of 6, 12, 18")
    if out == root or root in out.parents:
        raise ValueError("Write manifests outside the original dataset directory")
    out.mkdir(parents=True, exist_ok=True)
    geo = dict(geo or DEFAULT_GEO)
    tracks = read_best_tracks(root / "RSMC_Best_Track_Data/bst_all.txt")
    td_at_time: dict[str, list] = defaultdict(list)
    for tid, track in tracks.items():
        for ts, record in track["records"].items():
            if record["grade"] == 2:
                td_at_time[ts].append((tid, record))
    summary = {"data_root": str(root), "history_hours": history_hours,
               "paired_only": paired_only, "geo": geo,
               "grade_names": list(GRADE_NAMES), "grade_codes": list(GRADE_CODES),
               "current_frame_index": 0, "mw_product_ids": list(MW_PRODUCTS),
               "mw_mask_semantics": "heuristic: RGB pure-white pixels are invalid",
               "splits": {}, "warnings": []}
    omitted_audit = {"semantics": "Read-only audit; omitted JMA grade-2 systems are NOT added to course targets",
                     "task_scope": "course-listed development-phase TD detection and forecasting",
                     "scenes": []}
    omission_totals = {"all_ir_scenes": Counter(), "paired_retained_scenes": Counter()}
    all_track_splits: dict[str, set] = defaultdict(set)
    for split in ("train", "val", "test"):
        mw_index = _time_index(root / "single_frame/mw" / split / "images")
        rows, grade_counts, current_ids = [], Counter(), set()
        counts = Counter()
        for ir in sorted((root / f"Multiple_frames_{history_hours}h" / split / "images").iterdir()):
            if ir.suffix != ".npy":
                continue
            counts["ir_total"] += 1
            systems = parse_filename(ir.stem)
            if not systems:
                raise ValueError(f"Could not parse any system from {ir.name}")
            times = {s["timestamp"] for s in systems}
            if len(times) != 1:
                raise ValueError(f"Mixed current times in filename {ir.name}")
            ts = times.pop()
            mw_dir = mw_index.get(ts)
            mw_paths = []
            if mw_dir:
                by_product = {int(p.stem.rsplit("_", 1)[1]): p for p in mw_dir.iterdir()
                              if p.suffix.lower() == ".png"}
                if all(product in by_product for product in MW_PRODUCTS):
                    mw_paths = [str(by_product[product]) for product in MW_PRODUCTS]
            omitted = audit_omitted_current_td(systems, ts, tracks, geo, td_at_time)
            if omitted:
                audit_row = {"sample_id": ir.stem, "split": split, "timestamp": ts,
                             "paired_available": bool(mw_paths), "omitted": omitted}
                omitted_audit["scenes"].append(audit_row)
                for scope in ("all_ir_scenes", "paired_retained_scenes"):
                    if scope == "paired_retained_scenes" and not mw_paths:
                        continue
                    omission_totals[scope]["scenes"] += 1
                    omission_totals[scope]["targets"] += len(omitted)
                    omission_totals[scope]["post_intensification_targets"] += sum(
                        item["previously_grade_3_to_5"] for item in omitted)
                    omission_totals[scope][f"{split}_scenes"] += 1
                    omission_totals[scope][f"{split}_targets"] += len(omitted)
            if not mw_paths and paired_only:
                counts["skipped_unpaired"] += 1
                continue
            future_ts = (datetime.strptime(ts, "%Y%m%d%H") + timedelta(hours=24)).strftime("%Y%m%d%H")
            targets, unmatched, non_td = [], [], []
            for system in systems:
                track = tracks.get(system["track_id"])
                current = track["records"].get(ts) if track else None
                if current is None:
                    unmatched.append(system["track_id"])
                    continue
                if current["grade"] != 2:
                    non_td.append({"track_id": system["track_id"], "grade": current["grade"]})
                    continue
                target = _target(system, track, current, future_ts, geo)
                targets.append(target)
                current_ids.add(system["track_id"])
                all_track_splits[system["track_id"]].add(split)
                if target["future_grade_valid"]:
                    grade_counts[GRADE_NAMES[target["future_grade_index"]]] += 1
            if unmatched:
                # Training such a row as a negative could silently teach a false absence.
                counts["skipped_unmatched_best_track"] += 1
                continue
            available = not any(is_cloud_placeholder(p) for p in [ir, *mw_paths])
            row = {"schema_version": 1, "sample_id": ir.stem, "split": split,
                   "timestamp": ts, "future_timestamp": future_ts,
                   "ir_path": str(ir), "mw_paths": mw_paths,
                   "mw_product_ids": list(MW_PRODUCTS) if mw_paths else [],
                   "history_hours": history_hours, "current_frame_index": 0,
                   "geo": geo, "original_image_size": [640, 640],
                   "mw_timestamp": ts if mw_paths else None,
                   "mw_time_offset_hours": 0 if mw_paths else None,
                   "mw_time_note": "folder timestamp; per-product acquisition times unavailable",
                   "locally_available": available, "targets": targets,
                   "non_td_systems": non_td}
            rows.append(row)
            counts["samples"] += 1
            counts["targets_current_td"] += len(targets)
            counts["future_position_valid"] += sum(t["future_position_valid"] for t in targets)
            counts["future_out_of_view"] += sum(
                t["future_position_valid"] and not t["future_in_view"] for t in targets)
            counts["future_grade_valid"] += sum(t["future_grade_valid"] for t in targets)
            counts["cloud_placeholder_samples"] += not available
        (out / f"{split}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
        summary["splits"][split] = {**counts, "future_grade_counts": dict(grade_counts),
                                    "unique_current_td_tracks": len(current_ids)}
    overlaps = {tid: sorted(splits) for tid, splits in all_track_splits.items() if len(splits) > 1}
    summary["current_td_track_ids_across_splits"] = overlaps
    summary["omitted_current_jma_td_counts"] = {
        scope: dict(counts) for scope, counts in omission_totals.items()}
    summary["task_scope"] = "course-listed development-phase TD detection and forecasting"
    omitted_audit["counts"] = summary["omitted_current_jma_td_counts"]
    (out / "omitted_current_jma_td_audit.json").write_text(
        json.dumps(omitted_audit, indent=2, ensure_ascii=False), encoding="utf-8")
    if overlaps:
        summary["warnings"].append("Some storm IDs occur across supplied splits; report this limitation and use an independent storm-disjoint split for generalization studies.")
    summary["warnings"].extend([
        "White-fill MW masks are a configurable heuristic, not official quality flags.",
        "Future grade labels come from JMA grade codes; missing/zero wind is not physical zero wind.",
        "A missing future record is masked, never automatically assigned a dissipation class.",
        "The supplied frame order was checked on one resident sample: index 0 is current. Folder 6h/12h/18h describes requested history; exact source frame timestamps are unavailable in the NPY.",
        "Default targets follow course-listed development-phase TDs. Some other JMA grade-2 systems in the scene are omitted, especially post-intensification weakening systems. This is not a complete all-grade-2 detection label set; see omitted_current_jma_td_audit.json.",
    ])
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary
