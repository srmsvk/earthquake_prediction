#!/usr/bin/env python3
"""Prepare the 20 aftershock-sequence catalogs for phase-one analysis.

Uses only Python's standard library. Outputs are written under data_processed/.
Raw magnitude values are preserved; mixed magnitude scales are flagged rather
than silently converted.
"""

from __future__ import annotations

import csv
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
ROOT = PROJECT_ROOT
DATA_DIR = PROJECT_ROOT / "data" / "raw"
SEQ_DIR = DATA_DIR / "test_eq_data"
CATALOG = DATA_DIR / "test_eq_catalog.csv"
OUT_DIR = PROJECT_ROOT / "data" / "processed"

WINDOWS = [("T1", 0, 24), ("T2", 24, 72), ("T3", 72, 168)]


def parse_datetime(date_text: str, time_text: str) -> datetime:
    text = f"{date_text.strip()} {time_text.strip()}"
    for fmt in (
        "%Y-%m-%d %H:%M:%S", "%Y/%m/%d %H:%M:%S",
        "%Y-%m-%d %H:%M:%S.%f", "%Y/%m/%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M", "%Y/%m/%d %H:%M",
    ):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            pass
    raise ValueError(f"Unrecognized Date/Time: {text!r}")


def number(value: str):
    value = (value or "").strip()
    if not value:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def fmt_num(value):
    return "" if value is None else f"{value:g}"


def main():
    OUT_DIR.mkdir(exist_ok=True)
    with CATALOG.open(encoding="utf-8-sig", newline="") as f:
        catalog_rows = list(csv.DictReader(f))
    catalog_by_id = {}
    for row in catalog_rows:
        event_id = "".join(row[k].strip().zfill(2) for k in
                           ("Year", "Month", "Day", "Hour", "Minute", "Second"))
        catalog_by_id[event_id] = row

    master_out, window_out, quality = [], [], []
    files = sorted(SEQ_DIR.glob("*_eq.csv"))
    for path in files:
        event_id = path.stem.removesuffix("_eq")
        with path.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        parsed = []
        row_issues = []
        for i, row in enumerate(rows, start=2):
            try:
                dt = parse_datetime(row.get("Date", ""), row.get("Time", ""))
            except ValueError as exc:
                row_issues.append(f"line {i}: {exc}")
                continue
            lat, lon = number(row.get("Lat", "")), number(row.get("Lon", ""))
            depth, mag = number(row.get("Depth", "")), number(row.get("Mag", ""))
            if lat is not None and not -90 <= lat <= 90:
                row_issues.append(f"line {i}: latitude out of range ({lat})")
            if lon is not None and not -180 <= lon <= 180:
                row_issues.append(f"line {i}: longitude out of range ({lon})")
            parsed.append({
                "dt": dt, "lat": lat, "lon": lon, "depth": depth, "mag": mag,
                "magtype": (row.get("MagType") or "").strip(),
                "source": (row.get("Source") or "").strip(),
                "raw_date": (row.get("Date") or "").strip(),
                "raw_time": (row.get("Time") or "").strip(),
            })

        if not parsed:
            quality.append({"sequence_id": event_id, "status": "ERROR", "issues": "; ".join(row_issues) or "No parseable rows"})
            continue
        parsed.sort(key=lambda x: x["dt"])
        catalog = catalog_by_id.get(event_id, {})
        # The filename ID and mainshock catalog define t=0. Sequence files can
        # contain background events from before the mainshock, so their first
        # row must never be assumed to be the mainshock.
        catalog_dt = datetime.strptime(event_id, "%Y%m%d%H%M%S")
        main = next((e for e in parsed if e["dt"] == catalog_dt), None)
        mag_types = sorted({e["magtype"] for e in parsed if e["magtype"]})
        sources = sorted({e["source"] for e in parsed if e["source"]})
        duplicate_times = len(parsed) - len({e["dt"] for e in parsed})
        magnitudes = [e["mag"] for e in parsed if e["mag"] is not None]
        master_out.append({
            "sequence_id": event_id,
            "mainshock_datetime_from_id": catalog_dt.isoformat(sep=" "),
            "mainshock_row_present_in_sequence": "YES" if main else "NO",
            "mainshock_lon": catalog.get("Lon", ""),
            "mainshock_lat": catalog.get("Lat", ""),
            "mainshock_depth_km": catalog.get("Depth", ""),
            "mainshock_mag_catalog": catalog.get("Mag", ""),
            "mainshock_magtype_catalog": catalog.get("MagType", ""),
            "mainshock_mag_sequence": fmt_num(main["mag"] if main else None),
            "mainshock_magtype_sequence": main["magtype"] if main else "",
            "catalog_source": catalog.get("Source", ""),
            "sequence_sources": "|".join(sources),
            "sequence_event_rows": len(parsed),
            "sequence_mag_missing": sum(e["mag"] is None for e in parsed),
            "sequence_depth_missing": sum(e["depth"] is None for e in parsed),
            "sequence_mag_types": "|".join(mag_types),
            "sequence_start": parsed[0]["dt"].isoformat(sep=" "),
            "sequence_end": parsed[-1]["dt"].isoformat(sep=" "),
            "sequence_duration_hours_from_mainshock": fmt_num((parsed[-1]["dt"] - catalog_dt).total_seconds() / 3600),
        })

        aftershocks = [e for e in parsed if e["dt"] > catalog_dt]
        for name, lower, upper in WINDOWS:
            selected = []
            for event in aftershocks:
                hours = (event["dt"] - catalog_dt).total_seconds() / 3600
                in_window = (hours <= upper and (hours > lower if lower else hours >= 0))
                if in_window:
                    selected.append((event, hours))
            with_mag = [(e, h) for e, h in selected if e["mag"] is not None]
            # This is the largest recorded numeric value, not a harmonized
            # cross-scale maximum. The warning column makes that limitation clear.
            winner = max(with_mag, key=lambda pair: pair[0]["mag"]) if with_mag else (None, None)
            mw_types = {"mw", "mwc", "mwb", "mwr", "mww"}
            mw_events = [(e, h) for e, h in with_mag if e["magtype"].lower() in mw_types]
            ms_events = [(e, h) for e, h in with_mag if e["magtype"].lower() == "ms"]
            mw_winner = max(mw_events, key=lambda pair: pair[0]["mag"]) if mw_events else (None, None)
            ms_winner = max(ms_events, key=lambda pair: pair[0]["mag"]) if ms_events else (None, None)
            types_here = sorted({e["magtype"] for e, _ in with_mag if e["magtype"]})
            window_out.append({
                "sequence_id": event_id,
                "window": name,
                "window_start_hour_exclusive": lower if lower else "",
                "window_end_hour_inclusive": upper,
                "event_count": len(selected),
                "events_with_magnitude": len(with_mag),
                "largest_recorded_mag_numeric": fmt_num(winner[0]["mag"] if winner[0] else None),
                "largest_recorded_magtype": winner[0]["magtype"] if winner[0] else "",
                "largest_event_datetime_in_file": winner[0]["dt"].isoformat(sep=" ") if winner[0] else "",
                "largest_event_hours_after_mainshock": fmt_num(winner[1] if winner[1] is not None else None),
                "largest_mw_family_mag": fmt_num(mw_winner[0]["mag"] if mw_winner[0] else None),
                "largest_mw_family_type": mw_winner[0]["magtype"] if mw_winner[0] else "",
                "largest_mw_family_datetime": mw_winner[0]["dt"].isoformat(sep=" ") if mw_winner[0] else "",
                "largest_mw_family_hours": fmt_num(mw_winner[1] if mw_winner[1] is not None else None),
                "largest_ms_mag": fmt_num(ms_winner[0]["mag"] if ms_winner[0] else None),
                "largest_ms_datetime": ms_winner[0]["dt"].isoformat(sep=" ") if ms_winner[0] else "",
                "largest_ms_hours": fmt_num(ms_winner[1] if ms_winner[1] is not None else None),
                "mw_family_event_count": len(mw_events),
                "ms_event_count": len(ms_events),
                "magnitude_types_in_window": "|".join(types_here),
                "mixed_magnitude_types_warning": "YES" if len(types_here) > 1 else "NO",
                "target_status": "PROVISIONAL_RAW_SCALE_MAX" if winner[0] else "NO_MAGNITUDE_RECORDED",
            })

        issues = list(row_issues)
        if event_id not in catalog_by_id:
            issues.append("sequence ID absent from mainshock catalog")
        if duplicate_times:
            issues.append(f"{duplicate_times} duplicate timestamps")
        before_count = sum(e["dt"] < catalog_dt for e in parsed)
        if before_count:
            issues.append(f"{before_count} pre-mainshock/background rows excluded from window targets")
        if not main:
            issues.append("mainshock row absent from sequence; t=0 taken from filename/catalog ID")
        if len(mag_types) > 1:
            issues.append("multiple magnitude types; raw numeric maxima are provisional")
        if len(parsed) and (parsed[-1]["dt"] - main["dt"]).total_seconds() < 168 * 3600:
            issues.append("last catalog event occurs before 168 h; T3 completeness needs checking")
        quality.append({
            "sequence_id": event_id, "status": "REVIEW" if issues else "OK",
            "rows_read": len(rows), "rows_parsed": len(parsed),
            "mag_types": "|".join(mag_types), "sources": "|".join(sources),
            "mainshock_row_present_in_sequence": "YES" if main else "NO",
            "pre_mainshock_rows": before_count,
            "duplicate_timestamps": duplicate_times,
            "issues": "; ".join(issues),
        })

    def write_csv(name, rows):
        if not rows:
            return
        with (OUT_DIR / name).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    write_csv("mainshock_summary.csv", master_out)
    write_csv("window_targets.csv", window_out)
    write_csv("data_quality_report.csv", quality)
    with (OUT_DIR / "README.txt").open("w", encoding="utf-8") as f:
        f.write("Phase 1 data-preparation outputs\n")
        f.write("- mainshock_summary.csv: one row per sequence with catalog and sequence mainshock fields.\n")
        f.write("- window_targets.csv: provisional window summaries for T1/T2/T3.\n")
        f.write("- data_quality_report.csv: parsing and interpretation checks.\n\n")
        f.write("Important: largest_recorded_mag_numeric compares raw numeric magnitudes only.\n")
        f.write("Where a window contains multiple MagType values, the maximum is provisional;\n")
        f.write("do not treat it as a harmonized target until the scoring magnitude scale is resolved.\n")
        f.write("T=0 is parsed from the mainshock ID and catalog; sequence rows before T=0 are\n")
        f.write("excluded from window labels. Times are preserved as naive timestamps. Confirm\n")
        f.write("timezone consistency before producing absolute submission timestamps.\n")
        f.write("before producing submission timestamps.\n")

    print(f"Sequences: {len(files)}; mainshock rows: {len(master_out)}; window rows: {len(window_out)}")
    print(f"Outputs: {OUT_DIR}")
    print("Quality statuses:", dict(Counter(r["status"] for r in quality)))
    print("Window target statuses:", dict(Counter(r["target_status"] for r in window_out)))


if __name__ == "__main__":
    main()
