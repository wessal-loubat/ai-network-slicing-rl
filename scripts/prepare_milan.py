"""Extract a small, real-traffic dataset from the Telecom Italia Milan CDR files.

Input : the daily files of "Telecommunications - SMS, Call, Internet - MI"
        (Harvard Dataverse, doi:10.7910/DVN/EGZHFV; Barlacchi et al., Sci. Data 2015),
        one file per day (.txt / .csv, optionally inside .zip or .gz), placed in one folder.
Output: data/milan/milan_selected.csv  (square_id, time, internet, sms, call)
        data/milan/milan_meta.json       (files read, detected format, selected squares)

Each record gives, for one grid square (~235 m), one 10-min interval and one country code,
an activity proportional to received/sent SMS, received/issued calls and Internet CDRs.
We sum over country codes and over in/out, then keep `--n-squares` squares spread over
the activity quantiles (busy centre, residential, quiet areas), so the dataset stays small.

Usage (PowerShell, from the repository root):
    python scripts/prepare_milan.py --input C:\\path\\to\\milan_files
    python scripts/prepare_milan.py --input C:\\path\\to\\milan_files --peek   # show the detected format only
"""
from __future__ import annotations

import argparse
import gzip
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# Column order of the original Dataverse .txt files (tab separated, no header).
RAW_COLUMNS = ["square_id", "time_ms", "country_code", "sms_in", "sms_out", "call_in", "call_out", "internet"]
# Header names used by known re-distributions (CSV with a header row), mapped to our names.
ALIASES = {
    "square_id": ["square_id", "squareid", "cellid", "cell_id", "gridid", "grid_id", "square"],
    "time": ["time_ms", "time_interval", "timeinterval", "datetime", "time", "timestamp"],
    "country_code": ["country_code", "countrycode", "country"],
    "sms_in": ["sms_in", "smsin", "sms-in"], "sms_out": ["sms_out", "smsout", "sms-out"],
    "call_in": ["call_in", "callin", "call-in"], "call_out": ["call_out", "callout", "call-out"],
    "internet": ["internet", "internet_traffic", "internettraffic"],
}


def members(path: Path):
    """[(name, opener)] for a plain, .gz or .zip file; opener() returns a fresh text stream."""
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.endswith((".txt", ".csv"))]
        return [(n, lambda n=n: io.TextIOWrapper(zipfile.ZipFile(path).open(n), encoding="utf-8",
                                                  errors="replace")) for n in names]
    if path.suffix == ".gz":
        return [(path.name, lambda: gzip.open(path, "rt", encoding="utf-8", errors="replace"))]
    return [(path.name, lambda: open(path, encoding="utf-8", errors="replace"))]


def detect_format(first_lines: list[str]) -> dict:
    sample = first_lines[0]
    sep = "\t" if "\t" in sample else ("," if "," in sample else r"\s+")
    fields = [f.strip().strip('"').lower() for f in (sample.split(sep) if sep != r"\s+" else sample.split())]
    has_header = any(c.isalpha() for c in "".join(fields))
    if has_header:
        mapping = {}
        for ours, names in ALIASES.items():
            for i, f in enumerate(fields):
                if f in names:
                    mapping[ours] = i
        missing = [k for k in ("square_id", "time", "internet") if k not in mapping]
        if missing:
            raise ValueError(f"header {fields} not understood (missing {missing})")
        return {"sep": sep, "header": True, "columns": fields, "mapping": mapping}
    if len(fields) != len(RAW_COLUMNS):
        raise ValueError(f"expected {len(RAW_COLUMNS)} columns without header, got {len(fields)}: {fields}")
    return {"sep": sep, "header": False, "columns": RAW_COLUMNS,
            "mapping": {"square_id": 0, "time": 1, "country_code": 2, "sms_in": 3, "sms_out": 4,
                        "call_in": 5, "call_out": 6, "internet": 7}}


def read_day(stream, fmt: dict, string_tz: str = "UTC") -> pd.DataFrame:
    """Aggregate one daily file to (square_id, time) with internet / sms / call activity."""
    m = fmt["mapping"]
    names = list(range(len(fmt["columns"])))
    use = sorted(set(v for k, v in m.items() if k != "country_code"))
    parts = []
    for chunk in pd.read_csv(stream, sep=fmt["sep"], header=0 if fmt["header"] else None, names=names,
                             usecols=use, chunksize=2_000_000, engine="c" if fmt["sep"] != r"\s+" else "python"):
        out = pd.DataFrame({"square_id": pd.to_numeric(chunk[m["square_id"]], errors="coerce")})
        t = chunk[m["time"]]
        if pd.api.types.is_numeric_dtype(t):
            out["time"] = pd.to_datetime(t, unit="ms", utc=True).dt.tz_convert("Europe/Rome").dt.tz_localize(None)
        else:
            # Text timestamps of the CSV re-distributions are in UTC (the file of 4 Nov starts on
            # 3 Nov at 23:00); converted to Milan local time so that hours of the day are right.
            out["time"] = pd.to_datetime(t, errors="coerce")
            if string_tz:
                out["time"] = (out["time"].dt.tz_localize(string_tz).dt.tz_convert("Europe/Rome")
                               .dt.tz_localize(None))
        get = lambda k: pd.to_numeric(chunk[m[k]], errors="coerce").fillna(0.0) if k in m else 0.0  # noqa: E731
        out["internet"] = get("internet")
        out["sms"] = get("sms_in") + get("sms_out")
        out["call"] = get("call_in") + get("call_out")
        parts.append(out.dropna(subset=["square_id", "time"])
                     .groupby(["square_id", "time"], as_index=False)[["internet", "sms", "call"]].sum())
    day = pd.concat(parts).groupby(["square_id", "time"], as_index=False)[["internet", "sms", "call"]].sum()
    day["square_id"] = day["square_id"].astype(int)
    return day


def select_squares(df: pd.DataFrame, n: int) -> list[int]:
    """n squares spread over the quantiles of total Internet activity (ignoring the quietest 20 %),
    requiring every 10-min interval to be present (no gaps)."""
    counts = df.groupby("square_id")["time"].nunique()
    complete = counts[counts >= counts.max()].index
    total = df[df.square_id.isin(complete)].groupby("square_id")["internet"].sum().sort_values()
    total = total.iloc[int(0.2 * len(total)):]
    idx = np.unique(np.linspace(0, len(total) - 1, n).round().astype(int))
    return [int(s) for s in total.index[idx]]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="folder with the daily Milan files")
    p.add_argument("--out", default=str(ROOT / "data" / "milan"))
    p.add_argument("--n-squares", type=int, default=30)
    p.add_argument("--peek", action="store_true", help="only print the detected format of the first file")
    p.add_argument("--string-tz", default="UTC",
                   help="time zone of text timestamps (UTC for the CSV copies; '' to keep them as is)")
    args = p.parse_args()

    files = sorted(f for f in Path(args.input).iterdir()
                   if f.suffix in (".txt", ".csv", ".zip", ".gz") and f.is_file())
    if not files:
        raise SystemExit(f"no .txt/.csv/.zip/.gz file in {args.input}")
    print(f"{len(files)} file(s) found")

    days, meta_files, fmt = [], [], None
    for f in files:
        for name, opener in members(f):
            with opener() as stream:
                head = [stream.readline() for _ in range(3)]
            fmt = detect_format(head)
            if args.peek:
                print(f"{name}: separator={fmt['sep']!r}, header={fmt['header']}, columns={fmt['columns']}")
                print("first lines:", *[h.rstrip() for h in head], sep="\n  ")
                return
            with opener() as stream:
                day = read_day(stream, fmt, args.string_tz)
            print(f"  {name}: {day.square_id.nunique()} squares, {day.time.nunique()} intervals, "
                  f"{day.time.min()} -> {day.time.max()}")
            days.append(day)
            meta_files.append(name)

    df = pd.concat(days).groupby(["square_id", "time"], as_index=False)[["internet", "sms", "call"]].sum()
    squares = select_squares(df, args.n_squares)
    sel = df[df.square_id.isin(squares)].sort_values(["square_id", "time"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    sel.to_csv(out / "milan_selected.csv", index=False, float_format="%.4f")
    meta = {"source": "Telecom Italia, Telecommunications - SMS, Call, Internet - MI, doi:10.7910/DVN/EGZHFV",
            "files": meta_files, "format": {k: v for k, v in fmt.items() if k != "mapping"},
            "time_zone": "Europe/Rome (local time)", "squares": squares, "n_rows": int(len(sel)),
            "first_time": str(sel.time.min()), "last_time": str(sel.time.max())}
    (out / "milan_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nkept {len(squares)} squares, {len(sel)} rows -> {out / 'milan_selected.csv'}")


if __name__ == "__main__":
    main()
