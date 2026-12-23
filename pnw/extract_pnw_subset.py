"""
Extract the pretraining subset (set A, which contains sets B-E) from the big PNW waveform file
into a small SeisBench-format dataset.

Run (after the download finished), in D:\\seismo\\data\\pnw :
    python -m pip install h5py scipy seisbench pandas numpy
    python extract_pnw_subset.py
Options:
    --waveforms comcat_waveforms.hdf5   --metadata comcat_metadata.csv   --sets pretrain_out
    --out pnw_pretrain                  (output folder; existing files are protected)
    --overwrite                         explicitly replace existing output files
    --rate 50                           target sampling rate (Hz)
    --before-p 15 --after-p 75          window around the P arrival (s) -> 90 s
    --keep-full                         keep the original 150 s @ 100 Hz instead (about 3x bigger)

What it does
  1. reads the trace list from pretrain_out/candidate_A_all_quality.csv (A contains B, C, D, E)
  2. reads those traces from the big HDF5 file (grouped by block, so it is fast)
  3. reorders components to Z, N, E; removes the mean; resamples 100 -> 50 Hz (with anti-alias filter);
     cuts a P-aligned window (15 s before P to 75 s after P), zero-padding if the trace is too short
  4. writes pnw_pretrain/waveforms.hdf5 + metadata.csv (SeisBench format, opens with sbd.WaveformDataset)
     metadata keeps all original columns + set_A ... set_E flags (True if the trace is in that set)
  5. verifies source names, set flags, counts and sampled waveforms; writes extract_report.txt
A --limit run is only a smoke test; keep the original comcat_waveforms.hdf5.
"""

import argparse
from collections import Counter
import glob
import os
import time


def prepare_selection(metadata_names, sets, limit=None):
    """Validate the complete request before selecting any smoke-test prefix."""
    if "set_A" not in sets or not sets["set_A"]:
        raise ValueError("Candidate set A must contain at least one trace.")
    if limit is not None and (not isinstance(limit, int) or limit <= 0):
        raise ValueError("--limit must be a positive integer")
    requested = set(sets["set_A"])
    for key, names in sets.items():
        outside = set(names) - requested
        if outside:
            raise ValueError(f"{key} contains {len(outside)} trace names outside set_A: {sorted(outside)[:5]}")
    metadata_names = list(metadata_names)
    counts = Counter(metadata_names)
    missing = requested - counts.keys()
    duplicated = {name for name in requested if counts[name] > 1}
    if missing or duplicated:
        raise ValueError("Candidate metadata mismatch: "
                         f"{len(missing)} missing names {sorted(missing)[:5]}; "
                         f"{len(duplicated)} duplicated names {sorted(duplicated)[:5]}")
    selected = [name for name in metadata_names if name in requested]
    return selected if limit is None else selected[:limit]


def _set_flag(value):
    """Read booleans without treating a missing value or the string 'False' as true."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "false", "1", "0"):
        return value.strip().lower() in ("true", "1")
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    return None


def check_output_metadata(records, expected_names, expected_sets):
    """Check every output source name and membership flag, including equal-count substitutions."""
    records = list(records)
    expected = set(expected_names)
    source_names = [row.get("source_trace_name") for row in records]
    actual = Counter(source_names)
    missing = expected - actual.keys()
    extra = actual.keys() - expected
    duplicated = {name for name, count in actual.items() if count > 1}
    checks = [("trace count", len(records) == len(expected),
               f"{len(records):,} vs expected {len(expected):,}"),
              ("source trace names", not missing and not extra and not duplicated,
               f"missing={len(missing)}, unexpected={len(extra)}, duplicated={len(duplicated)}")]
    for key, members in expected_sets.items():
        expected_members = set(members).intersection(expected)
        flags = [_set_flag(row.get(key)) for row in records]
        invalid = sum(flag is None for flag in flags)
        mismatched = sum(flag != (name in expected_members) for name, flag in zip(source_names, flags))
        count = sum(flag is True for flag in flags)
        checks.append((f"{key} membership", invalid == 0 and mismatched == 0 and count == len(expected_members),
                       f"{count:,} vs expected {len(expected_members):,}; "
                       f"invalid={invalid}, mismatched={mismatched}"))
    return checks


def verification_message(ok, smoke_test):
    if not ok:
        return "CHECK FAILED - keep the original waveform file and inspect extract_report.txt."
    if smoke_test:
        return "SMOKE TEST PASSED - limited extraction only; keep the original waveform file."
    return "VERIFIED - all requested traces and set flags match; sampled waveforms passed checks."


def output_paths(output_dir, source_paths, overwrite=False):
    """Protect existing outputs and reject aliases of any input, including hard links."""
    paths = [os.path.join(output_dir, name)
             for name in ("metadata.csv", "waveforms.hdf5", "extract_report.txt")]
    for output in paths:
        for source in source_paths:
            same = os.path.normcase(os.path.realpath(output)) == os.path.normcase(os.path.realpath(source))
            if not same and os.path.exists(output) and os.path.exists(source):
                same = os.path.samefile(output, source)
            if same:
                raise ValueError(f"Output path {output} refers to input {source}. "
                                 "Source files cannot be overwritten; choose a different --out directory.")
    existing = [path for path in paths if os.path.lexists(path)]
    if existing and not overwrite:
        raise ValueError("Refusing to overwrite existing output files: " + ", ".join(existing) + ". "
                         "Choose a different --out directory (recommended for --limit), "
                         "or pass --overwrite explicitly.")
    return paths[0], paths[1]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--waveforms", default="comcat_waveforms.hdf5")
    ap.add_argument("--metadata", default="comcat_metadata.csv")
    ap.add_argument("--sets", default="pretrain_out")
    ap.add_argument("--out", default="pnw_pretrain")
    ap.add_argument("--overwrite", action="store_true", help="explicitly replace existing output files")
    ap.add_argument("--rate", type=float, default=50)
    ap.add_argument("--before-p", type=float, default=15)
    ap.add_argument("--after-p", type=float, default=75)
    ap.add_argument("--keep-full", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="only first N traces (for a quick test)")
    args = ap.parse_args(argv)
    if args.limit is not None and args.limit <= 0:
        ap.error("--limit must be a positive integer")

    import h5py
    import numpy as np
    import pandas as pd
    from scipy.signal import resample_poly

    t0 = time.time()
    log_lines = []


    def log(s):
        print(time.strftime("%H:%M:%S"), s, flush=True)
        log_lines.append(str(s))


    def parse_location(loc):
        out = []
        for part in loc.replace(" ", "").split(","):
            bits = part.split(":")
            conv = [int(b) if b != "" else None for b in bits]
            out.append(conv[0] if len(bits) == 1 else slice(*conv))
        return tuple(out)


    # ------------------------------------------------------------------ 1. which traces
    sets = {}
    candidate_files = sorted(glob.glob(os.path.join(args.sets, "candidate_*.csv")))
    for f in candidate_files:
        name = os.path.basename(f)[len("candidate_"):-4]          # e.g. A_all_quality
        key = "set_" + name.split("_")[0]
        if key in sets:
            raise SystemExit(f"Multiple candidate files define {key}.")
        names = pd.read_csv(f, usecols=["trace_name"]).trace_name
        if names.isna().any() or names.astype(str).duplicated().any():
            raise SystemExit(f"Missing or duplicate trace names in {f}.")
        sets[key] = set(names.astype(str))
    if "set_A" not in sets:
        raise SystemExit(f"candidate_A_all_quality.csv not found in {args.sets}. Run pnw_pretrain_analysis.py first.")
    log("sets found: " + ", ".join(f"{k}={len(v):,}" for k, v in sets.items()))

    meta = pd.read_csv(args.metadata, low_memory=False)
    meta["trace_name"] = meta.trace_name.astype(str)
    try:
        expected_names = prepare_selection(meta.trace_name.tolist(), sets, args.limit)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    sel = meta[meta.trace_name.isin(expected_names)].copy()
    for k, v in sets.items():
        sel[k] = sel.trace_name.isin(v)
    expected_sets = {k: v.intersection(expected_names) for k, v in sets.items()}
    log(f"selected {len(sel):,} of {len(sets['set_A']):,} requested traces from metadata")

    try:
        if sel.trace_name.str.count(r"\$").ne(1).any():
            raise ValueError("each trace name must contain one '$' separator")
        sel["x_block"] = sel.trace_name.str.split("$").str[0]
        sel["x_loc"] = sel.trace_name.str.split("$").str[1].fillna(":")
        sel["x_row"] = sel.x_loc.str.split(",").str[0].astype(int)
        if sel.x_block.eq("").any():
            raise ValueError("the waveform block name is empty")
        for location in sel.x_loc.unique():
            parsed = parse_location(location)
            if not 1 <= len(parsed) <= 3 or not isinstance(parsed[0], int):
                raise ValueError(f"invalid row/slice selector {location!r}")
            if any(not isinstance(part, slice) or part.step == 0 for part in parsed[1:]):
                raise ValueError(f"invalid component/sample slices {location!r}")
    except (TypeError, ValueError, OverflowError) as exc:
        raise SystemExit("Malformed trace location: " + str(exc) + ". "
                         "Expected block$row[,component_slice,sample_slice].") from exc

    try:
        out_meta_path, out_wave_path = output_paths(
            args.out, [args.metadata, args.waveforms, *candidate_files], args.overwrite)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    os.makedirs(args.out, exist_ok=True)

    # ------------------------------------------------------------------ 2. open source file
    src = h5py.File(args.waveforms, "r")
    df = {k: src["data_format"][k][()] for k in src["data_format"].keys()} if "data_format" in src else {}
    df = {k: (v.decode() if isinstance(v, bytes) else v) for k, v in df.items()}
    src_order = str(df.get("component_order", "ZNE"))
    dim_order = str(df.get("dimension_order", "CW"))
    src_rate = float(sel["trace_sampling_rate_hz"].iloc[0]) if "trace_sampling_rate_hz" in sel else 100.0
    log(f"source format: {df}  -> component order {src_order}, dimension order {dim_order}, {src_rate} Hz")
    if dim_order != "CW":
        raise SystemExit("Expected dimension order CW (components x samples).")


    def comp_index(order_row):
        """indices that reorder a trace's components to Z, N, E (falls back to dataset order)."""
        order = str(order_row) if isinstance(order_row, str) and order_row else src_order
        return [order.index(c) if c in order else None for c in "ZNE"]


    # ------------------------------------------------------------------ 3. read + process + write
    import seisbench.data as sbd  # noqa: E402

    rate = src_rate if args.keep_full else args.rate
    up, down = (1, 1) if args.keep_full else (int(round(rate)), int(round(src_rate)))
    g = np.gcd(up, down)
    up, down = up // g, down // g
    n_before, n_after = int(args.before_p * rate), int(args.after_p * rate)
    win = n_before + n_after

    for p in (out_meta_path, out_wave_path):
        if args.overwrite and os.path.lexists(p):
            os.remove(p)

    order_col = "trace_component_order" if "trace_component_order" in sel else None

    n_done, n_pad, n_bad = 0, 0, 0
    with sbd.WaveformDataWriter(out_meta_path, out_wave_path) as writer:
        writer.data_format = {"dimension_order": "CW", "component_order": "ZNE",
                              "sampling_rate": rate, "measurement": "velocity", "unit": "counts",
                              "instrument_response": "not restituted"}
        for block, grp in sel.sort_values(["x_block", "x_row"]).groupby("x_block", sort=False):
            ds = src["data"][block]
            rows = grp.x_row.values
            # one read per block with sorted unique rows (much faster than trace-by-trace)
            urows = np.unique(rows)
            data = ds[urows.tolist()] if len(urows) < ds.shape[0] else ds[()]
            pos = {r: i for i, r in enumerate(urows)} if len(urows) < ds.shape[0] else {r: r for r in urows}
            for rec in grp.itertuples(index=False):
                loc = parse_location(rec.x_loc)
                x = data[pos[rec.x_row]]
                x = x[loc[1:]] if len(loc) > 1 else x          # apply the remaining slices (components, samples)
                x = np.asarray(x, dtype=np.float64)
                ci = comp_index(getattr(rec, order_col) if order_col else None)
                x = np.stack([x[i] if i is not None and i < x.shape[0] else np.zeros(x.shape[1]) for i in ci])
                if not np.all(np.isfinite(x)):
                    x = np.nan_to_num(x)
                    n_bad += 1
                x = x - x.mean(axis=1, keepdims=True)
                m = rec._asdict()
                p_src = m.get("trace_P_arrival_sample")
                s_src = m.get("trace_S_arrival_sample")
                if args.keep_full:
                    y, p_new, s_new, start_shift = x, p_src, s_src, 0.0
                else:
                    xr = resample_poly(x, up, down, axis=1)
                    p = int(round(p_src * up / down))
                    a, b = p - n_before, p + n_after
                    y = np.zeros((3, win))
                    lo, hi = max(a, 0), min(b, xr.shape[1])
                    y[:, lo - a: hi - a] = xr[:, lo:hi]
                    if lo > a or hi < b:
                        n_pad += 1
                    p_new = n_before
                    s_new = (round(s_src * up / down) - a) if pd.notna(s_src) else np.nan
                    start_shift = a / rate
                m = {k: v for k, v in m.items() if not k.startswith("x_")}
                m["trace_sampling_rate_hz"] = rate
                m["trace_P_arrival_sample"] = p_new
                m["trace_S_arrival_sample"] = s_new
                if "trace_start_time" in m and not args.keep_full:
                    m["trace_start_time"] = (pd.Timestamp(m["trace_start_time"]) + pd.Timedelta(seconds=start_shift)).isoformat()
                m["trace_component_order"] = "ZNE"
                m["source_trace_name"] = m.pop("trace_name")
                writer.add_trace(m, y.astype(np.float32))
                n_done += 1
            if n_done % 5000 < len(grp):
                el = time.time() - t0
                log(f"  {n_done:,}/{len(sel):,} traces  ({el / 60:.1f} min, ~{el / n_done * (len(sel) - n_done) / 60:.0f} min left)")
    src.close()
    log(f"written {n_done:,} traces; zero-padded windows: {n_pad:,}; traces with NaN/inf fixed: {n_bad}")

    # ------------------------------------------------------------------ 4. verify
    checks = []
    try:
        ds = sbd.WaveformDataset(args.out, component_order="ZNE", dimension_order="NCW", cache=None)
        checks.extend(check_output_metadata(ds.metadata.to_dict("records"), expected_names, expected_sets))
        checks.append(("written trace count", n_done == len(expected_names),
                       f"{n_done:,} vs expected {len(expected_names):,}"))
        idx = np.random.default_rng(0).choice(len(ds), size=min(200, len(ds)), replace=False)
        shapes = set()
        finite = True
        for i in idx:
            waveform = ds.get_waveforms(int(i))
            shapes.add(waveform.shape)
            finite &= bool(np.all(np.isfinite(waveform)))
        shape_ok = (len(shapes) == 1 and all(len(shape) == 2 and shape[0] == 3 for shape in shapes)
                    if args.keep_full else shapes == {(3, win)})
        checks.append(("sampled shape", shape_ok, str(shapes)))
        checks.append(("sampled waveforms finite", finite and len(idx) > 0, f"{len(idx):,} checked"))
        if not args.keep_full:
            pz = ds.metadata.trace_P_arrival_sample.unique()
            checks.append(("P at fixed sample", len(pz) == 1 and pz[0] == n_before, str(pz[:5])))
    except Exception as exc:
        checks.append(("dataset verification", False, f"{type(exc).__name__}: {exc}"))
    ok = all(good for _, good, _ in checks)
    for name, good, info in checks:
        log(f"  [{'OK' if good else 'FAIL'}] {name}: {info}")
    size_gb = os.path.getsize(out_wave_path) / 1e9 if os.path.isfile(out_wave_path) else 0.0
    log(f"output: {out_wave_path} ({size_gb:.2f} GB) + metadata.csv")
    log(verification_message(ok, args.limit is not None))
    log(f"total time {(time.time() - t0) / 60:.1f} min")
    with open(os.path.join(args.out, "extract_report.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
