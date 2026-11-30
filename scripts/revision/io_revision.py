"""
io_revision.py  --  shared I/O, ground-truth join, and cost loading for the
revision analysis.  ONE code path for BOTH the synthetic and real tracks, via
a TrackConfig.

Data layout (external to the repo). The data root is the environment variable REVISION_ROOT, or the folder
revision_results/ in the repository root when the variable is not set:
    <root>/syn_delay    <root>/syn_reeval       (synthetic)
    <root>/real_delay   <root>/real_reeval      (real)

Filename grammar (group = stream for synthetic, dataset for real):
    synthetic:  P_y_x__<group>__<learner>__rho<TOK>__seed<N>[__refined].parquet
    real:       <group>__<learner>__delta<TOK>pct__seed<N>[__refined].parquet

Columns (identical on both tracks):
    delay/arrival:  t_arrival, t_release, true_class, pred_class
    refined:        instance_id, t_arrival, t_refinement, arrival_pred,
                    refined_pred, delta_t
    costStats:      learner, <sweep>, seed, n_instances, wall_ms, cpu_ms,
                    model_bytes, pending_max, pending_mean,
                    [n_replayed | reeval_predictions]

Ground truth is GROUP-INTRINSIC (same instance order across every learner / rho /
delta / seed of a group), so we build one t_arrival -> true_class table per group
from any single delay file and reuse it for all that group's reeval cells.
Verified for synthetic: identical across all 600 delay files per stream.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

# Learners whose output is seed-invariant (deterministic) -> single seed only.
DETERMINISTIC_LEARNERS = frozenset({"NV", "KNN"})

DEFAULT_ROOT = Path(os.environ.get("REVISION_ROOT") or Path(__file__).resolve().parents[2] / "revision_results")


# ---------------------------------------------------------------------------
# Sweep-token parsing: "0p25" -> 0.25 ; "1p0" -> 1.0 ; "0p1pct" -> 0.1
# ---------------------------------------------------------------------------
def _parse_rho(tok: str) -> float:
    return float(tok.replace("p", "."))


def _parse_delta(tok: str) -> float:
    # token like "0p1pct" (0.1 percent), "1p0pct" (1.0 percent)
    return float(tok[:-3].replace("p", ".")) if tok.endswith("pct") else float(tok.replace("p", "."))


@dataclass(frozen=True)
class TrackConfig:
    name: str                      # "synthetic" | "real"
    group_name: str                # "stream" | "dataset"
    sweep_name: str                # "rho" | "delta_pct"
    sweep_label: str               # "ρ" | "δ"
    delay_dir: Path
    reeval_dir: Path
    _regex: re.Pattern
    _sweep_parse: Callable[[str], float]

    # ----- filename parsing -------------------------------------------------
    def parse(self, fname: str) -> Optional[dict]:
        """Parse a parquet/csv filename -> dict or None if it doesn't match."""
        m = self._regex.match(fname)
        if not m:
            return None
        tok = m.group("sweep")
        return {
            "group":    m.group("group"),
            "learner":  m.group("learner"),
            "sweep_raw": tok,                 # exact string key (merge-safe)
            "sweep":    self._sweep_parse(tok),  # float for ordering/plots
            "seed":     int(m.group("seed")),
            "refined":  bool(m.group("refined")),
        }


def synthetic_config(root: Path = DEFAULT_ROOT) -> TrackConfig:
    rx = re.compile(
        r"^P_y_x__(?P<group>.+?)__(?P<learner>[A-Za-z0-9_]+?)__"
        r"rho(?P<sweep>[0-9p]+)__seed(?P<seed>\d+)(?P<refined>__refined)?\.(?:parquet|csv)$"
    )
    return TrackConfig(
        name="synthetic", group_name="stream", sweep_name="rho", sweep_label="ρ",
        delay_dir=root / "syn_delay", reeval_dir=root / "syn_reeval",
        _regex=rx, _sweep_parse=_parse_rho,
    )


def real_config(root: Path = DEFAULT_ROOT) -> TrackConfig:
    rx = re.compile(
        r"^(?P<group>.+?)__(?P<learner>[A-Za-z0-9_]+?)__"
        r"delta(?P<sweep>[0-9p]+pct)__seed(?P<seed>\d+)(?P<refined>__refined)?\.(?:parquet|csv)$"
    )
    return TrackConfig(
        name="real", group_name="dataset", sweep_name="delta_pct", sweep_label="δ",
        delay_dir=root / "real_delay", reeval_dir=root / "real_reeval",
        _regex=rx, _sweep_parse=_parse_delta,
    )


CONFIGS = {"synthetic": synthetic_config, "real": real_config}


# ---------------------------------------------------------------------------
# Cell listings
# ---------------------------------------------------------------------------
def _list(folder: Path, cfg: TrackConfig, want_refined: bool) -> pd.DataFrame:
    rows = []
    if not folder.exists():
        return pd.DataFrame(columns=["group", "learner", "sweep_raw", "sweep", "seed", "path"])
    for p in folder.glob("*.parquet"):
        meta = cfg.parse(p.name)
        if meta is None or meta["refined"] != want_refined:
            continue
        rows.append({**{k: meta[k] for k in ("group", "learner", "sweep_raw", "sweep", "seed")},
                     "path": p})
    return pd.DataFrame(rows)


def list_delay_cells(cfg: TrackConfig) -> pd.DataFrame:
    """One row per delay/arrival result file."""
    return _list(cfg.delay_dir, cfg, want_refined=False)


def list_reeval_cells(cfg: TrackConfig) -> pd.DataFrame:
    """One row per reeval refined file."""
    return _list(cfg.reeval_dir, cfg, want_refined=True)


# ---------------------------------------------------------------------------
# Ground-truth lookup (group-intrinsic)
# ---------------------------------------------------------------------------
def build_ground_truth(cfg: TrackConfig) -> dict[str, pd.Series]:
    """
    group -> Series(index=t_arrival, value=true_class), built once per group
    from the first available delay file for that group.
    """
    delay = list_delay_cells(cfg)
    if delay.empty:
        raise FileNotFoundError(f"No delay files under {cfg.delay_dir}")
    gt: dict[str, pd.Series] = {}
    for group, sub in delay.groupby("group"):
        path = sub.iloc[0]["path"]
        df = pd.read_parquet(path, columns=["t_arrival", "true_class"])
        s = df.drop_duplicates("t_arrival").set_index("t_arrival")["true_class"]
        gt[group] = s.astype("int64")
    return gt


def load_refined_with_gt(path: Path, gt_series: pd.Series) -> pd.DataFrame:
    """
    Load a refined parquet, dedupe to the last refinement per instance (no-op for
    the predict-at-eviction one-row format; collapses legacy full-tick cells), and
    attach true_class via the group GT table joined on t_arrival.
    Returns columns: instance_id, t_arrival, arrival_pred, refined_pred, true_class
    """
    cols = ["instance_id", "t_arrival", "t_refinement", "arrival_pred", "refined_pred"]
    ref = pd.read_parquet(path, columns=cols)
    if "t_refinement" in ref.columns and ref["instance_id"].duplicated().any():
        ref = (ref.sort_values(["instance_id", "t_refinement"])
                  .groupby("instance_id", as_index=False).last())
    ref["true_class"] = ref["t_arrival"].map(gt_series)
    n_missing = int(ref["true_class"].isna().sum())
    if n_missing:
        ref = ref.dropna(subset=["true_class"])
    for c in ("arrival_pred", "refined_pred", "true_class"):
        ref[c] = ref[c].astype("int64")
    ref.attrs["n_missing_gt"] = n_missing
    return ref[["instance_id", "t_arrival", "arrival_pred", "refined_pred", "true_class"]]


# ---------------------------------------------------------------------------
# Cost ledgers (R4)
# ---------------------------------------------------------------------------
def load_cost(cfg: TrackConfig, kind: str) -> pd.DataFrame:
    """
    Concatenate all *costStats.csv under the delay (kind='delay') or reeval
    (kind='reeval') folder into one DataFrame. The sweep column is renamed to a
    uniform 'sweep' and seeds/learners kept as-is.
    """
    folder = cfg.delay_dir if kind == "delay" else cfg.reeval_dir
    frames = []
    for p in sorted(folder.glob("*costStats.csv")):
        df = pd.read_csv(p)
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    # uniform sweep column (synthetic 'rho' / real 'delta_pct')
    for cand in ("rho", "delta_pct"):
        if cand in out.columns:
            out = out.rename(columns={cand: "sweep"})
            break
    return out


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", choices=list(CONFIGS), default="synthetic")
    ap.add_argument("--root", default=str(DEFAULT_ROOT))
    args = ap.parse_args()

    cfg = CONFIGS[args.track](Path(args.root))
    print(f"== {cfg.name} track ==  group={cfg.group_name}  sweep={cfg.sweep_name}")
    delay = list_delay_cells(cfg)
    reev = list_reeval_cells(cfg)
    print(f"delay cells  : {len(delay):5d}  groups={sorted(delay['group'].unique()) if not delay.empty else []}")
    print(f"reeval cells : {len(reev):5d}  sweeps={sorted(reev['sweep'].unique()) if not reev.empty else []}")
    if not delay.empty:
        print(f"delay learners: {sorted(delay['learner'].unique())}")
        print(f"seeds/group  : {delay.groupby('group')['seed'].nunique().to_dict()}")

    if not reev.empty:
        gt = build_ground_truth(cfg)
        print(f"GT groups built: {len(gt)}  (example n_t={gt[next(iter(gt))].size})")
        # join-and-metric smoke on up to 3 reeval cells
        import numpy as np
        for _, r in reev.head(3).iterrows():
            m = load_refined_with_gt(r["path"], gt[r["group"]])
            arr_ok = (m["arrival_pred"] == m["true_class"]).mean()
            ref_ok = (m["refined_pred"] == m["true_class"]).mean()
            print(f"  {r['group']:>10} {r['learner']:>12} {cfg.sweep_name}={r['sweep']:<5} "
                  f"seed={r['seed']:<8} n={len(m):6d} miss_gt={m.attrs['n_missing_gt']:>3} "
                  f"arr_acc={arr_ok:.4f} ref_acc={ref_ok:.4f} d_acc={ref_ok-arr_ok:+.4f}")
    cost = load_cost(cfg, "reeval")
    print(f"reeval costStats rows: {len(cost)}  cols={list(cost.columns) if not cost.empty else []}")
