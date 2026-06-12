from __future__ import annotations

import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patheffects as patheffects
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd


LEARNERS = [
    "ARF",
    "CSMOTE",
    "HAT",
    "KNN",
    "NV",
    "OOB",
    "OzaBag",
    "RB",
    "SWT",
    "UOB",
    "VFCSMOTE_ARF",
    "VFCSMOTE_HAT",
    "VFCSMOTE_KNN",
    "VFCSMOTE_NV",
    "VFCSMOTE_SWT",
]

LEARNER_COLORS = {
    "ARF": "#1f77b4",
    "CSMOTE": "#ff7f0e",
    "HAT": "#2ca02c",
    "KNN": "#d62728",
    "NV": "#9467bd",
    "OOB": "#8c564b",
    "OzaBag": "#e377c2",
    "RB": "#6f6f6f",
    "SWT": "#bcbd22",
    "UOB": "#17becf",
    "VFCSMOTE_ARF": "#005f73",
    "VFCSMOTE_HAT": "#0a9396",
    "VFCSMOTE_KNN": "#ee9b00",
    "VFCSMOTE_NV": "#ca6702",
    "VFCSMOTE_SWT": "#9b2226",
}

LEARNER_MARKERS = {
    "ARF": "o",
    "CSMOTE": "s",
    "HAT": "^",
    "KNN": "D",
    "NV": "v",
    "OOB": "P",
    "OzaBag": "X",
    "RB": "*",
    "SWT": "h",
    "UOB": ">",
    "VFCSMOTE_ARF": "<",
    "VFCSMOTE_HAT": "p",
    "VFCSMOTE_KNN": "8",
    "VFCSMOTE_NV": "H",
    "VFCSMOTE_SWT": "d",
}

LEARNER_LINESTYLES = {
    "ARF": "-",
    "CSMOTE": "--",
    "HAT": "-",
    "KNN": "-",
    "NV": "-",
    "OOB": "--",
    "OzaBag": "-",
    "RB": "--",
    "SWT": "-",
    "UOB": "--",
    "VFCSMOTE_ARF": ":",
    "VFCSMOTE_HAT": ":",
    "VFCSMOTE_KNN": ":",
    "VFCSMOTE_NV": ":",
    "VFCSMOTE_SWT": ":",
}

METRICS = ["acc", "R0", "R1", "F1_0", "F1_1", "Gmean"]
ZERO_REPLAY_FALLBACK_LEARNERS = {"ARF", "HAT", "KNN", "NV", "OzaBag", "RB", "SWT"}

SYNTHETIC_PATTERN = re.compile(
    r"^P_y_x__cd__(?P<stream>.+?)__(?P<learner>.+?)__rho(?P<rho>[^_]+)\.parquet$"
)
REAL_PATTERN = re.compile(
    r"^(?P<dataset>.+?)__(?P<learner>.+?)__delta(?P<delta_pct>[^_]+)pct\.parquet$"
)
SYNTHETIC_REPLAY_PATTERN = re.compile(
    r"^P_y_x__cd__(?P<stream>.+?)__replayStats\.csv$"
)
REAL_REPLAY_PATTERN = re.compile(
    r"^(?P<dataset>.+?)__(?P<learner>.+?)__delta(?P<delta_pct>[^_]+)pct__replayStats\.csv$"
)
REFINED_SUFFIX = "__refined.parquet"


def setup_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 300,
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def repo_root_from_here() -> Path:
    return Path(__file__).resolve().parents[2]


def rho_token_to_float(token: str) -> float:
    return float(token.replace("p", "."))


def delta_token_to_float(token: str) -> float:
    return float(token.replace("p", "."))


def canonical_delay(value: float) -> float:
    return round(float(value), 6)


def synthetic_delay_label(value: float) -> str:
    labels = {0.25: r"$\rho$=0.25", 1.0: r"$\rho$=1.0", 2.0: r"$\rho$=2.0"}
    return labels.get(round(float(value), 2), rf"$\rho$={value:g}")


def real_delay_label(value: float) -> str:
    labels = {0.1: r"$\delta$=0.1%", 0.5: r"$\delta$=0.5%", 1.0: r"$\delta$=1.0%"}
    return labels.get(round(float(value), 2), rf"$\delta$={value:g}%")


def stream_key(stream: str) -> str:
    return stream.replace(",", "_")


def learner_order(items: list[str]) -> list[str]:
    known = [learner for learner in LEARNERS if learner in set(items)]
    extra = sorted(item for item in set(items) if item not in LEARNERS)
    return known + extra


def discover_synthetic_pairs(parquet_dir: Path) -> list[dict]:
    pairs = []
    for path in sorted(parquet_dir.glob("*.parquet")):
        if path.name.endswith(REFINED_SUFFIX):
            continue
        match = SYNTHETIC_PATTERN.match(path.name)
        if match is None:
            continue
        refined_path = path.with_name(path.stem + REFINED_SUFFIX)
        if not refined_path.exists():
            print(f"  [WARN] No refined file for {path.name}; skipping.")
            continue
        rho_token = match.group("rho")
        rho_value = canonical_delay(rho_token_to_float(rho_token))
        stream = match.group("stream")
        pairs.append(
            {
                "track": "synthetic",
                "dataset_or_stream": stream,
                "dataset_or_stream_key": stream_key(stream),
                "learner": match.group("learner"),
                "delay_key": f"rho{rho_token}",
                "delay_value_numeric": rho_value,
                "arrival_path": path,
                "refined_path": refined_path,
            }
        )
    return pairs


def discover_real_pairs(
    parquet_dir: Path,
) -> list[dict]:
    pairs = []
    for path in sorted(parquet_dir.glob("*.parquet")):
        if path.name.endswith(REFINED_SUFFIX):
            continue
        match = REAL_PATTERN.match(path.name)
        if match is None:
            continue
        dataset = match.group("dataset")
        refined_path = path.with_name(path.stem + REFINED_SUFFIX)
        if not refined_path.exists():
            print(f"  [WARN] No refined file for {path.name}; skipping.")
            continue
        delta_token = match.group("delta_pct")
        delta_value = canonical_delay(delta_token_to_float(delta_token))
        pairs.append(
            {
                "track": "real",
                "dataset_or_stream": dataset,
                "dataset_or_stream_key": dataset,
                "learner": match.group("learner"),
                "delay_key": f"delta{delta_token}pct",
                "delay_value_numeric": delta_value,
                "arrival_path": path,
                "refined_path": refined_path,
            }
        )
    return pairs


def print_grid_sanity(
    pairs: list[dict],
    *,
    track_name: str,
    entity_label: str,
    expected_entities: list[str],
    expected_delays: list[float],
    expected_count: int,
) -> None:
    entities = sorted({p["dataset_or_stream"] for p in pairs})
    learners = learner_order([p["learner"] for p in pairs])
    delays = sorted({p["delay_value_numeric"] for p in pairs})
    print(
        f"{track_name}: discovered {len(pairs)} arrival/refined pairs "
        f"({len(entities)} {entity_label}s x {len(learners)} learners x {len(delays)} delays)."
    )
    if len(pairs) == expected_count:
        print(f"{track_name}: sanity count OK ({expected_count}).")
        return

    print(f"  [WARN] Expected {expected_count} pairs, found {len(pairs)}.")
    expected = {
        (entity, learner, canonical_delay(delay))
        for entity in expected_entities
        for learner in LEARNERS
        for delay in expected_delays
    }
    observed = {
        (p["dataset_or_stream"], p["learner"], p["delay_value_numeric"])
        for p in pairs
    }
    missing = sorted(expected - observed)
    unexpected = sorted(observed - expected)
    if missing:
        print("  [WARN] Missing combinations, first 20:")
        for combo in missing[:20]:
            print(f"    {combo}")
    if unexpected:
        print("  [WARN] Unexpected combinations, first 20:")
        for combo in unexpected[:20]:
            print(f"    {combo}")


def per_class_recall(y_true: np.ndarray, y_pred: np.ndarray, cls: int) -> float:
    mask = y_true == cls
    n_class = int(mask.sum())
    if n_class == 0:
        return np.nan
    return float(((y_pred == cls) & mask).sum() / n_class)


def per_class_f1(y_true: np.ndarray, y_pred: np.ndarray, cls: int) -> float:
    tp = int(((y_pred == cls) & (y_true == cls)).sum())
    fp = int(((y_pred == cls) & (y_true != cls)).sum())
    fn = int(((y_pred != cls) & (y_true == cls)).sum())
    if tp == 0 and (fp == 0 or fn == 0):
        return np.nan
    denom = 2 * tp + fp + fn
    if denom == 0:
        return np.nan
    return float(2 * tp / denom)


def gmean(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    r0 = per_class_recall(y_true, y_pred, 0)
    r1 = per_class_recall(y_true, y_pred, 1)
    if np.isnan(r0) or np.isnan(r1):
        return np.nan
    return float(math.sqrt(max(r0, 0.0) * max(r1, 0.0)))


def all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    if len(y_true) == 0:
        return {metric: np.nan for metric in METRICS}
    return {
        "acc": float((y_pred == y_true).mean()),
        "R0": per_class_recall(y_true, y_pred, 0),
        "R1": per_class_recall(y_true, y_pred, 1),
        "F1_0": per_class_f1(y_true, y_pred, 0),
        "F1_1": per_class_f1(y_true, y_pred, 1),
        "Gmean": gmean(y_true, y_pred),
    }


def load_and_dedupe(
    arrival_path: Path,
    refined_path: Path,
    *,
    restrict_refined_to_arrival_support: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    arr = pd.read_parquet(arrival_path)
    ref = pd.read_parquet(refined_path)

    if arr["t_arrival"].duplicated().any():
        raise ValueError(f"t_arrival not unique in {arrival_path}")

    ref = (
        ref.sort_values(["instance_id", "t_refinement"])
        .groupby("instance_id", as_index=False)
        .last()
    )

    if restrict_refined_to_arrival_support:
        arrival_t = set(arr["t_arrival"].astype("int64"))
        ref_t = ref["t_arrival"].astype("int64")
        keep = ref_t.isin(arrival_t)
        if not keep.all():
            dropped = int((~keep).sum())
            print(
                f"  [INFO] {arrival_path.name}: dropped {dropped} refined rows "
                "outside arrival support before joining."
            )
            ref = ref[keep].copy()

    merged = ref.merge(arr[["t_arrival", "true_class"]], on="t_arrival", how="left")
    if merged["true_class"].isna().any():
        missing = int(merged["true_class"].isna().sum())
        print(f"  [WARN] {missing} refined instances unmatched in {arrival_path.name}; dropping.")
        merged = merged.dropna(subset=["true_class"])

    for column in ("true_class", "arrival_pred", "refined_pred"):
        merged[column] = merged[column].astype("int64")

    return arr, merged


def cell_metrics(merged: pd.DataFrame, n_total_arrival: int) -> dict[str, float]:
    y_true = merged["true_class"].to_numpy()
    y_arrival = merged["arrival_pred"].to_numpy()
    y_refined = merged["refined_pred"].to_numpy()

    arrival_metrics = all_metrics(y_true, y_arrival)
    refined_metrics = all_metrics(y_true, y_refined)

    out: dict[str, float] = {
        "n_total": int(n_total_arrival),
        "n_refined": int(len(merged)),
    }
    for metric in METRICS:
        arrival_value = arrival_metrics[metric]
        refined_value = refined_metrics[metric]
        out[f"arrival_{metric}"] = arrival_value
        out[f"refined_{metric}"] = refined_value
        if np.isnan(arrival_value) or np.isnan(refined_value):
            out[f"delta_{metric}"] = np.nan
        else:
            out[f"delta_{metric}"] = refined_value - arrival_value
    return out


def compute_metrics_for_pairs(
    pairs: list[dict],
    *,
    restrict_refined_to_arrival_support: bool = False,
) -> pd.DataFrame:
    rows = []
    for idx, pair in enumerate(pairs, start=1):
        arr, merged = load_and_dedupe(
            pair["arrival_path"],
            pair["refined_path"],
            restrict_refined_to_arrival_support=restrict_refined_to_arrival_support,
        )
        row = {
            "track": pair["track"],
            "dataset_or_stream": pair["dataset_or_stream"],
            "dataset_or_stream_key": pair["dataset_or_stream_key"],
            "learner": pair["learner"],
            "delay_key": pair["delay_key"],
            "delay_value_numeric": pair["delay_value_numeric"],
        }
        row.update(cell_metrics(merged, len(arr)))
        rows.append(row)
        if idx % 25 == 0 or idx == len(pairs):
            print(f"  computed metrics for {idx}/{len(pairs)} cells")
    return pd.DataFrame(rows)


def _real_delta_from_csv_value(value: float) -> float:
    value = float(value)
    if 0 < abs(value) <= 0.1:
        return canonical_delay(value * 100.0)
    return canonical_delay(value)


def load_synthetic_replay_stats(replay_dir: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(replay_dir.glob("*.csv")):
        match = SYNTHETIC_REPLAY_PATTERN.match(path.name)
        if match is None:
            continue
        stream = match.group("stream")
        data = pd.read_csv(path)
        required = {"learner", "rho", "n_replayed"}
        if not required.issubset(data.columns):
            print(f"  [WARN] Replay stats missing columns in {path.name}; skipping.")
            continue
        for _, row in data.iterrows():
            rows.append(
                {
                    "track": "synthetic",
                    "dataset_or_stream_key": stream_key(stream),
                    "learner": str(row["learner"]),
                    "delay_value_numeric": canonical_delay(float(row["rho"])),
                    "n_replayed": float(row["n_replayed"]),
                }
            )
    return _collapse_replay_rows(rows)


def load_real_replay_stats(
    replay_dir: Path,
) -> pd.DataFrame:
    rows = []
    for path in sorted(replay_dir.glob("*.csv")):
        match = REAL_REPLAY_PATTERN.match(path.name)
        if match is not None:
            dataset = match.group("dataset")
            file_learner = match.group("learner")
            file_delta = canonical_delay(delta_token_to_float(match.group("delta_pct")))
        else:
            dataset = None
            file_learner = None
            file_delta = None

        data = pd.read_csv(path)
        if "n_replayed" not in data.columns:
            print(f"  [WARN] Replay stats missing n_replayed in {path.name}; skipping.")
            continue

        for _, row in data.iterrows():
            learner = file_learner if file_learner is not None else str(row.get("learner", ""))
            if file_delta is not None:
                delta = file_delta
            elif "delta_pct" in data.columns:
                delta = _real_delta_from_csv_value(float(row["delta_pct"]))
            else:
                print(f"  [WARN] Cannot infer delay for replay stats {path.name}; skipping row.")
                continue
            if dataset is None:
                print(f"  [WARN] Cannot infer dataset for replay stats {path.name}; skipping row.")
                continue
            rows.append(
                {
                    "track": "real",
                    "dataset_or_stream_key": dataset,
                    "learner": learner,
                    "delay_value_numeric": delta,
                    "n_replayed": float(row["n_replayed"]),
                }
            )
    return _collapse_replay_rows(rows)


def _collapse_replay_rows(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(
            columns=[
                "track",
                "dataset_or_stream_key",
                "learner",
                "delay_value_numeric",
                "n_replayed",
            ]
        )
    data = pd.DataFrame(rows)
    return (
        data.groupby(
            ["track", "dataset_or_stream_key", "learner", "delay_value_numeric"],
            as_index=False,
        )["n_replayed"]
        .mean()
    )


def attach_replay_stats(metrics: pd.DataFrame, replay: pd.DataFrame) -> pd.DataFrame:
    data = metrics.copy()
    if replay.empty:
        data["n_replayed"] = np.nan
        print("  [WARN] No replay stats loaded; Pareto plot will be unavailable.")
        return data
    data = data.merge(
        replay,
        how="left",
        on=["track", "dataset_or_stream_key", "learner", "delay_value_numeric"],
    )
    fallback_mask = data["n_replayed"].isna() & data["learner"].isin(
        ZERO_REPLAY_FALLBACK_LEARNERS
    )
    if fallback_mask.any():
        print(
            "  [INFO] Filled missing replay stats with 0 for "
            f"{int(fallback_mask.sum())} bare-learner cells."
        )
        data.loc[fallback_mask, "n_replayed"] = 0.0
    missing = int(data["n_replayed"].isna().sum())
    if missing:
        print(f"  [WARN] Missing replay stats for {missing}/{len(data)} metric cells.")
    return data


def required_csv_columns() -> list[str]:
    columns = [
        "track",
        "dataset_or_stream",
        "learner",
        "delay_key",
        "delay_value_numeric",
        "n_total",
        "n_refined",
    ]
    for metric in METRICS:
        columns.extend([f"arrival_{metric}", f"refined_{metric}", f"delta_{metric}"])
    columns.append("n_replayed")
    return columns


def write_metrics_csv(metrics: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = metrics.copy()
    learner_rank = {learner: rank for rank, learner in enumerate(LEARNERS)}
    data["_learner_rank"] = data["learner"].map(learner_rank).fillna(len(LEARNERS))
    data = data.sort_values(
        ["dataset_or_stream", "_learner_rank", "learner", "delay_value_numeric"]
    )
    data[required_csv_columns()].to_csv(path, index=False)
    print(f"Wrote metrics CSV: {path}")


def aggregate_for_plot(metrics: pd.DataFrame, value_columns: list[str]) -> pd.DataFrame:
    return (
        metrics.groupby(["learner", "delay_key", "delay_value_numeric"], as_index=False)[
            value_columns
        ]
        .mean(numeric_only=True)
        .sort_values(["delay_value_numeric", "learner"])
    )


def save_figure(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("pdf", "png"):
        path = out_dir / f"{stem}.{suffix}"
        fig.savefig(path, bbox_inches="tight", dpi=300)
        print(f"  saved {path}")
    plt.close(fig)


def add_title(ax: plt.Axes, title: str, subtitle: str) -> None:
    ax.set_title(f"{title}\n{subtitle}", loc="left", pad=12)


def delay_values(metrics: pd.DataFrame) -> list[float]:
    return sorted(metrics["delay_value_numeric"].dropna().unique().tolist())


def plot_delay_effect_line(
    metrics: pd.DataFrame,
    *,
    metric: str,
    y_label: str,
    title: str,
    subtitle: str,
    out_dir: Path,
    stem: str,
    delay_labeler,
) -> None:
    value_column = f"refined_{metric}"
    aggregated = aggregate_for_plot(metrics, [value_column])
    delays = delay_values(metrics)
    learners = learner_order(aggregated["learner"].tolist())

    fig, ax = plt.subplots(figsize=(10.8, 6.2), constrained_layout=True)
    x_positions = np.arange(len(delays))

    for learner in learners:
        subset = aggregated[aggregated["learner"] == learner].set_index("delay_value_numeric")
        y_values = [subset[value_column].get(delay, np.nan) for delay in delays]
        ax.plot(
            x_positions,
            y_values,
            label=learner,
            color=LEARNER_COLORS.get(learner, "#333333"),
            marker=LEARNER_MARKERS.get(learner, "o"),
            linestyle=LEARNER_LINESTYLES.get(learner, "-"),
            linewidth=1.9,
            markersize=5.2,
        )

    ax.set_xticks(x_positions)
    ax.set_xticklabels([delay_labeler(delay) for delay in delays])
    ax.set_xlabel("Delay setting")
    ax.set_ylabel(y_label)
    ax.set_ylim(0.0, 1.02)
    add_title(ax, title, subtitle)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, ncol=1)
    save_figure(fig, out_dir, stem)


def plot_arrival_vs_refined_gmean(
    metrics: pd.DataFrame,
    *,
    title: str,
    subtitle: str,
    out_dir: Path,
    stem: str,
    delay_labeler,
) -> None:
    aggregated = aggregate_for_plot(metrics, ["arrival_Gmean", "refined_Gmean"])
    delays = delay_values(metrics)
    learners = learner_order(aggregated["learner"].tolist())
    y_positions = np.arange(len(learners))
    bar_height = 0.34
    colors = [LEARNER_COLORS.get(learner, "#333333") for learner in learners]

    fig, axes = plt.subplots(1, len(delays), figsize=(17.2, 8.1), sharex=True)
    if len(delays) == 1:
        axes = [axes]

    for ax, delay in zip(axes, delays):
        subset = aggregated[aggregated["delay_value_numeric"] == delay].set_index("learner")
        arrival = [subset["arrival_Gmean"].get(learner, np.nan) for learner in learners]
        refined = [subset["refined_Gmean"].get(learner, np.nan) for learner in learners]
        ax.barh(
            y_positions - bar_height / 2,
            arrival,
            height=bar_height,
            color=colors,
            alpha=0.28,
            edgecolor="none",
        )
        ax.barh(
            y_positions + bar_height / 2,
            refined,
            height=bar_height,
            color=colors,
            alpha=0.95,
            edgecolor="white",
            linewidth=0.4,
        )
        ax.set_title(delay_labeler(delay), fontsize=11, pad=8)
        ax.set_xlim(0.0, 1.02)
        ax.set_yticks(y_positions)
        ax.set_yticklabels(learners)
        ax.invert_yaxis()
        ax.set_xlabel("G-mean")

    axes[0].set_ylabel("Learner")
    fig.suptitle(title, x=0.02, ha="left", fontsize=14, y=0.985)
    fig.text(0.02, 0.945, subtitle, ha="left", va="top", fontsize=10)
    handles = [
        Patch(facecolor="#555555", alpha=0.28, edgecolor="none", label="Arrival prediction"),
        Patch(facecolor="#555555", alpha=0.95, edgecolor="none", label="Refined prediction"),
    ]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.985, 0.985), frameon=False)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.91), w_pad=2.4)
    save_figure(fig, out_dir, stem)


def plot_heatmap_refined_gmean(
    metrics: pd.DataFrame,
    *,
    title: str,
    subtitle: str,
    out_dir: Path,
    stem: str,
    delay_labeler,
) -> None:
    aggregated = aggregate_for_plot(metrics, ["refined_Gmean"])
    delays = delay_values(metrics)
    learners = learner_order(aggregated["learner"].tolist())
    matrix = np.full((len(learners), len(delays)), np.nan)
    indexed = aggregated.set_index(["learner", "delay_value_numeric"])
    for i, learner in enumerate(learners):
        for j, delay in enumerate(delays):
            if (learner, delay) in indexed.index:
                matrix[i, j] = indexed.loc[(learner, delay), "refined_Gmean"]

    fig, ax = plt.subplots(figsize=(7.4, 7.9), constrained_layout=True)
    image = ax.imshow(matrix, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(delays)))
    ax.set_xticklabels([delay_labeler(delay) for delay in delays])
    ax.set_yticks(np.arange(len(learners)))
    ax.set_yticklabels(learners)
    ax.set_xlabel("Delay setting")
    ax.set_ylabel("Learner")
    add_title(ax, title, subtitle)

    for i in range(len(learners)):
        for j in range(len(delays)):
            value = matrix[i, j]
            text = "NA" if np.isnan(value) else f"{value:.3f}"
            color = "white" if not np.isnan(value) and value < 0.45 else "black"
            ax.text(j, i, text, ha="center", va="center", fontsize=8.3, color=color)

    cbar = fig.colorbar(image, ax=ax, shrink=0.86, pad=0.02)
    cbar.set_label("Mean refined G-mean")
    save_figure(fig, out_dir, stem)


def _pareto_flags(data: pd.DataFrame) -> list[bool]:
    flags = []
    points = data[["n_replayed", "refined_Gmean"]].to_numpy(dtype=float)
    for i, (x_i, y_i) in enumerate(points):
        dominated = False
        for j, (x_j, y_j) in enumerate(points):
            if i == j:
                continue
            if (x_j <= x_i and y_j >= y_i) and (x_j < x_i or y_j > y_i):
                dominated = True
                break
        flags.append(not dominated)
    return flags


def _format_overhead_tick(value: float, _position: int) -> str:
    if value < 0:
        return ""
    if value == 0:
        return "0"
    if value >= 1_000_000:
        return f"{value / 1_000_000:g}M"
    if value >= 1_000:
        return f"{value / 1_000:g}k"
    return f"{value:g}"


def _annotate_points(ax: plt.Axes, data: pd.DataFrame) -> None:
    if data.empty:
        return

    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    ax_bbox = ax.bbox
    occupied_bboxes = []
    point_padding = 11.0

    learner_offsets = {
        "ARF": (24, 20),
        "HAT": (24, -20),
        "KNN": (-24, 20),
        "NV": (-24, -20),
        "OzaBag": (28, 0),
        "RB": (-28, 0),
        "SWT": (0, 26),
        "CSMOTE": (0, -26),
        "OOB": (30, 12),
        "UOB": (-30, 12),
        "VFCSMOTE_ARF": (30, -12),
        "VFCSMOTE_HAT": (-34, -26),
        "VFCSMOTE_KNN": (20, 26),
        "VFCSMOTE_NV": (-20, 26),
        "VFCSMOTE_SWT": (0, 30),
    }
    fallback_offsets = [
        (24, 20),
        (24, -20),
        (-24, 20),
        (-24, -20),
        (32, 0),
        (-32, 0),
        (0, 28),
        (0, -28),
        (38, 16),
        (-38, 16),
        (38, -16),
        (-38, -16),
        (52, 10),
        (-52, 10),
        (52, -10),
        (-52, -10),
        (66, 0),
        (-66, 0),
        (0, 42),
        (0, -42),
        (76, 14),
        (-76, 14),
        (76, -14),
        (-76, -14),
    ]

    max_x = float(data["n_replayed"].max()) if not data.empty else 0.0
    left_edge_cutoff = max(1_000.0, max_x * 0.02)
    right_edge_cutoff = max_x * 0.70

    ordered = data.sort_values(
        ["pareto", "refined_Gmean", "n_replayed", "learner"],
        ascending=[False, False, True, True],
    ).reset_index(drop=True)

    for idx, (_, row) in enumerate(ordered.iterrows()):
        point_x = float(row["n_replayed"])
        point_y = float(row["refined_Gmean"])
        learner = str(row["learner"])
        point_display = ax.transData.transform((point_x, point_y))

        if learner in learner_offsets:
            preferred = [learner_offsets[learner]]
        else:
            preferred = []

        if point_x <= left_edge_cutoff:
            directional = [
                (28, 20),
                (28, -20),
                (38, 0),
                (38, 20),
                (38, -20),
            ]
        elif point_x >= right_edge_cutoff:
            directional = [
                (-28, 20),
                (-28, -20),
                (-38, 0),
                (-38, 20),
                (-38, -20),
            ]
        else:
            directional = [
                (28, 20),
                (-28, 20),
                (28, -20),
                (-28, -20),
                (0, 28),
                (0, -28),
            ]

        candidates = preferred + directional + fallback_offsets
        rotation = idx % len(candidates)
        candidates = candidates[rotation:] + candidates[:rotation]

        placed_annotation = None
        for dx, dy in candidates:
            curvature = 0.18 if dx == 0 else (0.12 if dx * dy >= 0 else -0.12)
            line_color = LEARNER_COLORS.get(learner, "#666666")
            annotation = ax.annotate(
                learner,
                (point_x, point_y),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.2,
                color="#202020",
                ha="left" if dx >= 0 else "right",
                va="bottom" if dy >= 0 else "top",
                zorder=10,
                path_effects=[patheffects.withStroke(linewidth=2.6, foreground="white")],
                arrowprops={
                    "arrowstyle": "-",
                    "color": line_color,
                    "alpha": 0.80,
                    "lw": 0.8,
                    "shrinkA": 0,
                    "shrinkB": 2,
                    "connectionstyle": f"arc3,rad={curvature}",
                },
            )
            bbox = annotation.get_window_extent(renderer=renderer).expanded(1.04, 1.18)
            point_overlap = (
                bbox.x0 - point_padding <= point_display[0] <= bbox.x1 + point_padding
                and bbox.y0 - point_padding <= point_display[1] <= bbox.y1 + point_padding
            )
            within_axes = (
                bbox.x0 >= ax_bbox.x0 + 4
                and bbox.x1 <= ax_bbox.x1 - 4
                and bbox.y0 >= ax_bbox.y0 + 4
                and bbox.y1 <= ax_bbox.y1 - 4
            )
            overlaps_existing = any(bbox.overlaps(existing) for existing in occupied_bboxes)
            if within_axes and not overlaps_existing and not point_overlap:
                occupied_bboxes.append(bbox)
                placed_annotation = annotation
                break
            annotation.remove()

        if placed_annotation is None:
            for dx, dy in candidates:
                curvature = 0.18 if dx == 0 else (0.12 if dx * dy >= 0 else -0.12)
                line_color = LEARNER_COLORS.get(learner, "#666666")
                annotation = ax.annotate(
                    learner,
                    (point_x, point_y),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    fontsize=7.2,
                    color="#202020",
                    ha="left" if dx >= 0 else "right",
                    va="bottom" if dy >= 0 else "top",
                    zorder=10,
                    path_effects=[patheffects.withStroke(linewidth=2.6, foreground="white")],
                    arrowprops={
                        "arrowstyle": "-",
                        "color": line_color,
                        "alpha": 0.80,
                        "lw": 0.8,
                        "shrinkA": 0,
                        "shrinkB": 2,
                        "connectionstyle": f"arc3,rad={curvature}",
                    },
                )
                bbox = annotation.get_window_extent(renderer=renderer).expanded(1.04, 1.18)
                point_overlap = (
                    bbox.x0 - point_padding <= point_display[0] <= bbox.x1 + point_padding
                    and bbox.y0 - point_padding <= point_display[1] <= bbox.y1 + point_padding
                )
                if not point_overlap:
                    occupied_bboxes.append(bbox)
                    placed_annotation = annotation
                    break
                annotation.remove()

        if placed_annotation is None:
            dx, dy = candidates[0]
            line_color = LEARNER_COLORS.get(learner, "#666666")
            annotation = ax.annotate(
                learner,
                (point_x, point_y),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.2,
                color="#202020",
                ha="left" if dx >= 0 else "right",
                va="bottom" if dy >= 0 else "top",
                zorder=10,
                path_effects=[patheffects.withStroke(linewidth=2.6, foreground="white")],
                arrowprops={
                    "arrowstyle": "-",
                    "color": line_color,
                    "alpha": 0.80,
                    "lw": 0.8,
                    "shrinkA": 0,
                    "shrinkB": 2,
                    "connectionstyle": f"arc3,rad={0.12 if dx == 0 else (0.08 if dx * dy >= 0 else -0.08)}",
                },
            )
            occupied_bboxes.append(annotation.get_window_extent(renderer=renderer).expanded(1.04, 1.18))


def plot_pareto_overhead_vs_refined_gmean(
    metrics: pd.DataFrame,
    *,
    title: str,
    subtitle: str,
    out_dir: Path,
    stem: str,
    delay_labeler,
) -> bool:
    if "n_replayed" not in metrics.columns or metrics["n_replayed"].notna().sum() == 0:
        print("  [WARN] Pareto plot skipped because no replay stats matched the metrics.")
        return False

    aggregated = aggregate_for_plot(metrics, ["n_replayed", "refined_Gmean"])
    aggregated = aggregated.dropna(subset=["n_replayed", "refined_Gmean"])
    if aggregated.empty:
        print("  [WARN] Pareto plot skipped because replay/refined metrics are empty after filtering.")
        return False

    delays = delay_values(aggregated)
    fig, axes = plt.subplots(1, len(delays), figsize=(18.2, 7.0), sharey=True)
    if len(delays) == 1:
        axes = [axes]

    y_min = float(aggregated["refined_Gmean"].min())
    y_max = float(aggregated["refined_Gmean"].max())
    y_low = max(0.0, y_min - 0.09)
    y_high = min(1.0, y_max + 0.09)
    if y_high - y_low < 0.30:
        center = (y_high + y_low) / 2
        y_low = max(0.0, center - 0.15)
        y_high = min(1.0, center + 0.15)

    for ax, delay in zip(axes, delays):
        subset = aggregated[aggregated["delay_value_numeric"] == delay].copy()
        subset["_learner_rank"] = subset["learner"].map(
            {learner: rank for rank, learner in enumerate(LEARNERS)}
        ).fillna(len(LEARNERS))
        subset = subset.sort_values(["_learner_rank", "learner"])
        subset["pareto"] = _pareto_flags(subset)

        max_x = float(subset["n_replayed"].max())
        if max_x > 0:
            ax.set_xscale("symlog", linthresh=max(1.0, max_x * 0.001))
            ax.xaxis.set_major_formatter(FuncFormatter(_format_overhead_tick))
        ax.set_ylim(y_low, y_high)

        for _, row in subset.iterrows():
            learner = row["learner"]
            ax.scatter(
                row["n_replayed"],
                row["refined_Gmean"],
                s=95 if row["pareto"] else 58,
                color=LEARNER_COLORS.get(learner, "#333333"),
                marker=LEARNER_MARKERS.get(learner, "o"),
                edgecolor="black" if row["pareto"] else "white",
                linewidth=1.25 if row["pareto"] else 0.45,
                zorder=3 if row["pareto"] else 2,
            )
        if max_x > 0:
            ax.set_xlim(0, max_x * 1.55)
        else:
            ax.set_xlim(0, 1)
        ax.margins(y=0.08)
        _annotate_points(ax, subset)
        ax.set_title(delay_labeler(delay), fontsize=11, pad=8)
        ax.set_xlabel("Mean n_replayed overhead")

    axes[0].set_ylabel("Mean refined G-mean")
    fig.suptitle(title, x=0.02, ha="left", fontsize=14, y=0.985)
    fig.text(0.02, 0.945, subtitle, ha="left", va="top", fontsize=10)
    handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markerfacecolor="#888888",
            markeredgecolor="black",
            markersize=8,
            label="Pareto-optimal",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markerfacecolor="#888888",
            markeredgecolor="white",
            markersize=7,
            label="Other",
        ),
    ]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.985, 0.985), frameon=False)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.91), w_pad=2.6)
    save_figure(fig, out_dir, stem)
    return True


def section_pareto_overhead_vs_refined_gmean(
    metrics: pd.DataFrame,
    *,
    title: str,
    subtitle: str,
    delay_labeler,
) -> str:
    lines = ["", "=" * 100, title, "=" * 100, subtitle]
    if "n_replayed" not in metrics.columns or metrics["n_replayed"].notna().sum() == 0:
        lines.append("  [WARN] Pareto flags skipped because no replay stats matched the metrics.")
        return "\n".join(lines)

    aggregated = aggregate_for_plot(metrics, ["n_replayed", "refined_Gmean"])
    aggregated = aggregated.dropna(subset=["n_replayed", "refined_Gmean"])
    if aggregated.empty:
        lines.append("  [WARN] Pareto flags skipped because replay/refined metrics are empty after filtering.")
        return "\n".join(lines)

    delays = delay_values(aggregated)
    learner_rank = {learner: rank for rank, learner in enumerate(LEARNERS)}
    lines.append("  Dominance rule: a cell is Pareto-optimal if no other learner at the same delay has")
    lines.append("  both lower or equal n_replayed and higher or equal refined G-mean, with at least one strict.")

    for delay in delays:
        subset = aggregated[aggregated["delay_value_numeric"] == delay].copy()
        subset["_learner_rank"] = subset["learner"].map(learner_rank).fillna(len(LEARNERS))
        subset = subset.sort_values(["_learner_rank", "learner"])
        subset["pareto"] = _pareto_flags(subset)

        pareto_count = int(subset["pareto"].sum())
        total_count = int(len(subset))
        lines.append("")
        lines.append(f"  {delay_labeler(delay)}  (Pareto-optimal: {pareto_count}/{total_count})")
        lines.append(f"    {'Learner':16s} {'n_replayed':>12s} {'refined_Gmean':>15s} {'Pareto':>7s}")
        lines.append(f"    {'-' * 16:16s} {'-' * 12:>12s} {'-' * 15:>15s} {'-' * 7:>7s}")
        for _, row in subset.iterrows():
            pareto_flag = "Y" if bool(row["pareto"]) else "N"
            lines.append(
                f"    {row['learner']:16s} {float(row['n_replayed']):12.1f} {float(row['refined_Gmean']):15.3f} {pareto_flag:>7s}"
            )

    return "\n".join(lines)
