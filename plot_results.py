from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


COLORS = {
    "sample": "#3B82F6",      # Blue
    "learn": "#EF4444",       # Coral Red
    "synch": "#F59E0B",       # Amber
    "overhead": "#94A3B8",    # Slate Gray
    "global": "#1E3A8A",      # Deep Navy
    "ideal": "#64748B",       # Muted Gray
    "amdahl": "#8B5CF6",      # Purple
    "cpu": "#10B981",         # Emerald Green
    "ram": "#7C3AED",         # Violet
}


def setup_matplotlib_style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlepad": 12,
        "axes.labelsize": 11,
        "axes.labelweight": "medium",
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9.5,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#E2E8F0",
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
    })


def save_figure(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Saved] {out_path}")


def load_experiment_data(exp_dir: Path, include_batch_in_label: bool = False):
    csv_files = sorted(exp_dir.glob("*node*.csv"))
    if not csv_files:
        return pd.DataFrame(), []

    summary_rows = []
    raw_runs = []

    for csv_path in csv_files:
        df = pd.read_csv(csv_path)
        nodes = int(df["num_nodes"].iloc[0])
        workers = int(df["num_workers"].iloc[0])
        batch_size = int(df["batch_size"].iloc[0]) if "batch_size" in df.columns else 4000

        sample_s = float(df["sample_time_s"].mean())
        learn_s = float(df["learn_time_s"].mean())
        synch_s = float(df["synch_time_s"].fillna(0.0).mean()) if "synch_time_s" in df.columns else 0.0
        iter_s = float(df["iter_time_s"].mean())
        overhead_s = max(0.0, iter_s - (sample_s + learn_s + synch_s))

        # Compute accurate end-to-end throughput over the whole run
        total_steps = float(df["total_steps"].iloc[-1])
        total_elapsed = float(df["elapsed_time_s"].iloc[-1])
        global_tput = total_steps / total_elapsed if total_elapsed > 0 else float(df["throughput_steps_per_s"].iloc[-1])
        sample_tput = float(df["sampling_throughput_sps"].mean()) if "sampling_throughput_sps" in df.columns else (batch_size / sample_s)

        node_str = "1 node" if nodes == 1 else f"{nodes} nodes"
        label = f"{node_str}\n({workers}w, B={batch_size // 1000}k)" if include_batch_in_label else f"{node_str}\n({workers} workers)"
        short_label = f"{nodes}n / {workers}w"

        summary_rows.append({
            "label": label,
            "short_label": short_label,
            "nodes": nodes,
            "workers": workers,
            "batch_size": batch_size,
            "sample_s": sample_s,
            "learn_s": learn_s,
            "synch_s": synch_s,
            "overhead_s": overhead_s,
            "iter_s": iter_s,
            "global_tput": global_tput,
            "sample_tput": sample_tput,
            "cpu": float(df["cpu_util_percent"].mean()) if "cpu_util_percent" in df.columns else np.nan,
            "ram": float(df["ram_util_percent"].mean()) if "ram_util_percent" in df.columns else np.nan,
        })
        raw_runs.append((short_label, nodes, workers, df))

    summary_df = pd.DataFrame(summary_rows).sort_values(["nodes", "workers", "batch_size"]).reset_index(drop=True)
    raw_runs.sort(key=lambda item: (item[1], item[2]))
    return summary_df, raw_runs


def plot_stacked_time_breakdown(df: pd.DataFrame, title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(len(df))
    width = 0.52

    b_sample = ax.bar(x, df["sample_s"], width, label="Sampling (EnvRunners)", color=COLORS["sample"])
    b_learn = ax.bar(x, df["learn_s"], width, bottom=df["sample_s"], label="Learning (Centralized PPO)", color=COLORS["learn"])
    bottom_synch = df["sample_s"] + df["learn_s"]
    b_synch = ax.bar(x, df["synch_s"], width, bottom=bottom_synch, label="Weight Synchronization", color=COLORS["synch"])
    bottom_ovh = bottom_synch + df["synch_s"]
    ax.bar(x, df["overhead_s"], width, bottom=bottom_ovh, label="Ray / Serialization Overhead", color=COLORS["overhead"])

    totals = bottom_ovh + df["overhead_s"]
    max_y = totals.max()
    ax.set_ylim(0, max_y * 1.32)

    for idx, total in enumerate(totals):
        ax.text(idx, total + max_y * 0.02, f"{total:.2f}s", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#1E293B")
        # Annotate sampling vs learning duration inside bars when tall enough
        if df["sample_s"].iloc[idx] > max_y * 0.09:
            ax.text(idx, df["sample_s"].iloc[idx] / 2, f"{df['sample_s'].iloc[idx]:.2f}s", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        if df["learn_s"].iloc[idx] > max_y * 0.09:
            ax.text(idx, df["sample_s"].iloc[idx] + df["learn_s"].iloc[idx] / 2, f"{df['learn_s'].iloc[idx]:.2f}s", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(df["label"])
    ax.set_ylabel("Mean Iteration Time (seconds)")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right")

    save_figure(fig, out_path)


def plot_throughput_comparison(df: pd.DataFrame, title: str, out_path: Path, show_retention: bool = False) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(len(df))
    width = 0.36

    bars_sample = ax.bar(x - width / 2, df["sample_tput"], width, label="Sampling Throughput (EnvRunners)", color=COLORS["sample"])
    bars_global = ax.bar(x + width / 2, df["global_tput"], width, label="End-to-End Training Throughput", color=COLORS["global"])

    max_y = max(df["sample_tput"].max(), df["global_tput"].max())
    ax.set_ylim(0, max_y * 1.20)

    base_global = df["global_tput"].iloc[0]
    for idx, bar in enumerate(bars_sample):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + max_y * 0.015, f"{h:,.0f}", ha="center", va="bottom", fontsize=8.5, color="#1D4ED8", fontweight="bold")

    for idx, bar in enumerate(bars_global):
        h = bar.get_height()
        label_txt = f"{h:,.0f}"
        if show_retention:
            pct = (h / base_global) * 100.0
            label_txt += f"\n({pct:.0f}%)"
        ax.text(bar.get_x() + bar.get_width() / 2, h + max_y * 0.015, label_txt, ha="center", va="bottom", fontsize=8.5, color="#1E3A8A", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(df["label"])
    ax.set_ylabel("Throughput (steps / second)")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left")

    save_figure(fig, out_path)


def plot_resource_utilization(df: pd.DataFrame, title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.2))
    x = np.arange(len(df))

    ax.plot(x, df["cpu"], "o-", linewidth=2.3, markersize=7, label="Mean CPU Utilization (%)", color=COLORS["cpu"])
    ax.plot(x, df["ram"], "s--", linewidth=2.3, markersize=7, label="Mean RAM Utilization (%)", color=COLORS["ram"])

    for idx in range(len(df)):
        ax.annotate(f"{df['cpu'].iloc[idx]:.1f}%", (x[idx], df["cpu"].iloc[idx]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold", color="#065F46")
        ax.annotate(f"{df['ram'].iloc[idx]:.1f}%", (x[idx], df["ram"].iloc[idx]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold", color="#5B21B6")

    max_y = max(df["cpu"].max(), df["ram"].max())
    ax.set_ylim(0, min(105, max_y * 1.25))
    ax.set_xticks(x)
    ax.set_xticklabels(df["label"])
    ax.set_ylabel("Cluster Resource Utilization (%)")
    ax.set_title(title)
    ax.grid(True, alpha=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left")

    save_figure(fig, out_path)


def generate_strong_scaling_plots(exp_dir: Path, out_dir: Path) -> None:
    df, raw_runs = load_experiment_data(exp_dir, include_batch_in_label=False)
    if df.empty:
        return

    print("\n=== Strong Scaling Summary ===")
    print(df[["short_label", "sample_s", "learn_s", "synch_s", "iter_s", "sample_tput", "global_tput"]].to_string(index=False))

    plot_stacked_time_breakdown(
        df,
        "Strong Scaling: Iteration Time Breakdown (Amdahl's Law)",
        out_dir / "01_iteration_time_breakdown.png",
    )
    plot_throughput_comparison(
        df,
        "Strong Scaling: Sampling vs. End-to-End Training Throughput",
        out_dir / "02_throughput_comparison.png",
    )

    # Speedup + Amdahl's Law theoretical ceiling
    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(len(df))
    base_workers = df["workers"].iloc[0]
    worker_ratios = df["workers"] / base_workers

    speedup_sample = df["sample_s"].iloc[0] / df["sample_s"]
    speedup_global = df["iter_s"].iloc[0] / df["iter_s"]

    # Parallelizable fraction p estimated from baseline (1n / 1w)
    p_fraction = df["sample_s"].iloc[0] / df["iter_s"].iloc[0]
    amdahl_theoretical = 1.0 / ((1.0 - p_fraction) + (p_fraction / worker_ratios))

    ax.plot(x, speedup_sample, "o-", linewidth=2.3, markersize=7, label="Measured Sampling Speedup (EnvRunners)", color=COLORS["sample"])
    ax.plot(x, speedup_global, "s-", linewidth=2.3, markersize=7, label="Measured End-to-End Speedup (Full Iteration)", color=COLORS["global"])
    ax.plot(x, amdahl_theoretical, "^--", linewidth=2.0, markersize=7, label=f"Theoretical Amdahl Limit (p = {p_fraction:.0%} parallel)", color=COLORS["amdahl"])

    for idx in range(len(df)):
        ax.annotate(f"{speedup_sample.iloc[idx]:.1f}x", (x[idx], speedup_sample.iloc[idx]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold", color="#1D4ED8")
        ax.annotate(f"{speedup_global.iloc[idx]:.2f}x", (x[idx], speedup_global.iloc[idx]), textcoords="offset points", xytext=(0, -14), ha="center", fontsize=8.5, fontweight="bold", color="#1E3A8A")

    ax.set_ylim(0, speedup_sample.max() * 1.18)
    ax.set_xticks(x)
    ax.set_xticklabels(df["label"])
    ax.set_ylabel("Speedup Relative to Baseline (T_base / T_config)")
    ax.set_title("Strong Scaling: Measured Speedup vs. Amdahl's Law Limit")
    ax.grid(True, alpha=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left")
    save_figure(fig, out_dir / "03_speedup_amdahl.png")

    plot_resource_utilization(
        df,
        "Strong Scaling: Cluster CPU and RAM Utilization",
        out_dir / "04_resource_utilization.png",
    )

    # Reward convergence curve
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for short_label, _, _, run_df in raw_runs:
        if "mean_reward" in run_df.columns and not run_df["mean_reward"].isna().all():
            smoothed = run_df["mean_reward"].rolling(window=3, min_periods=1).mean()
            ax.plot(run_df["total_steps"] / 1e3, smoothed, linewidth=2.0, label=short_label)
    ax.set_xlabel("Environment Steps (thousands)")
    ax.set_ylabel("Mean Episode Return (BipedalWalker-v3)")
    ax.set_title("Strong Scaling: Policy Reward Convergence Across Configurations")
    ax.grid(True, alpha=0.6)
    ax.set_axisbelow(True)
    ax.legend(title="Configuration", loc="upper left")
    save_figure(fig, out_dir / "05_reward_convergence.png")


def generate_network_overhead_plots(exp_dir: Path, out_dir: Path) -> None:
    df, _ = load_experiment_data(exp_dir, include_batch_in_label=False)
    if df.empty:
        return

    print("\n=== Network Overhead Summary (Fixed 32 Workers) ===")
    print(df[["short_label", "sample_s", "learn_s", "synch_s", "overhead_s", "iter_s", "global_tput"]].to_string(index=False))

    plot_stacked_time_breakdown(
        df,
        "Inter-Node Network Impact: Iteration Time at Fixed 32 Workers",
        out_dir / "01_network_latency_breakdown.png",
    )
    plot_throughput_comparison(
        df,
        "Inter-Node Network Impact: Throughput Retention Across 1–4 Nodes (32 Workers)",
        out_dir / "02_network_throughput_retention.png",
        show_retention=True,
    )
    plot_resource_utilization(
        df,
        "Inter-Node Network Impact: CPU and RAM Utilization (Fixed 32 Workers)",
        out_dir / "03_network_resource_utilization.png",
    )


def generate_weak_scaling_plots(exp_dir: Path, out_dir: Path) -> None:
    df, _ = load_experiment_data(exp_dir, include_batch_in_label=True)
    if df.empty:
        return

    print("\n=== Weak Scaling Summary (500 Steps/Worker) ===")
    print(df[["short_label", "batch_size", "sample_s", "learn_s", "iter_s", "sample_tput", "global_tput"]].to_string(index=False))

    plot_stacked_time_breakdown(
        df,
        "Weak Scaling (500 steps/worker): Iteration Time Breakdown",
        out_dir / "01_weak_scaling_iteration_time.png",
    )
    plot_throughput_comparison(
        df,
        "Weak Scaling: Sampling & End-to-End Throughput Growth",
        out_dir / "02_weak_scaling_throughput.png",
    )

    # Weak Scaling Efficiency: E_weak = (T_base / T_N) * 100%
    fig, ax = plt.subplots(figsize=(9, 5.5))
    x = np.arange(len(df))
    eff_sample = (df["sample_s"].iloc[0] / df["sample_s"]) * 100.0
    eff_global = (df["iter_s"].iloc[0] / df["iter_s"]) * 100.0

    ax.axhline(100.0, linestyle="--", linewidth=1.8, color=COLORS["ideal"], label="Ideal Weak Scaling Efficiency (100%)")
    ax.plot(x, eff_sample, "o-", linewidth=2.3, markersize=7, label="Sampling Weak Efficiency (EnvRunners)", color=COLORS["sample"])
    ax.plot(x, eff_global, "s-", linewidth=2.3, markersize=7, label="End-to-End Weak Efficiency (Full Iteration)", color=COLORS["global"])

    for idx in range(len(df)):
        ax.annotate(f"{eff_sample.iloc[idx]:.1f}%", (x[idx], eff_sample.iloc[idx]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, fontweight="bold", color="#1D4ED8")
        ax.annotate(f"{eff_global.iloc[idx]:.1f}%", (x[idx], eff_global.iloc[idx]), textcoords="offset points", xytext=(0, -15), ha="center", fontsize=8.5, fontweight="bold", color="#1E3A8A")

    ax.set_ylim(0, max(120.0, eff_sample.max() * 1.18))
    ax.set_xticks(x)
    ax.set_xticklabels(df["label"])
    ax.set_ylabel("Weak Scaling Efficiency (T_base / T_config × 100%)")
    ax.set_title("Weak Scaling: Parallel Efficiency Under Constant Load per Worker")
    ax.grid(True, alpha=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="upper right")
    save_figure(fig, out_dir / "03_weak_scaling_efficiency.png")

    plot_resource_utilization(
        df,
        "Weak Scaling: Cluster CPU and RAM Utilization",
        out_dir / "04_weak_scaling_resources.png",
    )


def main() -> None:
    setup_matplotlib_style()
    results_root = Path("results")
    plots_root = results_root / "plots"

    experiments = [
        ("strong_scaling", generate_strong_scaling_plots),
        ("network_overhead", generate_network_overhead_plots),
        ("weak_scaling", generate_weak_scaling_plots),
    ]

    for folder_name, generator_fn in experiments:
        exp_dir = results_root / folder_name
        if exp_dir.is_dir():
            generator_fn(exp_dir, plots_root / folder_name)
        else:
            print(f"[Skip] Directory not found: {exp_dir}")


if __name__ == "__main__":
    main()