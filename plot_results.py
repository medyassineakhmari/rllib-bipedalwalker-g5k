import glob
import pandas as pd
import matplotlib.pyplot as plt

files = sorted(
    glob.glob("results/*node*.csv"),
    key=lambda p: (int(p.split("/")[-1].split("node")[0]), int(p.split("_")[-1].replace("w.csv", "")))
)
dfs = [pd.read_csv(f) for f in files]

summary = []
for df in dfs:
    n = int(df["num_nodes"].iloc[0])
    w = int(df["num_workers"].iloc[0])
    summary.append({
        "label": f"{n}n / {w}w",
        "nodes": n,
        "workers": w,
        "sample_s": df["sample_time_s"].mean(),
        "learn_s": df["learn_time_s"].mean(),
        "synch_s": df["synch_time_s"].fillna(0).mean(),
        "iter_s": df["iter_time_s"].mean(),
        "global_tput": df["throughput_steps_per_s"].iloc[-1],
        "sample_tput": df["sampling_throughput_sps"].mean(),
        "cpu": df["cpu_util_percent"].mean(),
        "ram": df["ram_util_percent"].mean(),
    })

res = pd.DataFrame(summary)
res["speedup_global"] = res["iter_s"].iloc[0] / res["iter_s"]
res["speedup_sample"] = res["sample_s"].iloc[0] / res["sample_s"]
print(res.to_string(index=False))

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. Décomposition du temps d'itération (Sample vs Learn vs Synch)
axes[0, 0].bar(res["label"], res["sample_s"], label="Sampling (EnvRunners)", color="#4A90E2")
axes[0, 0].bar(res["label"], res["learn_s"], bottom=res["sample_s"], label="Learning (Head PPO)", color="#E06D53")
axes[0, 0].bar(res["label"], res["synch_s"], bottom=res["sample_s"] + res["learn_s"], label="Synch Weights", color="#F5A623")
axes[0, 0].set_title("Décomposition du temps moyen par itération (Loi d'Amdahl)")
axes[0, 0].set_ylabel("Temps (secondes)")
axes[0, 0].grid(axis="y", alpha=0.3)
axes[0, 0].legend()

# 2. Débit de Sampling vs Débit Global
x = range(len(res))
axes[0, 1].bar([i - 0.18 for i in x], res["sample_tput"], width=0.36, label="Débit Sampling (steps/s)", color="#4A90E2")
axes[0, 1].bar([i + 0.18 for i in x], res["global_tput"], width=0.36, label="Débit Global (steps/s)", color="#1B365D")
axes[0, 1].set_xticks(list(x))
axes[0, 1].set_xticklabels(res["label"])
axes[0, 1].set_title("Débit de collecte vs Débit d'entraînement global")
axes[0, 1].set_ylabel("Steps / seconde")
axes[0, 1].grid(axis="y", alpha=0.3)
axes[0, 1].legend()

# 3. Speedup mesuré (Global vs Sampling)
axes[1, 0].plot(res["label"], res["speedup_sample"], "o-", linewidth=2, label="Speedup Sampling (EnvRunners)", color="#4A90E2")
axes[1, 0].plot(res["label"], res["speedup_global"], "s-", linewidth=2, label="Speedup Total (Itération)", color="#1B365D")
axes[1, 0].set_title("Accélération (Speedup) par rapport à la base")
axes[1, 0].set_ylabel("Speedup (T_base / T_config)")
axes[1, 0].grid(True, alpha=0.3)
axes[1, 0].legend()

# 4. Utilisation CPU et RAM
axes[1, 1].plot(res["label"], res["cpu"], "o-", linewidth=2, label="CPU (%)", color="#2E7D32")
axes[1, 1].plot(res["label"], res["ram"], "s--", linewidth=2, label="RAM (%)", color="#7B1FA2")
axes[1, 1].set_title("Utilisation moyenne des ressources (CPU / RAM)")
axes[1, 1].set_ylabel("Utilisation (%)")
axes[1, 1].grid(True, alpha=0.3)
axes[1, 1].legend()

plt.tight_layout()
plt.savefig("results/scaling_breakdown.png", dpi=180)
print("Graphique généré : results/scaling_breakdown.png")