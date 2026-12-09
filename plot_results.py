import glob
import pandas as pd
import matplotlib.pyplot as plt

files = sorted(glob.glob("results/*node*.csv"))
dfs = [pd.read_csv(f) for f in files]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Graphique 1 : Convergence de la récompense en fonction du temps réel
for df in dfs:
    label = f"{df['num_nodes'].iloc[0]} nœud(s) ({df['num_workers'].iloc[0]} workers)"
    axes[0].plot(df["elapsed_time_s"], df["mean_reward"], label=label)
axes[0].set_title("Récompense moyenne vs Temps écoulé")
axes[0].set_xlabel("Temps (secondes)")
axes[0].set_ylabel("Episode Return Mean")
axes[0].grid(True, alpha=0.3)
axes[0].legend()

# Graphique 2 : Débit moyen (steps/seconde) par configuration
summary = []
for df in dfs:
    summary.append({
        "config": f"{df['num_nodes'].iloc[0]} nœud(s)\n({df['num_workers'].iloc[0]}w)",
        "throughput": df["throughput_steps_per_s"].iloc[-1],
    })
sum_df = pd.DataFrame(summary)
axes[1].bar(sum_df["config"], sum_df["throughput"], color=["#1B365D", "#2E6B9E", "#4A90E2"])
axes[1].set_title("Débit d'entraînement (Throughput)")
axes[1].set_ylabel("Steps / seconde")
axes[1].grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.savefig("results/benchmark_comparison.png", dpi=150)
print("Graphique généré : results/benchmark_comparison.png")
