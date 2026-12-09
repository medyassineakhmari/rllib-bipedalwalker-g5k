import argparse
import os
import time
import pandas as pd
import ray
from ray.rllib.algorithms.ppo import PPOConfig


def parse_args():
    parser = argparse.ArgumentParser(description="PPO distribué sur BipedalWalker-v3")
    parser.add_argument("--address", type=str, default=None, help="Adresse Ray ('auto' sur Grid'5000)")
    parser.add_argument("--num-nodes", type=int, default=1, help="Nombre de nœuds utilisés (pour les logs)")
    parser.add_argument("--num-workers", type=int, default=4, help="Nombre d'EnvRunners parallèles")
    parser.add_argument("--total-steps", type=int, default=500_000, help="Nombre total de steps d'entraînement")
    parser.add_argument("--batch-size", type=int, default=4000, help="Taille du batch PPO par itération")
    parser.add_argument("--out", type=str, default="results/run_local.csv", help="Fichier CSV de sortie")
    return parser.parse_args()


def main():
    args = parse_args()

    # Connexion au cluster Ray existant (Grid'5000) ou démarrage local
    if args.address:
        ray.init(address=args.address)
    else:
        ray.init()

    print("Ressources du cluster Ray :", ray.cluster_resources())

    config = (
        PPOConfig()
        .environment("BipedalWalker-v3")
        .env_runners(num_env_runners=args.num_workers)
        .training(
            lr=3e-4,
            gamma=0.99,
            lambda_=0.95,
            train_batch_size_per_learner=args.batch_size,
            minibatch_size=128,
            num_epochs=10,
        )
    )

    algo = config.build_algo() if hasattr(config, "build_algo") else config.build()

    records = []
    start_time = time.perf_counter()
    current_steps = 0
    iteration = 0

    while current_steps < args.total_steps:
        iter_start = time.perf_counter()
        result = algo.train()
        iter_time = time.perf_counter() - iter_start
        total_elapsed = time.perf_counter() - start_time

        env_stats = result.get("env_runners", {})
        current_steps = result.get(
            "num_env_steps_sampled_lifetime",
            env_stats.get("num_env_steps_sampled_lifetime", current_steps + args.batch_size),
        )
        mean_reward = env_stats.get(
            "episode_return_mean",
            result.get("episode_reward_mean", float("nan")),
        )
        throughput = current_steps / total_elapsed

        print(
            f"[Iter {iteration:03d}] Steps: {current_steps}/{args.total_steps} | "
            f"Reward: {mean_reward:7.2f} | Throughput: {throughput:7.1f} steps/s | "
            f"Temps total: {total_elapsed:6.1f}s"
        )

        records.append({
            "num_nodes": args.num_nodes,
            "num_workers": args.num_workers,
            "iteration": iteration,
            "total_steps": current_steps,
            "mean_reward": mean_reward,
            "iter_time_s": iter_time,
            "elapsed_time_s": total_elapsed,
            "throughput_steps_per_s": throughput,
        })
        iteration += 1

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    pd.DataFrame(records).to_csv(args.out, index=False)
    print(f"Résultats sauvegardés dans {args.out}")

    algo.stop()
    ray.shutdown()


if __name__ == "__main__":
    main()
