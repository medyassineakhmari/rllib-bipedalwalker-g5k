# Distributed Reinforcement Learning (PPO) with Ray RLlib on Grid'5000

This repository presents our project on scaling a Reinforcement Learning algorithm across a real distributed cluster. Our goal was straightforward: understand how to distribute RL workloads across multiple machines, measure the actual speedups gained, and find out what becomes the bottleneck when we keep adding more hardware.

---

## 1. Project Overview: What Did We Build?

Training a reinforcement learning agent requires simulating hundreds of thousands of interactions with an environment before it learns a reliable policy. On a single machine, this quickly becomes slow. To speed things up, we deployed a multi-node **Ray** cluster on the **Grid'5000** experimental testbed (Grenoble site, **`dahu`** cluster, reserving nodes via **OAR**).

### The Environment: `BipedalWalker-v3`
We used the classic **`BipedalWalker-v3`** environment (from *Gymnasium* and the *Box2D* physics engine). The task is to control a 2D two-legged robot and teach it to walk across uneven terrain without falling:
* **Inputs (Observation Space - 24 continuous values):** hull angle and angular velocity, horizontal and vertical speed, hip and knee joint angles/speeds, ground contact flags for both legs, and 10 lidar rangefinder readings in front of the robot.
* **Outputs (Action Space - 4 continuous values in $[-1, 1]$):** motor torques applied to the two hips and two knees.
* **Reward Signal:** the robot earns points for moving forward (reaching **+300** when it completes the track), pays a small energy penalty for using its motors, and receives a **-100** penalty if it falls over.

### The Algorithm and Architecture: Distributed PPO with Ray RLlib
To train the walker, we used **PPO (*Proximal Policy Optimization*)** implemented in **Ray RLlib**. Its distributed execution splits the work into two distinct roles:
1. **The `EnvRunner`s (Workers):** spread across the CPU cores and nodes of the cluster, each worker runs independent copies of `BipedalWalker-v3` in parallel to collect experience trajectories (*Sampling*).
2. **The `Learner` (on the Head Node):** once the workers collect a full batch of transitions (`train_batch_size`), the head node gathers the data, runs gradient descent updates on the neural network (*Learning*), and broadcasts the updated weights back to all workers (*Weight Synchronization*).

---

## 2. Experimental Investigation: A Three-Step Story

Instead of running a single massive job blindly, we designed **three focused benchmark campaigns** of `200,000` environment steps each (alongside a long reference run of `1,000,000` steps to verify full policy convergence).

### Act 1 - Strong Scaling: What Happens When We Add More Workers?

First, we kept the **workload per iteration fixed** (`train_batch_size = 4,000` steps per iteration, `200,000` steps total) and progressively scaled up the number of nodes and workers: `1n / 1w`, `1n / 4w`, `1n / 16w`, `2n / 32w`, up to `4n / 64w`.

![Strong Scaling Iteration Time Breakdown](results/plots/strong_scaling/01_iteration_time_breakdown.png)

**What we observed:**
* On **1 node with 1 worker**, a single iteration takes **9.16s**: trajectory collection (*Sampling*) takes **5.88s** (about 64% of the total time) and network updates (*Learning*) take **3.28s**.
* When scaling to **64 workers across 4 nodes**, sampling time drops dramatically from **5.88s down to just 0.27s**. All 64 environments truly run in parallel.
* **However**, the total iteration time stops decreasing around **3.55s**, because the centralized *Learning* phase (in red) stays stuck between **3.11s and 3.59s** regardless of how many nodes we add.

![Strong Scaling Throughput Comparison](results/plots/strong_scaling/02_throughput_comparison.png)

This gap between collection speed and overall training speed is clear when looking at throughput: while *Sampling Throughput* surges from **681 to 14,849 steps/s**, *End-to-End Training Throughput* plateaus around **1,126 steps/s**.

![Strong Scaling Speedup and Amdahl's Law](results/plots/strong_scaling/03_speedup_amdahl.png)

**Interpretation (Amdahl's Law):** This is a textbook demonstration of **Amdahl's Law**. Trajectory sampling achieves a **21.8x speedup** with 64 workers, but because the PPO network update runs sequentially on a single Head node, the end-to-end speedup saturates at **2.34x**, right below the theoretical Amdahl ceiling.

![Strong Scaling Resource Utilization](results/plots/strong_scaling/04_resource_utilization.png)

On the hardware side, mean cluster CPU utilization scales smoothly from **17.3% to 40.8%** as we populate more cores with `EnvRunner` processes, while RAM usage stays well below **10%**, confirming that memory is never a bottleneck.

![Strong Scaling Reward Convergence](results/plots/strong_scaling/05_reward_convergence.png)

Finally, looking at learning quality, all 5 configurations follow the exact same learning curve over `200,000` steps (mean episode return improves from roughly **-110** up to **-60 / -85**). Because synchronous distributed PPO keeps the exact same batch size (`4,000`), parallelizing across 4 nodes does not degrade policy convergence. *(Note: in our long validation run of `1,000,000` steps, the agent exceeds **+280 points** and completely solves the walking task.)*

---

### Act 2 - Inter-Node Network Impact: Is Communication Slowing Us Down?

Seeing the plateau at 32 and 64 workers, a natural question came up: *is spreading workers across multiple physical nodes slowing down training because of Ethernet network communication?*

To isolate network overhead, we fixed the parallelism at **32 workers** (`batch_size = 4,000`) and distributed them across three layouts: all 32 workers on **1 node** (local shared memory), split across **2 nodes** (16 workers/node), and split across **4 nodes** (8 workers/node).

![Network Overhead Iteration Time Breakdown](results/plots/network_overhead/01_network_latency_breakdown.png)

**Verdict:** The inter-node network is **not** the bottleneck. Mean iteration time only shifts from **3.53s** (1 node) to **3.65s** (2 nodes) and **3.68s** (4 nodes). That is a negligible difference of **+0.15s (+4.2%)**, and sampling time remains virtually unchanged (**0.39s -> 0.40s -> 0.41s**).

![Network Overhead Throughput Retention](results/plots/network_overhead/02_network_throughput_retention.png)

In terms of end-to-end throughput, the cluster retains **97%** of its single-node performance on 2 nodes (`1,095 steps/s`) and **96%** on 4 nodes (`1,087 steps/s`) compared to local shared-memory execution (`1,132 steps/s`).

![Network Overhead Resource Utilization](results/plots/network_overhead/03_network_resource_utilization.png)

Cluster resource usage also stays completely flat (**40.3% to 40.9%** CPU and **8.7% to 9.4%** RAM). Grid'5000's interconnect and Ray's object store handle trajectory transfers with minimal overhead.

---

### Act 3 - Weak Scaling: What Happens If Batch Size Scales With the Nodes?

Since the network was not saturated, we ran a **Weak Scaling** experiment: keeping the workload per worker constant (**500 steps per worker**) while scaling the global batch size proportionally with the number of workers:
* **1 node / 16 workers:** `batch_size = 8,000` (`200,000` total steps)
* **2 nodes / 32 workers:** `batch_size = 16,000` (`400,000` total steps)
* **4 nodes / 64 workers:** `batch_size = 32,000` (`800,000` total steps)

![Weak Scaling Iteration Time Breakdown](results/plots/weak_scaling/01_weak_scaling_iteration_time.png)

**What this proves:**
* *Sampling* time (in blue) grows only slightly (`0.96s -> 1.29s -> 1.64s`) even though we collect 4 times more data.
* *Learning* time (in red), however, **doubles at every step**: **6.51s -> 12.50s -> 24.66s**. Why? Because PPO's optimization parameters (`minibatch_size = 128`, `num_epochs = 10`) are fixed on a single CPU `Learner` process: a 4x larger batch requires 4x as many sequential gradient updates per iteration.

![Weak Scaling Throughput Growth](results/plots/weak_scaling/02_weak_scaling_throughput.png)

While `EnvRunner` sampling throughput keeps climbing up to **19,523 steps/s** across 4 nodes, end-to-end training throughput stays capped around **1,102 to 1,219 steps/s** because of that single-process learner bottleneck.

![Weak Scaling Efficiency](results/plots/weak_scaling/03_weak_scaling_efficiency.png)

![Weak Scaling Resource Utilization](results/plots/weak_scaling/04_weak_scaling_resources.png)

Weak scaling efficiency confirms this conclusion: while trajectory collection maintains solid parallel efficiency, end-to-end efficiency drops to **~28%** at 64 workers due to the time spent inside the centralized `Learner`.

---

## 3. Key Takeaways

1. **Parallelizing environment rollouts works great:** Ray RLlib scales trajectory collection from `681` to nearly `20,000 steps/s` across 4 `dahu` nodes without suffering from network saturation.
2. **The real bottleneck in distributed PPO is the `Learner`:** adding dozens of CPU workers stops helping once a single process has to compute all gradient updates. To scale further, the next architectural step is to distribute the learning phase itself (`num_learners > 0` with PyTorch DDP on **GPU** nodes).

---

## 4. Repository Structure & Reproducibility Guide (Grid'5000)

```text
rllib-bipedalwalker-g5k/
├── train_ppo.py           # Distributed PPO training script and CSV metrics logger
├── run_g5k.sh             # Automated OAR job submission and multi-node Ray cluster launcher
├── plot_results.py        # Generates all 12 standalone analysis figures
├── requirements.txt       # Python dependencies (Ray RLlib, Gymnasium, Box2D, PyTorch, Pandas)
└── results/
    ├── strong_scaling/    # CSV results for 1n/1w to 4n/64w (fixed batch 4,000)
    ├── network_overhead/  # CSV results for 1n/32w, 2n/32w, 4n/32w
    ├── weak_scaling/      # CSV results for constant load (500 steps/worker)
    └── plots/             # Generated PNG figures grouped by experiment
```

### Step 1: Connect to Grid'5000 and Set Up the Environment

Connect to the Grenoble frontend (`fgrenoble`) and clone the repository:

```bash
ssh -J <your_login>@access.grid5000.fr <your_login>@grenoble.grid5000.fr
git clone https://github.com/medyassineakhmari/rllib-bipedalwalker-g5k.git
cd rllib-bipedalwalker-g5k
```

Create the Python virtual environment and install dependencies. Note that `swig` and `--no-build-isolation` are required so `box2d-py` compiles cleanly on Grid'5000:

```bash
python3 -m venv venv
source venv/bin/activate

pip install --upgrade pip setuptools wheel swig
pip install --no-build-isolation -r requirements.txt
chmod +x run_g5k.sh
```

Initialize Ray's authentication token and ensure `~/.bashrc` exists so remote Ray workers start cleanly over SSH across allocated nodes:

```bash
ray get-auth-token --generate >/dev/null
chmod 700 ~/.ray && chmod 600 ~/.ray/auth_token
touch ~/.bashrc
```

### Step 2: Run the Three Benchmark Campaigns


Create the target result directories first so each campaign's CSVs can be archived without overwriting later runs:

```bash
mkdir -p results/strong_scaling results/network_overhead results/weak_scaling
```

1. **Strong Scaling Campaign (`1:1`, `1:4`, `1:16`, `2:32`, `4:64`):**
   ```bash
   ./run_g5k.sh --configs "1:1,1:4,1:16,2:32,4:64" --total-steps 200000 --batch-size 4000 --walltime 0:25 --oar-args "-p cluster='dahu'"
   # Once finished, archive the CSV files:
   cp results/*node*.csv results/strong_scaling/
   ```

2. **Inter-Node Network Impact Campaign (`1:32`, `2:32`, `4:32`):**
   ```bash
   ./run_g5k.sh --configs "1:32,2:32,4:32" --total-steps 200000 --batch-size 4000 --walltime 0:20 --oar-args "-p cluster='dahu'"
   # Once finished, archive the CSV files:
   cp results/1node_32w.csv results/2nodes_32w.csv results/4nodes_32w.csv results/network_overhead/
   ```

3. **Weak Scaling Campaign (`500 steps/worker`):**
   ```bash
   ./run_g5k.sh --configs "1:16" --total-steps 200000 --batch-size 8000  --walltime 0:20 --oar-args "-p cluster='dahu'"
   ./run_g5k.sh --configs "2:32" --total-steps 400000 --batch-size 16000 --walltime 0:20 --oar-args "-p cluster='dahu'"
   ./run_g5k.sh --configs "4:64" --total-steps 800000 --batch-size 32000 --walltime 0:20 --oar-args "-p cluster='dahu'"
   # Once finished, move the Weak Scaling CSVs and restore Strong Scaling CSVs at root:
   mv results/1node_16w.csv results/2nodes_32w.csv results/4nodes_64w.csv results/weak_scaling/
   cp results/strong_scaling/*node*.csv results/
   ```

### Step 3: Monitor or Cancel OAR Jobs

Track running jobs and live CSV output in real time:

```bash
watch -n 5 "oarstat -u $USER && echo '---' && tail -n 10 results/*.csv"
```

If you need to cancel a running or queued job:

```bash
oardel <JOB_ID>
```

Job logs (`stdout` and `stderr`) are automatically saved under `logs/`.

### Step 4: Retrieve Results and Generate Plots

Download the `results/` directory to your local machine and generate all 12 figures:

```bash
# From your local machine:
rsync -avz -e "ssh -J <your_login>@access.grid5000.fr" <your_login>@grenoble:~/rllib-bipedalwalker-g5k/results/ results/

source venv/bin/activate
python3 plot_results.py
```
