# Distributed RLlib PPO Benchmark on Grid'5000

Step-by-step tutorial to deploy, run, and analyze a distributed **PPO (Ray RLlib)** training workload across one or more **Grid'5000** nodes.

## 1. Project Structure

```
rllib-bipedalwalker-g5k/
├── requirements.txt    # Python dependencies (Ray RLlib, Gymnasium Box2D, PyTorch CPU)
├── train_ppo.py        # Distributed PPO training and CSV metrics export
├── run_g5k.sh          # Global script: OAR job submission + Ray cluster deployment
├── plot_results.py     # Plot generation (Throughput, Speedup, Convergence)
└── results/            # Generated CSV files and figures
```

## 2. Installation (Local or Grid'5000 Frontend)

1. **Clone the repository and create a virtual environment:**

   ```bash
   git clone https://github.com/medyassineakhmari/rllib-bipedalwalker-g5k.git
   cd rllib-bipedalwalker-g5k
   
   python3 -m venv venv
   source venv/bin/activate
   ```

2. **Install dependencies and make the script executable:**

   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   chmod +x run_g5k.sh
   ```

## 3. Quick Local Test (Validation)

Before reserving nodes on Grid'5000, verify that the entire pipeline runs properly on your local machine:

```bash
python train_ppo.py --num-workers 2 --total-steps 16000 --out results/test_local.csv
```

> A `results/test_local.csv` file containing per-iteration metrics (`mean_reward`, `throughput_steps_per_s`, `elapsed_time_s`) will be generated.

## 4. Running on Grid'5000

Connect to your desired Grid'5000 site (e.g., `grenoble`) and navigate to the project directory:

```bash
ssh -J <your_login>@access.grid5000.fr <your_login>@grenoble.grid5000.fr
cd ~/rllib-bipedalwalker-g5k
```

### Run the standard benchmark campaign (1, 2, and 4 nodes)

```bash
./run_g5k.sh
```

This command automatically submits 3 OAR jobs (`16`, `32`, and `64` EnvRunners over `1,000,000` steps) and saves the outputs to `results/1node_16w.csv`, `results/2nodes_32w.csv`, and `results/4nodes_64w.csv`.

### Customization Examples

* **Scale up to 8 nodes:**

  ```bash
  ./run_g5k.sh --nodes 1,2,4,8 --workers-per-node 16
  ```

* **Specify exact `nodes:workers` pairs (e.g., Strong vs. Weak Scaling):**

  ```bash
  ./run_g5k.sh --configs "1:16,1:32,2:32,4:32,4:64" --total-steps 1000000
  ```

* **Target a homogeneous cluster and adjust the reserved walltime:**

  ```bash
  ./run_g5k.sh --nodes 1,2,4 --walltime 1:00 --oar-args "-p \"cluster='dahu'\""
  ```

* **Preview OAR commands without submitting them:**

  ```bash
  ./run_g5k.sh --dry-run
  ```

* **Display all available options:**

  ```bash
  ./run_g5k.sh --help
  ```

### Monitor job progress

```bash
oarstat -u $USER
```

Standard output and error logs for each job are saved in the `logs/` directory.

## 5. Retrieving and Visualizing Results

Once the jobs have finished (`oarstat` is empty), download the CSV files to your local machine and generate the plots:

```bash
# From your local machine:
rsync -avz <your_login>@grenoble.grid5000.fr:~/rllib-bipedalwalker-g5k/results/ results/

source venv/bin/activate
python plot_results.py
```

The comparative charts (throughput in *steps/s*, *speedup*, and reward convergence curve) will be generated inside `results/`.
