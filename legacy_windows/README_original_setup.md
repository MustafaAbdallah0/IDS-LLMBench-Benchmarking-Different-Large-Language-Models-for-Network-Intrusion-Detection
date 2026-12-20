# LLM intrusion-detection benchmark (binary: Normal vs Attack)

Files
- `bench.py`       sample / run / baseline / report
- `run_all.ps1`    batch runner for Windows PowerShell
- `run_all.sh`     batch runner for Linux/macOS
- `data/`          put `IDS2025.xlsx` here (or next to bench.py)

## Setup
    pip install -r requirements.txt
    # PowerShell:  $env:GENAI_API_KEY = "your-key"
    # Linux:       read -s -p "Key: " GENAI_API_KEY; export GENAI_API_KEY   (keeps it out of shell history)
The server must be able to reach https://genai.rcac.purdue.edu (campus network or VPN).
Never put the key in a file or paste it into chats.

## Use the same test flows as earlier runs
Copy `data/splits.csv` from the folder where the first results were produced into this `data/` folder
BEFORE running anything. Do not run `python bench.py sample` on the server in that case.
Starting fresh instead: `python bench.py sample` (deterministic, seed 42).
To merge earlier work, copy that folder's `results/*.jsonl` into this `results/` folder too.

## Run
    python bench.py baseline                  # random forest + kNN baselines (about 20 s, no API)
    PowerShell:  .\run_all.ps1 -Group reasoning -Workers 4
    Linux:       nohup ./run_all.sh -g reasoning -w 4 > reasoning.log 2>&1 &
    python bench.py report --common           # same-flow comparison table (any time)

PowerShell script blocked?  `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`
Long jobs on Windows: keep the window open (or use a scheduled task). Linux: nohup/tmux as above.
Runs are resumable: start the same command again and finished flows are skipped.
Rate limit: default 20 requests/min; the script waits and retries on "Rate limit exceeded".
Outputs: `results/*.jsonl` (raw answers), `results/summary.csv`, `summary_common_flows.csv`.
