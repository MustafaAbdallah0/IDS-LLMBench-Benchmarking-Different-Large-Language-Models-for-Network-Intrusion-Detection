# IDS-LLMBench

Code, splits, prompts and result files for the paper *IDS-LLMBench: Benchmarking Different Large Language Models for Network Intrusion Detection*.

The benchmark compares 21 open-weight LLMs on binary intrusion detection (Normal vs Attack) on IDS2025. Each model runs in three prompting modes (zero-shot, few-shot with 10 fixed examples, retrieval of the 8 nearest labeled flows) on 1,009 test flows. Random forest and kNN classifiers are the baselines.

## Contents

| Path | What it holds |
|---|---|
| `bench.py` | splits, prompt building, API runs, baselines, scoring (`sample`, `run`, `baseline`, `report`, `models`) |
| `run_all.sh`, `run_all.ps1` | batch runners for Linux and for Windows PowerShell |
| `data/` | `splits.csv` and its MD5 (no dataset files; download link in `data/README.md`) |
| `results/` | main runs of the models that ran on the Windows machine (Gemma, Llama, Qwen2.5, Phi4, Mistral) and the baselines |
| `results_linux/` | main runs of the reasoning models (Qwen3, DeepSeek-R1, GPT-oss) and the baselines |
| `abl_s1/`, `abl_s2/` | few-shot runs with two new draws of the 10 examples (seeds 1 and 2); their `splits.csv` differs from the main one only in the 10 few-shot rows |
| `results_holdout/` | leave-one-family-out runs (hidden family) |
| `results_holdout_generic/` | the same few-shot runs with the family names removed from the system message |
| `ids_bench_latency/` | controlled latency runs (retrieval mode, 100 flows per model) |
| `probe_results/` | failed-request probe (Qwen3:4b rerun with a 16,384-token limit) |
| `results_100_frozen/` | 100-flow screening runs used to select the models |
| `derived/` | McNemar tables, bootstrap intervals, hard flows, held-out (909-flow) results, latency summary, plots |
| `legacy_windows/` | the earlier `bench.py` used for the Windows runs (see below) |

Analysis scripts: `analyze_more.py`, `analyze_extra.py`, `compare_shots.py`, `compare_generic.py`, `holdout.py`, `latency_summary.py`, `per_type_recall.py`, `inspect_shots.py`, `inspect_flows.py`, `check_ids.py`.

## Set up

    pip install -r requirements.txt

The key for the model API is read from the environment and is never stored in a file:

    Linux:       read -s -p "Key: " GENAI_API_KEY; export GENAI_API_KEY
    PowerShell:  $s = Read-Host "Key" -AsSecureString
                 $env:GENAI_API_KEY = [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($s))

Do not commit the key, paste it into logs or share it. Only public flow data is sent to the API.

## Check the splits

    cd data && md5sum -c splits.md5        # splits.csv: 78667bfc1ab26a9d2c4d1c7128224aee
    python check_ids.py                    # test-set fingerprint, expected 0f37b0978263 in every result file

## Reproduce

    python bench.py baseline                         # random forest and kNN baselines, no API
    ./run_all.sh -g reasoning -w 4                   # or .\run_all.ps1 -Group reasoning -Workers 4
    python bench.py report --common                  # same-flow comparison table
    python analyze_more.py all results results_linux --exclude deepseek-r1_7b qwq

Runs are resumable. The default rate limit is 20 requests per minute.

## Notes for reading the result files

- Each line of a `.jsonl` file is one request. A failed request and its later retry are both stored. The last record per flow (`idx`) is the one that counts. A request with no usable label counts as wrong.
- The reported tables use the 1,009 flows with `split == "test"`.
- The models `deepseek-r1_1.5b`, `deepseek-r1_7b`, `qwq`, `llama3.1_latest` and `llama3.2_latest` were screened out on 100 flows. They are not part of the 21 models in the paper.
- Two versions of `bench.py` exist. The Windows runs used the earlier one (`legacy_windows/bench_windows_run.py`). The later `bench.py` parses answers more leniently, and `report` re-parses the stored raw answers with it. In our check, 94 of 65,774 stored answers differ between the two parsers; 78 belong to models outside the 21, and 16 belong to Gemma3:1b in zero-shot (an answer that repeats the template `"BENIGN" or "ATTACK"`). This moves the zero-shot accuracy of Gemma3:1b from 0.488 to 0.496 and changes no conclusion. The paper tables use the stored predictions.
- The baselines were run on both machines and give identical predictions.

## License

The code, splits and result files are released under the MIT License (see `LICENSE`). The IDS2025 dataset is not part of this repository and keeps its own license on Mendeley Data.

## Citation

If you use this benchmark, please cite our paper:

```bibtex
@article{abdallah2026ids,
  title={IDS-LLMBench: Benchmarking Different Large Language Models for Network Intrusion Detection},
  author={Abdallah, Mustafa},
  journal={arXiv preprint arXiv:2612.33507},
  year={2026}
}
```

Paper: https://arxiv.org/abs/2612.33507

Please also cite the dataset:

```bibtex
@misc{panigrahi2025ids2025,
  author       = {Panigrahi, Ranjit and Borah, Samarjeet},
  title        = {{IDS2025: Balanced Intrusion Detection Evaluation Dataset}},
  year         = {2025},
  month        = nov,
  publisher    = {Mendeley Data},
  version      = {V1},
  doi          = {10.17632/pkskt3fv3v.1},
  url          = {https://data.mendeley.com/datasets/pkskt3fv3v/1}
}
```
