# data/

`splits.csv` assigns every flow of IDS2025 to a split. It holds flow indices, split names and labels only. It does not contain flow features.

| Split | Flows | Use |
|---|---|---|
| test | 1,009 | all reported results (500 Normal, 509 attacks) |
| pool | 2,009 | retrieval pool and pool-trained baselines |
| shot | 10 | fixed few-shot examples |
| val | 303 | not used for any reported result |

Check the file: `md5sum -c splits.md5` (expected MD5 `78667bfc1ab26a9d2c4d1c7128224aee`).

The IDS2025 dataset itself is not included. Download it from Mendeley Data (https://data.mendeley.com/datasets/pkskt3fv3v/1, DOI 10.17632/pkskt3fv3v.1) and place `IDS2025.csv` (or `IDS2025.xlsx`) in this folder. Check the dataset license before you redistribute it. If you start from the original data, `python bench.py sample` rebuilds the splits with seed 42; compare the MD5 of the result with the value above.

## Dataset citation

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
