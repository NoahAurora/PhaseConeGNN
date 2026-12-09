# PhaseConeGNN

Anonymous release of the PhaseConeGNN training and evaluation code for signed AIG graphs, including the main model and five ablation variants. The two tasks are equivalent-gate identification (EGI) and signal probability prediction (SPP). Direct training accepts only `--task_type eq` (EGI) or `--task_type prob` (SPP). [中文说明](README.zh-CN.md).

**Release status:** the source and fixed splits are included. The processed dataset is publicly available on [Hugging Face](https://huggingface.co/datasets/Noah0519/AIGdataset). The original server environment export, trained paper checkpoints, and full paper result logs are not included yet. Download the dataset separately using the instructions below. The synthetic check below runs without that dataset and checks the software pipeline; it does not reproduce paper accuracy. See [validation status](docs/VALIDATION.md).

## 1. Environment

The manuscript reports Ubuntu 22.04.5 LTS, NVIDIA A800, CUDA 11.8, Python 3.10.20, and PyTorch 2.0.1+cu118. This is a manuscript record, not a recovered server environment lock. The following uses that Python/PyTorch line and explicit supporting-package pins proposed for this release:

```bash
conda create -n phaseconegnn python=3.10.20 -y
conda activate phaseconegnn
python -m pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements-paper.txt
```

For a CPU check, replace the PyTorch command with:

```bash
python -m pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cpu
```

An existing environment can instead use `python -m pip install -r requirements.txt`; those ranges are a convenience, not the historical server versions. With PyTorch 2.0.1 use the NumPy 1.x pins above. The standalone model does not import PyTorch Geometric, torch-scatter or torch-sparse. See [environment details](docs/ENVIRONMENT.md). Run all examples from the repository root; Python commands work on both Linux and Windows.

## 2. Verify the installation without the dataset

```bash
python -m unittest discover -s tests -v
python scripts/self_check.py
```

The second command creates artificial graph CSVs and pair labels, runs EGI and SPP training, then runs all five ablation variants for both tasks. Each run uses two epochs, two layers and width eight on CPU. It checks checkpoint selection/reload and finite test MAE/RMSE in all 12 result files. Synthetic labels are interface fixtures, not Boolean simulation ground truth. By default all temporary outputs are cleaned up. To retain them:

```bash
python scripts/self_check.py --work-dir runs/synthetic_check
```

## 3. Obtain and check the processed data

**Dataset download:** [AIGdataset on Hugging Face](https://huggingface.co/datasets/Noah0519/AIGdataset). Open the dataset's **Files and versions** tab and download `AIGDataset.zip`. Extract it, then set `--data-root` to the directory that directly contains `split/`, `npz/`, and the graph folders, as illustrated below. If extraction produces additional enclosing folders, navigate inside them to locate that directory.

The processed graph CSVs and large label archive are distributed through the dataset link rather than this source repository. Use the fixed split shipped with this repository; do not substitute arbitrary graphs or regenerate a split when comparing reported results. [Data format and preparation](docs/DATA.md).

```text
DATA_ROOT/
  split/0.05-0.05-0.9__full/
    train.txt
    valid.txt
    test.txt
  npz/labels.npz
  <graph_id>/raw/
    signed_edge.csv
    node-feat.csv
    prob.csv
```

The exact split files are shipped under `data/splits/`. They contain **4,157 train / 4,157 validation / 74,841 test graphs**, with no graph identifier overlap. The combined digest used by `train.py` is:

```text
ceee8960bd9f26916d5355142682ec91988b62492e7c0c154249e0d4249c0c7c
```

Check all graph file paths, or install the bundled split files if missing:

```bash
python scripts/check_data.py --data-root "/path/to/ForgeEDA_proxy_processed" --install-splits
```

The command refuses to overwrite different existing split files. It checks split identity, duplicates, cross-split overlap, nonempty graph files and presence of the EGI label archive. It does not inspect the full 1.4 GB label archive or every CSV value. For SPP alone, use `--task spp` so the archive is not required. The directory named `0.05-0.05-0.9` in older datasets is not a substitute for `0.05-0.05-0.9__full`; its training order can differ.

## 4. Smoke test on the processed dataset

```bash
python scripts/run.py --mode smoke --task both --backend cpu --data-root "/path/to/ForgeEDA_proxy_processed"
```

This uses the first graph from each fixed split, seed 0, two epochs, and the paper model size. EGI still loads the complete pair-label archive and can require substantial host memory. For a lightweight real-data check first run `--task spp`. This is not a paper result.

Each launcher invocation writes to a **new** `runs/<mode>_<timestamp>/` directory. Smoke runs, main runs and ablations therefore do not overwrite each other's seed rows or checkpoints. Use `--output-dir` to choose a new directory explicitly. A run manifest records exact commands, effective configuration, package versions, GPU names, CUDA runtime, split digest and completion status. These local records can contain machine paths and are ignored by Git.

## 5. Main experiment

[configs/paper.json](configs/paper.json) defines all launch settings: five layers, width 128, three one-hot gate channels, no appended EDA features, Adam, learning rate 0.001, weight decay 0.0001, dropout 0.05, gradient accumulation over 128 graphs, maximum 500 epochs, patience 40, evaluation every epoch, and seeds 0--9. EGI and SPP are trained independently on the same fixed split.

```bash
python scripts/run.py --mode main --task egi --backend cuda --device 0 --data-root "/path/to/ForgeEDA_proxy_processed"
python scripts/run.py --mode main --task spp --backend cuda --device 0 --data-root "/path/to/ForgeEDA_proxy_processed"
```

`--task both` runs the two tasks sequentially. To inspect the command without creating files or starting training, append `--dry-run`. `--seeds 0` is available for a single-seed run; use all ten seeds for the configured main protocol. A configuration with different hyperparameters can be passed through `--config path/to/config.json`; retain it with the outputs and label it as a different experiment.

Within the new run directory:

```text
run_manifest.json
results/
  phaseconegnn_egi_runs.csv
  phaseconegnn_egi_summary.csv
  phaseconegnn_spp_runs.csv
  phaseconegnn_spp_summary.csv
  checkpoints/phaseconegnn_<egi|spp>_seed<N>.pth
```

Only the requested task's files are created. Each seed selects its minimum-validation-MAE checkpoint and reloads it before test evaluation. Main summaries report the arithmetic mean and sample standard deviation across the recorded seeds. [Metrics and output semantics](docs/PROTOCOL.md).

## 6. Ablation experiments

The release uses maximum **500 epochs** and patience 40 for ablations. The default ablation seed is **0**, following the existing independent ablation protocol. The five variants are:

| Variant | Change |
| --- | --- |
| `no_signed_phase_transition` | Treat negative edges as ordinary positive edges during message passing |
| `no_dual_phase_state` | Tie the original and inverse phase channels |
| `no_graph_context_norm` | Use plain GraphNorm |
| `no_gated_residual` | Use a fixed 0.5 residual mixture |
| `no_adaptive_hierarchical_fusion` | Use the final propagation state instead of adaptive layer fusion |

```bash
python experiments/ablation/run_ablation.py --list
python scripts/run.py --mode ablation --task egi --backend cuda --device 0 --data-root "/path/to/ForgeEDA_proxy_processed"
python scripts/run.py --mode ablation --task spp --backend cuda --device 0 --data-root "/path/to/ForgeEDA_proxy_processed"
```

Use `--variant no_dual_phase_state` to run one variant. The default `ablations` runs exactly the five variants and excludes the full model. Use `--variant full` to retrain the full model through the same ablation output path for a matched seed comparison. If comparing against ten-seed main results, disclose the different seed protocols or deliberately run `--seeds 0,1,2,3,4,5,6,7,8,9` for the ablations as well.

Outputs are below the new run directory's `results/ablation/<egi|spp>/{raw,summary,checkpoints}/`. The EGI branch also records representation metrics using fixed strict pairs with `tt_dis == 0`, after checkpoint selection. These metrics do not affect training or validation selection. The original ablation runner changes its working directory to the code root, so incidental empty `results/` and `ft_saved/` folders can appear there; the wrapper explicitly redirects ablation result files to the selected run directory.

## 7. Troubleshooting

| Symptom | Action |
| --- | --- |
| Missing `split/.../train.txt` | Check `--data-root`, then use `check_data.py --install-splits` |
| Split identity check fails | Use the supplied `__full` split; inspect conflicting files before replacing them |
| Missing pair labels / EGI has zero usable pairs | Obtain the matching `npz/labels.npz`; the original loader otherwise tolerates missing labels, so run the preflight check |
| CUDA backend unavailable | Install the server-compatible PyTorch build, or use `--backend cpu` for checks |
| Host or GPU memory exhausted | Start with the synthetic check or an SPP smoke test; EGI loads the large label dictionary and train/validation graphs are retained on the chosen device |
| Dataset permission error | Grant write access for per-graph `processed/` caches, or use a writable copy |
| Some correlations, AP or ROC-AUC are `nan` | Constant vectors, too few observations or a one-class split make these metrics undefined |
| Existing output directory | Choose a new `--output-dir`; the launcher deliberately avoids mixing runs |
| Different results after rerunning | Compare split digest, task, command, seeds, package/hardware records and complete run scope |

Seeding is implemented for Python, NumPy and PyTorch; deterministic algorithms are not forced. Bitwise agreement across hardware and software versions is not guaranteed. Runtime and paper accuracy have not been re-established by packaging this repository.

## Repository contents

```text
train.py, model.py, layers.py, normalization.py   original experiment implementation
loaddata.py, load_data.py, feature_utils.py,
support_utils.py, utils.py, __init__.py          original loader and helpers
experiments/ablation/                           original variant models and runner
tests/                                         existing protocol tests
configs/paper.json                             explicit launch configuration
data/splits/                                   fixed graph lists and hashes
scripts/                                       validation and portable launch tools
docs/                                          data, protocol, environment and validation notes
```

[Source manifest](docs/source_manifest.json) lists original Python file hashes and records the `train.py` task-interface change. The model and EGI/SPP training behavior are preserved; the release restricts task selection and log display to EGI/SPP and adds launch/validation tools and documentation. It does not include baseline implementations, manuscript files, review correspondence, trained weights or historical result files. License terms and citation metadata are pending author confirmation; no license or author identity has been inferred.
