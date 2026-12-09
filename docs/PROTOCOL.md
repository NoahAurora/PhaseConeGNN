# Experiment and output semantics

The model, loader, feature helpers, existing tests and ablation Python files are unchanged from the supplied experiment directory. `train.py` restricts task selection to EGI/SPP, rejects unsupported task branches, and removes the legacy third-task display from epoch logs; EGI/SPP optimization and selection are preserved. Original source hashes and the modified-file record are in `source_manifest.json`. Paper launch options are explicit in `configs/paper.json`; using `python train.py` with no options does not select that configuration.

## Tasks and optimization

- EGI: `--task_type eq`; cosine similarity of paired embeddings is regressed against `1 - tt_dis` using MAE. This is a continuous functional-similarity target, not exclusively a binary classification label.
- SPP: `--task_type prob`; node probability MAE with local NOT/AND consistency terms (`lambda_not=0.05`, `lambda_and=0.02`). The tasks have separate training and evaluation runs.
- Input is three gate-type one-hot channels, without the five optional appended EDA features. Hidden width is 128 and propagation depth is five.
- `--use_backward -1` enables bidirectional logic-cone message passing for EGI and disables the backward message direction for SPP. Both tasks use ordinary gradient backpropagation.
- `batch_size=128` means gradient accumulation across individual graphs, not a packed batch of 128 graphs. Losses are accumulated without dividing by 128. The supplied final optimizer-step behavior is preserved.
- The entry point exposes exactly two task choices: `--task_type eq` (EGI) and `--task_type prob` (SPP). The wrapper uses the names `--task egi` and `--task spp`; its `both` convenience option runs these two tasks sequentially. Pair-distance labels named `tt_dis` are retained as EGI data fields, not as a separate task.

## Selection, statistics and timing

Evaluation runs every epoch. Early stopping patience is 40 and training ends after at most 500 epochs. The selected state has the lowest validation task MAE, and it is reloaded for test evaluation. The split is fixed for all seeds.

Main result files upsert by `(model, task, seed)` and main summaries include every seed row currently in the file, with sample standard deviation for more than one row. The original summary code does not filter incompatible configurations or smoke rows. The wrapper creates a fresh output directory for each launch to prevent such mixtures. If calling `train.py` directly, keep different configurations and smoke tests in different working/output directories. Do not run independent jobs into the same CSV file concurrently.

The main table's `test_mae` / `test_rmse` are arithmetic means of per-graph metrics, with equal weight for each graph regardless of its node or pair count. For RMSE this averages graph RMSEs; it is not the square root of a single pooled MSE. Additional log metrics use pooled prediction/target arrays. These aggregation conventions can yield different MAE and RMSE values. Preserve the original convention when comparing results.

Additional logged metrics are MAE, Spearman, AP, F1, MCC, MedianAE, MSE, Pearson, R2, Precision, Recall and ROC-AUC. Default classification threshold is 0.5 for both prediction and continuous target. These thresholded metrics should not be described as exclusively strict-equivalence metrics. Degenerate correlations and one-class AP/AUC can be `nan`. Nonfinite predictions/targets are filtered by the extended-metrics helper; check the logs and sample counts when diagnosing unstable training.

`Train_time` measures forward, loss construction, backward and optimizer work with CUDA synchronization. It excludes data preparation/loading, validation/testing, checkpoint and CSV I/O, logging, shuffling and gradient clearing. `Epoch_time` includes more of the surrounding epoch. Neither quantity is total wall-clock time from command launch.

## Ablations

The five variants run independently for EGI and SPP. Their default seed is 0; `all` and `ablations` both select the five variants and skip `full`. The full model can be run explicitly for a matched seed control. The 40-epoch historical shell script is not included in this release; the agreed public protocol uses maximum 500 epochs.

The ablation `summary/ablation_summary.csv` contains one row per variant and seed, rather than a ten-seed mean/std table. EGI adds CKA and EGRD calculated after loading the validation-selected checkpoint, using test pairs with `tt_dis == 0`. CKA is centered linear CKA over paired embeddings; EGRD is mean L2 distance between row-normalized paired embeddings. Neither changes selection or training. SPP has no such representation metrics.

Paper checkpoints and full-result logs were not supplied for this packaging step. Numeric synthetic or short-run outputs must not be substituted for published performance.
