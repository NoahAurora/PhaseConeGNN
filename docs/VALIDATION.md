# Validation status

Packaging checks completed on 2026-12-04. The full CUDA experiment remains a separate verification step.

## Completed checks

| Check | Observed result |
| --- | --- |
| Original-source hashes | 12 original Python files match the supplied experiment files; train.py has the documented EGI/SPP task-interface modification |
| Existing unit tests | 7 passed |
| Synthetic integration | 2 main + 10 ablation runs passed; all 12 checkpoints and finite MAE/RMSE rows verified |
| Real dataset file/split preflight | 83,155 graph folders checked; 4,157 train / 4,157 valid / 74,841 test; no duplicate or cross-split graph IDs |
| Split digest | `ceee8960bd9f26916d5355142682ec91988b62492e7c0c154249e0d4249c0c7c` |
| Real-data SPP smoke | Seed 0, one graph per split, 2 epochs, paper model size; selected checkpoint reloaded and test completed |
| Task interface | Help exposes only `eq` (EGI) and `prob` (SPP); `--task_type tt` is rejected during argument parsing |
| Launcher command preview | Main EGI and both ablation tasks use the explicit 500-epoch configuration and intended seeds |
| Documentation and source scan | Relative Markdown links resolve; inspected release text has no Windows absolute paths, home-directory paths, email addresses or common GitHub token patterns |

The local check environment was Windows 11, Python 3.12.10, PyTorch 2.11.0+cpu, NumPy 2.4.1, SciPy 1.16.1, scikit-learn 1.7.1 and tqdm 4.67.1. CUDA was unavailable. This validates this local environment, not the manuscript environment. The included Linux/Python 3.10 CI workflow has been authored but has not yet run on GitHub.

For the real SPP smoke only, the test graph contained 756 target nodes and yielded MAE **0.09863865** and RMSE **0.11566272** after 2 epochs (best epoch 2, 1,121,896 trainable parameters). These numbers are a short-run diagnostic, not expected paper accuracy and not a hardware-independent acceptance threshold. Local logs and checkpoints are retained outside the release folder.

## Scope

- Original hashes compare the included Python source against the supplied working experiment files; the modified train.py has a separate release hash.
- Existing unit tests cover variant forwards, CKA/EGRD behavior and ablation CSV schema.
- Synthetic CPU integration checks run main EGI/SPP and all five ablations on both tasks, including optimization, checkpoint reload and finite test metrics.
- Dataset validation checks the fixed split and local graph file presence; it does not verify every label or reproduce dataset construction.
- A real-data SPP smoke run checks the supplied dataset with the paper model size on one graph per partition.

No full 500-epoch / ten-seed A800 experiment or reproduction of reported paper accuracy is claimed. Original server dependency versions beyond the manuscript record, original trained paper checkpoints, full paper logs and license/citation metadata remain pending. The dataset download URL was supplied on 2026-12-09 and added to both READMEs and the data guide; archive/layout compatibility was confirmed by the author. The hosted archive has not been downloaded and revalidated during this documentation update.

## Two-task interface recheck

After restricting the interface to EGI/SPP, the 7 unit tests and all 12 synthetic integration runs passed again. All 12 MAE/RMSE result pairs were identical to the pre-change local synthetic run. The help text exposes only eq/prob and the parser rejects the removed task option.
