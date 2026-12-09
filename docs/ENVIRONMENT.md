# Environment provenance

## Manuscript record

The manuscript text in the supplied experiment materials reports:

| Component | Recorded value |
| --- | --- |
| OS | Ubuntu 22.04.5 LTS |
| GPU | NVIDIA A800 |
| CUDA | 11.8 |
| Python | 3.10.20 |
| PyTorch | 2.0.1+cu118 |
| PyTorch Geometric | 2.6.1 |
| torch-scatter | 2.1.2+pt20cu118 |
| torch-sparse | 0.6.18+pt20cu118 |

This table is not a server `pip freeze` or a validation performed during packaging. The standalone PhaseConeGNN source imports PyTorch, NumPy, SciPy, scikit-learn and optional tqdm. The three graph extension packages listed in the manuscript are not required for this release's main model or ablations.

`requirements-paper.txt` pins NumPy, SciPy, scikit-learn and tqdm to an explicit proposed Python 3.10 installation. Their original server versions were not available. PyTorch is installed separately to select CPU or CUDA 11.8 explicitly. `requirements.txt` instead permits newer package versions and must not be described as an exact historical environment lock.

## Recording a real reproduction

The launcher stores package versions, Python version, OS, CUDA runtime and GPU names in each local run manifest. Also retain the server's own environment export and driver details:

```bash
python -m pip freeze > environment.freeze.txt
python -m torch.utils.collect_env > torch_environment.txt
nvidia-smi > nvidia-smi.txt
```

These files describe the machine on which they are run. Review machine paths before publishing them in an anonymous repository. A CPU self-check verifies the training interface and does not establish GPU execution, CUDA memory use, exact numerical agreement or full-training runtime.
