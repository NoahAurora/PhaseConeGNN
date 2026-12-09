# Processed data contract

The loader consumes the processed ForgeEDA proxy dataset already used by the experiment. This release does not supply or claim an end-to-end raw RTL-to-dataset pipeline. The processed data archive is available at [Hugging Face / AIGdataset](https://huggingface.co/datasets/Noah0519/AIGdataset). Preprocessing provenance and dataset redistribution terms should accompany the dataset release.

## Download and extraction

1. Open [the dataset file list](https://huggingface.co/datasets/Noah0519/AIGdataset/tree/main) and download `AIGDataset.zip`.
2. Extract the archive to a writable location.
3. Locate the directory directly containing `split/`, `npz/`, and the individual graph folders. Use that directory as `--data-root`, rather than the archive path or an enclosing extraction directory.
4. From the source repository root, run the command below to validate the layout and install the repository's fixed split files if missing. Existing different split files are not overwritten.

```bash
python scripts/check_data.py --data-root "/path/to/ForgeEDA_proxy_processed" --install-splits
```

For SPP-only checks, append `--task spp`. EGI requires the matching `npz/labels.npz` archive. The public hosting URL exposes the dataset account name; it is not an anonymized access endpoint.

## Files

- `signed_edge.csv`: numeric rows `source_id,destination_id,sign`, without a header. Positive values become sign +1, all other values become -1 in the original loader; supply +1/-1. An edge points from a source gate to a destination gate.
- `node-feat.csv`: numeric rows without a header. For two or more columns, column 2 is interpreted as the gate-type ID; for one column, that column is used. The paper one-hot encoder accepts IDs 0, 1 and 2. Raw row position is the original node ID used for remapping. Preserve the released dataset's gate encoding; its semantic ID definitions must be confirmed with the data publisher.
- `prob.csv`: one floating-point node probability per raw row, whitespace-delimited (one value per line works), no header. Its length must agree with the node feature rows. These values are SPP supervision; this file is currently read even for EGI.
- `npz/labels.npz`: NumPy archive containing the object key `labels`. `archive['labels'].item()` is a dictionary keyed by graph directory name. Each graph entry contains `tt_pair_index` with shape `[P,2]` in original node IDs and `tt_dis` with shape `[P]`. The code forms `eq_sim = 1 - tt_dis` for EGI. `tt_dis == 0` selects strict pairs for the representation diagnostics. The pair array and distances must have the same order and length, with valid IDs. The archive uses NumPy object deserialization (`allow_pickle=True`); use the author-provided dataset.

The exact probability-simulation and pair-label generation settings are not reconstructed here. The small fixtures in `scripts/self_check.py` illustrate serialization only.

## Node IDs and caches

Every node must occur in an edge. The loader builds the node mapping in first-edge-occurrence order and expects its size to equal the raw node count. Original IDs should index the feature/probability rows; disconnected/isolated or sparse row IDs need compatible preprocessing before use. It writes `processed/node_id_map.json` and graph-side-information caches under each graph. Keep the dataset writable. After changing raw data, use fresh processed directories; existing caches are not a substitute for raw-data identity checks.

Graph-side caches are built by default even with `--use_eda_feat 0`; the paper launch configuration preserves this server behavior. One-hot model input remains three-dimensional. The five optional EDA feature channels are not enabled by this release's paper configuration.

## Split identity

The lists under `data/splits/0.05-0.05-0.9__full` preserve the supplied byte content and graph order. `manifest.json` records each file hash and graph count. `train.py` combines hashes by feeding, for train/valid/test in that order, the split name, a NUL byte, the original file bytes, and another NUL byte into SHA-256. Reformatting line endings changes the digest. The supplied lists use LF endings.

The split checker detects graph identifier overlap; it does not establish independence at the parent RTL design or project level. A stronger design-level isolation claim would need additional metadata and an independently specified split.

EGI reads the complete approximately 1.4 GB `labels.npz` dictionary and caches it in memory. Unpacked memory can be substantially larger. Training and validation samples reside on the selected device; test graphs are loaded one at a time. `graphs.npz` and `pi_edges.npz` present in some dataset distributions are not consumed by this standalone loader.

## Publishing the data

Graph files and pair labels are hosted separately from GitHub source in the [public Hugging Face dataset](https://huggingface.co/datasets/Noah0519/AIGdataset). Keep the downloaded archive and its version/checksum with the experiment records. Dataset license/redistribution terms, preprocessing provenance and citation metadata still require author confirmation. The fixed split files are supplied in this source repository.
