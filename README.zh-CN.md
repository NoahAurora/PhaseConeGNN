# PhaseConeGNN 匿名复现仓库

本仓库包含 PhaseConeGNN 主模型、等效门识别（EGI）/SPP 两项任务及五项消融实验。直接训练仅提供 `--task_type eq`（等效门识别）和 `--task_type prob`（SPP）两个选项。模型与两项任务的训练逻辑保留，训练入口及日志已统一为这两个任务；新增统一配置、启动脚本、数据检查和验证说明。完整说明见 [English README](README.md)。

**当前状态：**已包含代码及固定数据划分，处理后数据可从 [Hugging Face](https://huggingface.co/datasets/Noah0519/AIGdataset) 公开下载；服务器原始环境导出、论文预训练权重和完整结果日志仍待作者补充。合成数据自检可以独立运行，但不能作为论文指标已复现的证据。

## 环境

论文记录为 Ubuntu 22.04.5、A800、CUDA 11.8、Python 3.10.20、PyTorch 2.0.1+cu118。以下辅助依赖版本是为发布包明确指定的安装方案，不是从服务器导出的历史锁文件。

```bash
conda create -n phaseconegnn python=3.10.20 -y
conda activate phaseconegnn
python -m pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements-paper.txt
```

仅需 CPU 时将 PyTorch 安装源末尾的 `cu118` 换成 `cpu`。本主模型不依赖 PyG、torch-scatter 或 torch-sparse。

## 无需真实数据的自检

从仓库根目录执行；Python 命令同时适用于 Linux 和 Windows：

```bash
python -m unittest discover -s tests -v
python scripts/self_check.py
```

自检在人工构造的小图上执行 2 个主模型任务和 10 个消融任务，检查训练、验证、最佳模型重载、测试输出。此处人工标签仅用于检查代码接口。加 `--work-dir runs/synthetic_check` 可保留日志。

## 准备真实数据

数据集下载地址：[Hugging Face / AIGdataset](https://huggingface.co/datasets/Noah0519/AIGdataset)。进入 **Files and versions**，下载 `AIGDataset.zip` 并解压。将 `--data-root` 指向直接包含 `split/`、`npz/` 和各图目录的那一层；如果解压后还有外层文件夹，请继续进入，直到找到这三个部分。使用本仓库提供的固定划分，具体格式见 [数据说明](docs/DATA.md)。

```bash
python scripts/check_data.py --data-root "/path/to/ForgeEDA_proxy_processed" --install-splits
```

使用随仓库保存的 `0.05-0.05-0.9__full` 划分：训练 4,157、验证 4,157、测试 74,841 个图。检查脚本不会覆盖已存在且不同的划分。SPP 不需要 `labels.npz`，可加 `--task spp`；EGI 必须提供配套的标签归档。

## 冒烟测试、主实验与消融实验

```bash
python scripts/run.py --mode smoke --task both --backend cpu --data-root "/path/to/ForgeEDA_proxy_processed"
python scripts/run.py --mode main --task egi --backend cuda --device 0 --data-root "/path/to/ForgeEDA_proxy_processed"
python scripts/run.py --mode main --task spp --backend cuda --device 0 --data-root "/path/to/ForgeEDA_proxy_processed"
python scripts/run.py --mode ablation --task egi --backend cuda --device 0 --data-root "/path/to/ForgeEDA_proxy_processed"
python scripts/run.py --mode ablation --task spp --backend cuda --device 0 --data-root "/path/to/ForgeEDA_proxy_processed"
```

所有论文配置集中在 [configs/paper.json](configs/paper.json)：5 层、128 维、3 维 one-hot、不追加 EDA 特征、学习率 0.001、权重衰减 0.0001、dropout 0.05、每 128 个图累积梯度、最高 500 epochs、patience 40。主实验默认 seeds 0–9，消融默认 seed 0。两项任务独立训练；EGI 默认启用反向传播分支，SPP 默认关闭该分支。这里的“反向”指逻辑锥消息方向，所有模型均进行梯度反向传播。

`--mode smoke` 仅使用每个划分的第一个图、2 epochs。EGI 仍会读取完整的大标签归档；可先用 `--task spp` 检查真实数据通路。

每次启动创建新的 `runs/<模式>_<时间>/`，保存 `run_manifest.json`、结果 CSV、日志和 checkpoint。加 `--dry-run` 只查看命令。加 `--output-dir 路径` 可指定新的输出目录。启动器会拒绝复用已有目录，避免冒烟测试覆盖正式结果。

消融默认执行五项变体，完整模型可显式指定 `--variant full`。完整列表见英文 README。消融采用逐 seed 的结果表，不自动生成十次均值；默认单 seed 消融与十 seed 主实验的统计口径不同，应在论文中明确说明。

## 复现边界

最低验证 MAE 的 checkpoint 用于最终测试，测试集不参与模型选择。主实验汇总为均值和样本标准差。更多指标、计时和缓存行为见 [实验协议](docs/PROTOCOL.md)。

验证状态见 [docs/VALIDATION.md](docs/VALIDATION.md)。当前未重新执行 A800 上的完整 500 epochs、十 seed 训练；不能据本次代码整理宣称已复现论文精度。数据授权、代码许可证、引用信息和最终论文结果仍需作者核对补齐。
