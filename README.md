# Reliability-Aware Twin Contrastive Learning with Noisy Labels (CS 8267 course project)

Team: Shemonti Barua, Jubayer Hossain, Arpita Paul.

## Quick start
Needs Linux, conda and one NVIDIA GPU (about 19 GB memory for the default batch 256).
```bash
# 1. clone
git clone https://github.com/ShemontiBarua/reliability-aware-tcl.git
cd reliability-aware-tcl

# 2. environment (Python 3.10, torch 2.1.2 + CUDA 11.8)
conda create -y -n tcl_env python=3.10
conda activate tcl_env
pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt "numpy<2" scikit-learn scipy pyyaml matplotlib

# 3. torch_clustering (separate repo by the TCL authors, not included here)
git clone --depth 1 https://github.com/Hzzone/torch_clustering tmp && mv tmp/torch_clustering . && rm -rf tmp

# 4. download CIFAR-10 and CIFAR-100 into ./data
python -c "import torchvision as tv; tv.datasets.CIFAR10('data', download=True); tv.datasets.CIFAR100('data', download=True)"

# 5. run one 3-epoch demo on GPU 0 (about 3 minutes)
bash configs/demo/run_demo.sh 0 configs/demo/demo_temporal.yml
```
The noisy labels and train/val splits we used are already in `labels/`. If your CIFAR data is somewhere
else, use `DATA_DIR=/path/to/data bash configs/demo/run_demo.sh ...`. Other demos: `demo_dual.yml`,
`demo_weighted.yml`. Full instructions: [`README_AML.md`](README_AML.md).

This repository is built on the official code of **TCL** (Huang et al., *Twin Contrastive Learning with
Noisy Labels*, CVPR 2023, https://github.com/Hzzone/TCL, upstream commit `86fc890`). All credit for the
original method and code goes to its authors; the original README follows below. Our changes are on top,
in separate commits:

| Modification | File |
|---|---|
| 3.1 Temporal smoothing of the clean-score w_i | `models/tcl/temporal_confidence.py` |
| 3.2 Two-signal (prototype + classifier) noise detector, and its v2 variants | `models/tcl/dual_signal_noise_detector.py`, `models/tcl/dual_signal_v2.py` |
| 3.3 Confidence-based negative-pair weighting | `models/tcl/weighted_contrastive_loss.py` |

- What we changed, how to run, and how we checked each modification: [`README_AML.md`](README_AML.md)
- Final results (5 methods × 5 settings × 3 seeds = 75 runs): [`results/grid/GRID_RESULTS.md`](results/grid/GRID_RESULTS.md)
- Tuning reports and plots: [`results/`](results/)
- Short 3-epoch demos: [`configs/demo/`](configs/demo/)

---

## Twin Contrastive Learning with Noisy Labels

This repo provides the official PyTorch implementation of our [TCL](https://arxiv.org/abs/2303.06930) accepted by **CVPR 2023**.

We have built new state-of-the-art performance on several benchmarked datasets.

> Twin Contrastive Learning with Noisy Labels <br>
> https://arxiv.org/abs/2303.06930 <br>
> Abstract: Learning from noisy data is a challenging task that significantly degenerates the model performance. In this paper, we present TCL, a novel twin contrastive learning model to learn robust representations and handle noisy labels for classification. Specifically, we construct a Gaussian mixture model (GMM) over the representations by injecting the supervised model predictions into GMM to link label-free latent variables in GMM with label-noisy annotations. Then, TCL detects the examples with wrong labels as the out-of-distribution examples by another two-component GMM, taking into account the data distribution. We further propose a cross-supervision with an entropy regularization loss that bootstraps the true targets from model predictions to handle the noisy labels. As a result, TCL can learn discriminative representations aligned with estimated labels through mixup and contrastive learning. Extensive experimental results on several standard benchmarks and real-world datasets demonstrate the superior performance of TCL. In particular, TCL achieves 7.5% improvements on CIFAR-10 with 90% noisy label -- an extremely noisy scenario.

**If you found this code helps your work, do not hesitate to cite my paper or star this repo!**

### Introduction

The detail implementations and the results can be found in `models/tcl`, and in the following table 2, respectively.

##### EM Framework

![](imgs/framework.png)

##### Main Results

![](imgs/results.png)

### Training

#### Install requirements
```shell
git clone --depth 1 https://github.com/Hzzone/torch_clustering tmp && mv tmp/torch_clustering . && rm -rf tmp
```

```shell
pip install -r requirements.txt
```

#### Training Commands
The config files are in `models/tcl/configs/`, just run the following command:
```shell
export CUDA_VISIBLE_DEVICES=0,1,2,3 # use the first 4 GPUs
torchrun --master_port 17675 --nproc_per_node=4 main.py models/tcl/configs/cifar100_90_prer18.yml
```

We can also enable the WANDB to visualize the training!

Set the `wandb` parameters to true, and login to wandb.ai:
```shell
wandb login xxx
```

#### Download the pretrained models and training logs

The pretrained models can be saved by setting `save_checkpoints` to `true`.

Some training logs can be found in:
* [Google Drive](https://drive.google.com/drive/folders/1pOA5UPD4jiccW6ySDJqmJj3i6uph00nf?usp=sharing)
* [Baidu Disk](https://pan.baidu.com/s/1_K1PdFue9FtFXO2wbCzuBg?pwd=uhpe)

### Citation

If you found this code or our work useful please cite us:

```bibtex
@inproceedings{huang2023twin,
  title={Twin Contrastive Learning with Noisy Labels},
  author={Huang, Zhizhong and Zhang, Junping and Shan, Hongming},
  booktitle={CVPR},
  year={2023}
}
```
