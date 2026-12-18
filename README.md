# RenderMem

Training and evaluation code for **RenderMem: Rendering as a Spatial Memory Read** on iTHOR, RoboTHOR, and ProcTHOR.

## Setup

Use Linux with an NVIDIA GPU, a CUDA 12.8-compatible driver, and Vulkan support.

```bash
conda env create -f environment.yml
conda activate rendermem
git lfs install
python evaluate.py --check-data
```

## Train and evaluate

```bash
python train.py
python evaluate.py
```

Training uses [train.yaml](train.yaml) and saves the LoRA adapter to `checkpoints/adapter/`. Evaluation loads it automatically, runs all 1,140 questions, and writes scores to `results/<timestamp>/summary.json`.

Run `python evaluate.py --help` for more options.
