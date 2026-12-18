# RenderMem

**RenderMem: Rendering as a Spatial Memory Read**  
JooHyun Park and HyeongYeop Kang

RenderMem answers a question from the observed object list or requests a view of the scene. For example, given *“Is the TV visible from the bed?”*, the specifier can return

```json
{"answer": "need rendering", "to": "Television_0", "from": "Bed_0"}
```

The renderer places a camera on the bed's bounding sphere, temporarily hides the bed, and looks toward the TV. The same model then answers the question from the rendered image.

This release covers the **RenderMem** results on iTHOR, RoboTHOR and ProcTHOR, including the query-count ablation and simulated perturbations. It contains the 1,140 evaluation questions, the observed object IDs for 180 scenes, 800 synthetic training records, and the original prompts. It renders views on demand. Other methods and real-world scene experiments are outside this release.

## 1. Create the Conda environment

Use Linux x86-64 with an NVIDIA GPU, a driver compatible with the CUDA 12.8 PyTorch wheels, and working Vulkan graphics for AI2-THOR CloudRendering. Run all commands from the directory containing this README.

```bash
conda env create -f environment.yml
conda activate rendermem
git lfs version
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python evaluate.py --check-data
python -m unittest discover -s tests -v
```

The CUDA check should print `True`. The data check uses only Python's standard library and should end with `180 distinct scenes, 1140 questions, 720 train / 80 validation`. The tests use scripted replies and synthetic frames.

Training and evaluation fetch the public Qwen models on first use. Rendering fetches the AI2-THOR build on first use. The `proc_vis` split also loads `prior.load_dataset("procthor-10k")` and uses the **train** indices stored in the QA file. Enable Git LFS with `git lfs install` if it is not configured. No API key or experiment-tracking account is required.

## 2. Try a single scene (optional)

First check the renderer without loading a language model. Expect eight views of a book and one view from the desk lamp toward the floor lamp.

```bash
python evaluate.py --check-render --output results/render-test
```

Then run the first 10 iTHOR questions with the pretrained model. This command needs no adapter. It saves images when the model requests visual evidence.

```bash
python evaluate.py --pretrained --splits static --limit-scenes 1 \
  --save-views --output results/quickstart
```

Use a fresh output directory for each run. Omitting `--output` creates a timestamped directory under `results/`. For multi-GPU machines, select the model device with `CUDA_VISIBLE_DEVICES` and the AI2-THOR graphics device with `--render-gpu` (default 0).

## 3. Train RenderMem and evaluate all four splits

Train the LoRA adapter locally using the 800 synthetic records in [data/train](data/train). The trained RenderMem weights are not distributed. Run these commands in order.

```bash
python train.py
python evaluate.py --output results/tuned
```

[train.py](train.py) restores the best validation checkpoint and saves the adapter to `checkpoints/adapter/`. [evaluate.py](evaluate.py) loads it from that directory by default. Reuse the same adapter for the robustness experiments in Section 4.

[train.yaml](train.yaml) specifies seed 42, a stratified 720/80 split, LoRA rank 16, alpha 32, dropout 0.05 and a learning rate of 1e-4. Only the JSON reply and its end token contribute to the loss. The paper run selected step 54 and stopped after six epochs. Your run may select a different step.

The agent uses `Qwen/Qwen2.5-VL-7B-Instruct`. **The fine-tuned run merges LoRA once and uses the same weights for specification and visual answering.** Only specification is supervised during training. The independent binary judge uses `Qwen/Qwen3-8B` with thinking disabled. Both models use greedy decoding with a 100-token limit. They run in sequence to reduce peak GPU memory. Use `--model` and `--judge` to supply local model directories.

### Optional low-memory training

On one GPU, reduce the micro-batch size and increase gradient accumulation to keep the effective batch size at 40. If you change `save.output_dir`, pass the resulting local adapter directory to each fine-tuned evaluation with `--adapter`.

```bash
python train.py train.batch_size=1 train.grad_accum=40 save.output_dir=checkpoints/retrained
python evaluate.py --adapter checkpoints/retrained/adapter --output results/retrained
```

## 4. Select experiments

| Split for `--splits` | Environment | Questions | Tasks |
| --- | --- | ---: | --- |
| `static` | iTHOR | 600 | 480 attribute, 120 count |
| `proc_vis` | ProcTHOR | 180 | Visibility |
| `robo_vis` | RoboTHOR | 180 | Visibility |
| `relative_position` | iTHOR | 180 | Left/right position |

The two iTHOR splits share the same 60 scenes. [data/objects.json](data/objects.json) records which instances were observed during exploration. Runtime metadata supplies bounding boxes and instance order. Object-centric requests use eight 386 × 386 views at 30° elevation with a 60° vertical field of view. Directional requests use one view.

**Query decomposition (Table 2)**

```bash
for steps in 1 2 3; do
  python evaluate.py --pretrained --steps "$steps" --output "results/pretrained-$steps"
done
```

The step count applies to specification. Direct answers can finish early. Visual questions add one answering call. The tuned model uses one specification query.

**Robustness (Figure 3)**

```bash
# Run the clean result in Section 3 once for the shared zero-noise point.
for level in 0.2 0.4 0.6 0.8 1.0; do
  python evaluate.py --perturb "$level" --output "results/perturb-$level"
  python evaluate.py --blur "$level" --output "results/blur-$level"
done
for level in 0.0 0.2 0.4 0.6 0.8 1.0; do
  python evaluate.py --blur "$level" --ghost --output "results/ghost-$level"
done
```

**Run prediction and scoring separately**

```bash
python evaluate.py --splits proc_vis robo_vis relative_position \
  --predict-only --output results/viewpoint
python evaluate.py --score-only --output results/viewpoint
```

Scoring reads completed predictions and can be repeated without rendering. Re-scoring replaces the score files in that directory.

## 5. Read the results

| File | Contents |
| --- | --- |
| `run.json` | Arguments and package versions |
| `predictions.jsonl` | Split, scene and question IDs, ground truth, specifier replies, prediction and any format error |
| `scores.jsonl` | The same records with the raw judge verdict and binary score |
| `summary.json` | Per-task and per-split counts, invalid replies, accuracy and applicable averages |
| `views/` | Evidence grouped by split, scene and question when `--save-views` is enabled |

Invalid model replies and unusable judge verdicts count as zero. The two visibility splits are pooled. `macro_avg` weights attribute, count, visibility and position equally. It is present when all four tasks are represented. Use all four splits without a scene limit for paper comparisons.

**Paper reference scores** (binary LLM Match, rounded to two decimals)

| Configuration | Attribute | Count | Visibility | Position | Macro avg |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pretrained, 1 query | 0.81 | 0.70 | 0.58 | 0.86 | 0.74 |
| Pretrained, 2 queries | 0.82 | 0.78 | 0.62 | 0.90 | 0.78 |
| Pretrained, 3 queries | 0.82 | 0.78 | 0.64 | 0.91 | 0.79 |
| **Fine-tuned, 1 query** | **0.83** | **0.85** | **0.88** | **0.97** | **0.88** |

The summary uses unrounded question scores. Retraining, simulator builds, model revisions and numerical precision can change results. The Conda environment follows the recorded evaluation stack. The paper's training run used a development build of Transformers.

Run `python evaluate.py --help` for all options. If the renderer fails before generating images, verify that Vulkan can see the selected graphics device. If a scene reports missing object IDs, check the AI2-THOR version and ProcTHOR split before interpreting the scores.
