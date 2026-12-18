"""Run RenderMem on the AI2-THOR benchmark and score answers with Qwen3."""

import argparse
import gc
import json
from datetime import datetime
from pathlib import Path

from rendermem.data import SPLITS, check_data, load_objects, load_scenes, read_json
from rendermem.metrics import score_record, summarize
from rendermem.pipeline import answer


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument(
        "--check-data", action="store_true", help="Validate local files without a GPU"
    )
    stage.add_argument(
        "--check-render", action="store_true", help="Render nine test images without Qwen"
    )
    stage.add_argument(
        "--predict-only", action="store_true", help="Save predictions and skip the judge"
    )
    stage.add_argument(
        "--score-only", action="store_true", help="Score a completed run in --output"
    )
    parser.add_argument("--pretrained", action="store_true", help="Use the original Qwen weights")
    parser.add_argument("--steps", type=int, choices=(1, 2, 3), default=1, help="Specifier queries")
    parser.add_argument(
        "--adapter",
        type=Path,
        help="Local LoRA directory from train.py (default: checkpoints/adapter)",
    )
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--judge", default="Qwen/Qwen3-8B")
    parser.add_argument("--splits", nargs="+", choices=list(SPLITS), default=list(SPLITS))
    parser.add_argument("--limit-scenes", type=int, help="Use the first N scenes per split")
    parser.add_argument("--render-gpu", type=int, default=0, help="AI2-THOR graphics device")
    parser.add_argument(
        "--save-views", action="store_true", help="Keep the rendered evidence as PNGs"
    )
    parser.add_argument("--blur", type=float, default=0.0, help="Gaussian blur level in [0, 1]")
    parser.add_argument(
        "--ghost", action="store_true", help="Blend two shifted copies of each frame"
    )
    parser.add_argument(
        "--perturb", type=float, default=0.0, help="Object localization noise in [0, 1]"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="Run directory (default: results/<timestamp>)")
    args = parser.parse_args(argv)
    if args.steps != 1 and not args.pretrained:
        parser.error("The trained specifier uses one query. Use --pretrained for --steps 2 or 3.")
    if args.adapter and args.pretrained:
        parser.error("Choose either --pretrained or --adapter.")
    if args.limit_scenes is not None and not 1 <= args.limit_scenes <= 60:
        parser.error("--limit-scenes must be in [1, 60].")
    if len(set(args.splits)) != len(args.splits):
        parser.error("Each split can be selected once.")
    if not (0 <= args.perturb <= 1 and 0 <= args.blur <= 1):
        parser.error("--blur and --perturb must be in [0, 1].")
    if args.score_only and args.output is None:
        parser.error("--score-only requires the original --output directory.")
    if not args.pretrained:
        args.adapter = args.adapter or Path("checkpoints/adapter")
    if args.output is None:
        args.output = Path("results") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    return args


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")


def check_render(args):
    from rendermem.scene import open_scene

    sid = "FloorPlan201_physics"
    with open_scene(sid, load_objects()[sid], args) as scene:
        views = scene.surround(["Book_0"]) + scene.directional("DeskLamp_0", "FloorLamp_0")
        for i, view in enumerate(views):
            view.save(args.output / f"view_{i}.png")
    print(f"Wrote {len(views)} images to {args.output}")


def predict(args, agent, houses):
    from tqdm import tqdm

    from rendermem.scene import open_scene, scene_source

    objects = load_objects()
    # Publish predictions.jsonl only after all selected questions have been processed.
    partial = args.output / "predictions.partial.jsonl"
    with partial.open("x", encoding="utf-8") as output:
        for split in args.splits:
            scenes = load_scenes(split)[: args.limit_scenes]
            for group in tqdm(scenes, desc=split):
                sid = group["scene_id"]
                source = scene_source(split, sid, houses)
                with open_scene(source, objects[sid], args) as scene:
                    for q in group["qa_pairs"]:
                        save_dir = None
                        if args.save_views:
                            save_dir = args.output / "views" / split / sid / str(q["id"])
                        reply = answer(q["question"], scene, agent, args.steps, save_dir)
                        row = {"split": split, "scene_id": sid, **q, **reply}
                        output.write(json.dumps(row, ensure_ascii=False) + "\n")
                    output.flush()
    partial.rename(args.output / "predictions.jsonl")


def score(directory, judge, judge_name):
    from tqdm import tqdm

    with (directory / "predictions.jsonl").open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    scored = []
    partial = directory / "scores.partial.jsonl"
    with partial.open("w", encoding="utf-8") as output:
        for row in tqdm(records, desc="Binary LLM Match"):
            result = score_record(row, judge)
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
            scored.append(result)
    partial.replace(directory / "scores.jsonl")
    report = summarize(scored)
    report["judge"] = judge_name
    write_json(directory / "summary.json", report)
    print(json.dumps(report, indent=2))


def main():
    args = arguments()
    if args.check_data:
        check_data()
        return
    if args.check_render:
        args.output.mkdir(parents=True, exist_ok=False)
        check_render(args)
        return
    if args.score_only:
        if not (args.output / "predictions.jsonl").is_file():
            raise SystemExit(f"No completed predictions in {args.output}")
        args.seed = read_json(args.output / "run.json")["seed"]
    elif args.adapter is not None:
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            if not (args.adapter / name).is_file():
                raise SystemExit(
                    f"Missing {args.adapter / name}. Run 'python train.py' first, "
                    "point --adapter to a locally trained adapter, or use --pretrained."
                )

    import torch
    from rendermem.models import Agent, Judge, seed_everything

    if not torch.cuda.is_available():
        raise SystemExit("Use a CUDA-enabled environment. --check-data runs on CPU.")
    seed_everything(args.seed)
    print(f"Run directory: {args.output}")
    if not args.score_only:
        args.output.mkdir(parents=True, exist_ok=False)
        from importlib.metadata import version

        versions = {
            pkg: version(pkg) for pkg in ("torch", "transformers", "peft", "ai2thor", "prior")
        }
        write_json(args.output / "run.json", {**vars(args), "packages": versions})
        houses = None
        if "proc_vis" in args.splits:
            import prior

            houses = prior.load_dataset("procthor-10k")
        predict(args, Agent(args.model, args.adapter), houses)
        if args.predict_only:
            return
        # Release the agent before loading the judge to reduce peak GPU usage.
        del houses
        gc.collect()
        torch.cuda.empty_cache()
    score(args.output, Judge(args.judge), args.judge)


if __name__ == "__main__":
    main()
