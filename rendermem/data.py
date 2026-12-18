"""The release contains the QA records and the original observed object IDs."""

import json
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SPLITS = {
    "static": "aithor_static_qa.json",
    "proc_vis": "procthor_visibility_qa.json",
    "robo_vis": "robothor_visibility_qa.json",
    "relative_position": "aithor_relative_position_qa.json",
}
EXPECTED = {
    "static": {"attribute": 480, "count": 120},
    "proc_vis": {"visibility": 180},
    "robo_vis": {"visibility": 180},
    "relative_position": {"relative_position": 180},
}
TRAIN_TASKS = ("attribute", "count", "relative_position", "visibility")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_scenes(split):
    return read_json(DATA / "qa" / SPLITS[split])


def load_objects():
    return read_json(DATA / "objects.json")


def training_split(seed=42, val_ratio=0.1):
    """Shuffle each task separately, preserving the original file order and RNG stream."""
    rng = random.Random(seed)
    train, val = [], []
    for task in TRAIN_TASKS:
        items = read_json(DATA / "train" / f"{task}_dataset_200.json")
        rng.shuffle(items)
        n = int(len(items) * val_ratio)
        val.extend(items[:n])
        train.extend(items[n:])
    rng.shuffle(train)
    return train, val


def target_json(item):
    # Relative position uses "render". Other training files use "output".
    request = item.get("render", item.get("output"))
    return json.dumps({"answer": str(item["answer"]), "to": request["to"], "from": request["from"]})


def check_data():
    """Validate the packaged inputs before downloading models or launching Unity."""
    for name in (
        "oneshot_prompt",
        "binary",
        "need_image",
        "how_to_render_and_what",
        "which_rendering",
        "which_object_surround",
        "which_objects_directional",
        "vqa_directional",
        "vqa_surround",
    ):
        if not (ROOT / "prompts" / f"{name}.txt").read_text(encoding="utf-8").strip():
            raise ValueError(f"Empty prompt: {name}")
    objects = load_objects()
    seen = set()
    for split, expected in EXPECTED.items():
        scenes = load_scenes(split)
        counts = Counter()
        if len(scenes) != 60 or len({s["scene_id"] for s in scenes}) != 60:
            raise ValueError(f"{split} must have 60 distinct scenes")
        for scene in scenes:
            sid = scene["scene_id"]
            seen.add(sid)
            names = objects[sid]
            if not names or len(names) != len(set(names)):
                raise ValueError(f"Missing or duplicate object IDs in {sid}")
            if split == "proc_vis" and not sid.isdecimal():
                raise ValueError(f"Expected a ProcTHOR train index, got {sid}")
            pairs = scene["qa_pairs"]
            if not pairs or len({q["id"] for q in pairs}) != len(pairs):
                raise ValueError(f"Check question IDs in {split}/{sid}")
            for q in pairs:
                if not q["question"] or not q["answer"] or q["action"]["interaction"] != "none":
                    raise ValueError(f"Invalid question in {split}/{sid}")
                counts[q["question_type"]] += 1
        if counts != expected:
            raise ValueError(f"Unexpected counts in {split}: {counts}")
        print(f"{split}: {len(scenes)} scenes, {sum(counts.values())} questions")
    if len(seen) != 180 or seen != objects.keys():
        raise ValueError("Scene index does not match the QA files")
    train, val = training_split()
    for rows, expected_size in [(train, 180), (val, 20)]:
        if Counter(row["question_type"] for row in rows) != dict.fromkeys(
            TRAIN_TASKS, expected_size
        ):
            raise ValueError("Unexpected per-task training split")
        for row in rows:
            target = json.loads(target_json(row))
            allowed = set(row["object_list"]) | {"", "surround"}
            if target["to"] not in allowed or target["from"] not in allowed:
                raise ValueError(f"Invalid training target: {target}")
    print(
        f"{len(seen)} distinct scenes, 1140 questions, {len(train)} train / {len(val)} validation"
    )
