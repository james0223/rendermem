"""Binary LLM Match and task-balanced AI2-THOR reporting."""

import re
from collections import defaultdict
from statistics import mean


def score_record(row, judge):
    if row["error"]:
        return dict(row, verdict=None, score=0)
    verdict = judge(row["question"], row["prediction"], row["answer"])
    text = verdict.strip()
    # Keep the original standalone-integer fallback within the binary score range.
    token = re.search(r"\b([0-9]+)\b", text)
    if not token or token[1] not in ("0", "1"):
        return dict(row, verdict=verdict, score=0, error="invalid judge verdict")
    return dict(row, verdict=verdict, score=int(token[1]))


def summarize(rows):
    """Pool the two visibility splits, then weight each of the four tasks equally."""
    tasks = defaultdict(list)
    by_split = defaultdict(list)
    for row in rows:
        tasks[row["question_type"]].append(row)
        by_split[row["split"]].append(row)

    def stats(group):
        correct = sum(r["score"] for r in group)
        return {
            "correct": correct,
            "total": len(group),
            "invalid": sum(bool(r["error"]) for r in group),
            "accuracy": correct / len(group),
        }

    scores = {name: stats(group) for name, group in tasks.items()}
    acc = {task: s["accuracy"] for task, s in scores.items()}
    report = {
        "questions": len(rows),
        "tasks": scores,
        "splits": {name: stats(group) for name, group in by_split.items()},
    }
    if {"attribute", "count"} <= acc.keys():
        report["object_qa"] = mean([acc["attribute"], acc["count"]])
    if {"visibility", "relative_position"} <= acc.keys():
        report["viewpoint_qa"] = mean([acc["visibility"], acc["relative_position"]])
    if "object_qa" in report and "viewpoint_qa" in report:
        report["macro_avg"] = mean([report["object_qa"], report["viewpoint_qa"]])
    return report
