"""Qwen message formatting shared by training, specification and scoring."""

from functools import lru_cache

from .data import ROOT


@lru_cache(maxsize=None)
def prompt(name):
    return (ROOT / "prompts" / f"{name}.txt").read_text(encoding="utf-8")


def text_prompt(name, question, object_ids):
    names = "[" + ", ".join(f'"{obj}"' for obj in object_ids) + "]"
    text = prompt(name).replace("<question>", question).replace("<object_list>", names)
    return f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"


def visual_prompt(name, question, n_images):
    vision = "<|vision_start|><|image_pad|><|vision_end|>" * n_images
    return (
        f"<|im_start|>system\n{prompt(name)}<|im_end|>\n"
        f"<|im_start|>user\n{vision}{question}<|im_end|>\n<|im_start|>assistant\n"
    )


def judge_prompt(question, prediction, answer):
    text = prompt("binary").replace("<question>", question)
    text = text.replace("<vlm_reply>", prediction).replace("<gt_answer>", answer)
    return f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
