"""Local Qwen inference. The agent and judge can run in separate passes."""

import random
from pathlib import Path

import numpy as np
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    AutoTokenizer,
    Qwen2_5_VLForConditionalGeneration,
)

from .prompts import judge_prompt


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class Agent:
    def __init__(self, model_id, adapter=None):
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, torch_dtype="auto", device_map="auto"
        )
        if adapter is not None:
            from peft import PeftModel

            local_path = Path(adapter).resolve(strict=True)
            self.model = PeftModel.from_pretrained(
                self.model, str(local_path), local_files_only=True
            ).merge_and_unload()
        self.model.eval()

    @torch.inference_mode()
    def __call__(self, text, images=None):
        inputs = self.processor(
            text=[text], images=images, videos=None, padding=True, return_tensors="pt"
        ).to(self.model.device)
        ids = self.model.generate(**inputs, max_new_tokens=100, do_sample=False)
        return self.processor.batch_decode(
            ids[:, inputs.input_ids.shape[1] :],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]


class Judge:
    def __init__(self, model_id):
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype="auto", device_map="auto"
        ).eval()

    @torch.inference_mode()
    def __call__(self, question, prediction, answer):
        text = judge_prompt(question, prediction, answer)
        inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        ids = self.model.generate(**inputs, max_new_tokens=100, do_sample=False)
        reply = ids[0, inputs.input_ids.shape[1] :].tolist()
        # Skip any tokens up to the last Qwen3 </think> marker.
        if 151668 in reply:
            reply = reply[len(reply) - reply[::-1].index(151668) :]
        return self.tokenizer.decode(reply, skip_special_tokens=True).strip("\n")
