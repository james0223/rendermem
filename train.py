"""Train the single-query RenderMem specifier on the included synthetic records."""

import argparse
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset

from rendermem.data import ROOT, target_json, training_split
from rendermem.prompts import text_prompt


class OneshotSFTDataset(Dataset):
    """Prompt tokens are masked out of the loss; only the JSON reply (+ end token) is learned."""

    def __init__(self, samples, tokenizer, max_length):
        self.examples = []
        num_truncated = 0

        for item in samples:
            prompt = text_prompt("oneshot_prompt", item["question"], item["object_list"])
            target = target_json(item) + "<|im_end|>"

            prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
            target_ids = tokenizer(target, add_special_tokens=False)["input_ids"]

            input_ids = prompt_ids + target_ids
            labels = [-100] * len(prompt_ids) + target_ids

            if len(input_ids) > max_length:
                num_truncated += 1
                input_ids = input_ids[:max_length]
                labels = labels[:max_length]

            self.examples.append({"input_ids": input_ids, "labels": labels})

        if num_truncated > 0:
            print(f"WARNING: {num_truncated} examples truncated to {max_length} tokens")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


class CausalLMCollator:
    def __init__(self, pad_token_id):
        self.pad_token_id = pad_token_id

    def __call__(self, batch):
        batch_max_len = max(len(ex["input_ids"]) for ex in batch)

        input_ids, labels, attention_mask = [], [], []
        for ex in batch:
            pad_len = batch_max_len - len(ex["input_ids"])
            input_ids.append(ex["input_ids"] + [self.pad_token_id] * pad_len)
            labels.append(ex["labels"] + [-100] * pad_len)
            attention_mask.append([1] * len(ex["input_ids"]) + [0] * pad_len)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


def find_lora_target_modules(model):
    """Collect LM attention/MLP projections, excluding the vision tower and lm_head."""
    proj_names = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    target_modules = []

    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        if "visual" in name or "lm_head" in name:
            continue
        if name.split(".")[-1] in proj_names:
            target_modules.append(name)

    assert target_modules, "No LoRA target modules found in the language model"
    return target_modules


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "overrides", nargs="*", help="YAML overrides, e.g. train.batch_size=1 train.grad_accum=40"
    )
    args = parser.parse_args()

    from omegaconf import OmegaConf
    from peft import LoraConfig, get_peft_model
    from transformers import (
        AutoProcessor,
        EarlyStoppingCallback,
        Qwen2_5_VLForConditionalGeneration,
        Trainer,
        TrainingArguments,
    )

    cfg = OmegaConf.load(ROOT / "train.yaml")
    OmegaConf.set_struct(cfg, True)
    cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(args.overrides))
    print(OmegaConf.to_yaml(cfg))
    if not torch.cuda.is_available():
        raise SystemExit("Training requires CUDA.")
    adapter_dir = Path(cfg.save.output_dir) / "adapter"
    if adapter_dir.exists():
        raise SystemExit(
            f"{adapter_dir} exists. Select a new save.output_dir to keep this adapter."
        )
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)

    train_samples, val_samples = training_split(cfg.seed, cfg.data.val_ratio)
    print(f"{len(train_samples)} training and {len(val_samples)} validation records")
    processor = AutoProcessor.from_pretrained(cfg.model.path)
    tokenizer = processor.tokenizer
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        cfg.model.path,
        torch_dtype=dtype,
    )
    model.config.use_cache = False

    if cfg.train.gradient_checkpointing:
        model.enable_input_require_grads()

    lora_config = LoraConfig(
        r=cfg.lora.r,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=find_lora_target_modules(model),
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_dataset = OneshotSFTDataset(train_samples, tokenizer, cfg.data.max_length)
    val_dataset = OneshotSFTDataset(val_samples, tokenizer, cfg.data.max_length)
    collator = CausalLMCollator(pad_token_id=tokenizer.pad_token_id)

    training_args = TrainingArguments(
        output_dir=cfg.save.output_dir,
        num_train_epochs=cfg.train.epochs,
        per_device_train_batch_size=cfg.train.batch_size,
        per_device_eval_batch_size=cfg.train.batch_size,
        gradient_accumulation_steps=cfg.train.grad_accum,
        learning_rate=float(cfg.train.lr),
        lr_scheduler_type=cfg.train.lr_scheduler,
        warmup_ratio=cfg.train.warmup_ratio,
        weight_decay=cfg.train.weight_decay,
        bf16=(dtype == torch.bfloat16),
        fp16=(dtype == torch.float16),
        gradient_checkpointing=cfg.train.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False}
        if cfg.train.gradient_checkpointing
        else None,
        logging_steps=cfg.train.logging_steps,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=cfg.save.save_total_limit,
        load_best_model_at_end=cfg.train.early_stopping.enabled,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=cfg.seed,
        remove_unused_columns=False,
        report_to="none",
    )

    callbacks = []
    if cfg.train.early_stopping.enabled:
        callbacks.append(
            EarlyStoppingCallback(
                early_stopping_patience=cfg.train.early_stopping.patience,
                early_stopping_threshold=float(cfg.train.early_stopping.threshold),
            )
        )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collator,
        callbacks=callbacks,
    )
    trainer.train()

    model.save_pretrained(adapter_dir)
    OmegaConf.save(cfg, Path(cfg.save.output_dir) / "train.yaml")
    print(f"Saved adapter to {adapter_dir}. Best checkpoint: {trainer.state.best_model_checkpoint}")


if __name__ == "__main__":
    main()
