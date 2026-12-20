"""Train the compact-formulation generator with a local 4-bit LoRA pilot."""

import argparse
import json
import random
from pathlib import Path
from time import monotonic


def read_records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def train(model_path, dataset, output, *, steps, accumulation, seed):
    import torch
    import torch.nn.functional as functional
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("The 4-bit training pilot needs a working PyTorch CUDA installation.")
    torch.manual_seed(seed)
    rng = random.Random(seed)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    examples = []
    for row in read_records(dataset):
        messages = row["messages"]
        prompt = tokenizer.apply_chat_template(messages[:-1], tokenize=True, add_generation_prompt=True)
        complete = tokenizer.apply_chat_template(messages, tokenize=True)
        if complete[:len(prompt)] != prompt or len(complete) <= len(prompt):
            raise ValueError(f"Assistant boundary mismatch: {row['id']}")
        if len(complete) > 2304:
            raise ValueError(f"Example exceeds the pilot's 2304-token limit: {row['id']}")
        examples.append((complete, len(complete) - len(prompt)))
    if not examples:
        raise ValueError("No training examples.")
    print(f"Prepared {len(examples)} examples, max length {max(len(ids) for ids, _ in examples)}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, device_map={"": 0}, dtype=dtype, attn_implementation="sdpa",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                              bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype),
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    # The large vocabulary matrices are frozen and do not need float32 storage.
    model.get_input_embeddings().to(dtype=dtype)
    model.get_output_embeddings().to(dtype=dtype)
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
                                            lora_dropout=0.05, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()
    model.train()
    optimizer = torch.optim.AdamW([value for value in model.parameters() if value.requires_grad], lr=1e-4)
    output.mkdir(parents=True, exist_ok=True)
    started = monotonic()
    rng.shuffle(examples)
    history = []
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        for sample in range(accumulation):
            index = (step * accumulation + sample) % len(examples)
            if index == 0 and step + sample:
                rng.shuffle(examples)
            ids, target_length = examples[index]
            tokens = torch.tensor([ids], device="cuda")
            with torch.autocast(device_type="cuda", dtype=dtype):
                logits = model(input_ids=tokens, logits_to_keep=target_length + 1).logits[:, :-1]
            # The first logit predicts the first assistant token. Prompt tokens
            # are context only and do not contribute to the loss.
            loss = functional.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(),
                                            tokens[:, -target_length:].reshape(-1))
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite training loss at step {step + 1}")
            (loss / accumulation).backward()
            loss_sum += loss.item()
        optimizer.step()
        entry = {"step": step + 1, "assistant_loss": round(loss_sum / accumulation, 5),
                 "elapsed_seconds": round(monotonic() - started, 1)}
        history.append(entry)
        print(json.dumps(entry), flush=True)
        if (step + 1) % 8 == 0 or step + 1 == steps:
            model.save_pretrained(output)
            tokenizer.save_pretrained(output)
            (output / "training.json").write_text(json.dumps({
                "base_model": str(model_path), "dataset": str(dataset), "examples": len(examples),
                "seed": seed, "accumulation": accumulation, "history": history,
            }, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--accumulation", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.steps < 1 or args.accumulation < 1:
        parser.error("--steps and --accumulation must be positive")
    train(args.base, args.train, args.output, steps=args.steps, accumulation=args.accumulation, seed=args.seed)
