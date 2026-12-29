# Fine-tuning a drafting model (experimental)

NL2Opt includes tools to build a synthetic training corpus, train a LoRA adapter for the drafting model, and compare it with a stock model. This is experimental: Qwen3 8B, the default, remains the recommended drafting model.

## Build the corpus

```bash
python -m src.tuning_data --output tuning/data
```

The corpus builder checks each authored draft with the normal compiler and solver and compares its optimum with an independent calculation. It trains on production, selection, assignment, and transportation problems, and holds out parity and soft-target problems by family. It uses no benchmark inputs. The problems use inline data, so the corpus does not cover file-backed problems.

## Train an adapter

```bash
python -m src.tune_generator --base path/to/hf-checkpoint --train tuning/data/train.jsonl --output tuning/adapter
```

The trainer expects a local Hugging Face checkpoint and a separate CUDA environment with PyTorch, Transformers, PEFT, Accelerate, and bitsandbytes. It saves only the adapter and tokenizer, not a copy of the base weights.

To run the result in Ollama, merge the adapter into the base weights with PEFT, export the merged model to GGUF (for example Q4_K_M with llama.cpp), write a Modelfile that points at the GGUF file and uses the base model's chat template, and install it with `ollama create my-drafter -f Modelfile`.

## Compare with a stock model

```bash
python -m src.tuning_eval --heldout tuning/data/heldout.jsonl --models qwen2.5-coder:7b my-drafter --output comparison.json
```

Both models must already be installed in Ollama. The evaluator reports first-draft compilation and objective agreement separately; objective agreement is not proof of mathematical equivalence. To use the tuned model, pass `--generator-model my-drafter`, or see [Use a fine-tuned model](./self-hosting.md#use-a-fine-tuned-model) for the web app.
