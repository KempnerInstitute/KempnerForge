#!/usr/bin/env python3
"""Generate text from a KempnerForge checkpoint.

Single-GPU script for research and debugging — load a checkpoint, tokenize a
prompt, generate tokens, and print the decoded output.

Usage:
    # Greedy generation from a DCP checkpoint
    uv run python scripts/generate.py configs/train/debug.toml \
        --checkpoint.load_path=checkpoints/step_1000 \
        --data.tokenizer_path=gpt2 \
        --prompt "The Kempner Institute"

    # With sampling parameters
    uv run python scripts/generate.py configs/train/7b.toml \
        --checkpoint.load_path=checkpoints/step_50000 \
        --data.tokenizer_path=meta-llama/Llama-2-7b-hf \
        --prompt "Once upon a time" \
        --max_tokens 256 --temperature 0.8 --top_p 0.9

    # Interactive REPL mode
    uv run python scripts/generate.py configs/train/debug.toml \
        --checkpoint.load_path=checkpoints/step_1000 \
        --data.tokenizer_path=gpt2 \
        --interactive

    # A model trained with model.sliding_window = 128, decoded against a KV cache
    # of 128 slots per layer instead of one of prompt + max_tokens positions
    uv run python scripts/generate.py configs/train/debug.toml \
        --model.sliding_window=128 \
        --checkpoint.load_path=checkpoints/step_1000 \
        --data.tokenizer_path=gpt2 \
        --prompt "The Kempner Institute" --max_tokens 256 --window_cache
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp

from kempnerforge.checkpoint.expert_layout import check_saved_experts
from kempnerforge.checkpoint.manager import drop_derived_model_keys
from kempnerforge.config.loader import load_config
from kempnerforge.config.registry import registry
from kempnerforge.model.generate import generate
from kempnerforge.training.runtime import apply_flash_attention_impl

UNSET_RESUME_PATH = "--checkpoint.resume_path=None"
"""Laid over the command line, so generation ignores ``checkpoint.resume_path``.

That setting names the checkpoint a training run starts from, and the config refuses it beside
``checkpoint.load_path``, which names the checkpoint to generate from; unset here, a training
config that sets it generates unchanged.
"""


def _load_model(config, device, dtype):
    """Build model and load DCP checkpoint weights.

    A checkpoint whose MoE layers hold fewer experts than the model, as one saved with
    expert parallelism before each rank's experts were saved under their global index,
    or hold them in the other expert layout (``model.moe.packed_experts``), is refused (see
    ``check_saved_experts``). A checkpoint that predates a derived
    buffer, such as the sigmoid router's FP32 masters, loads with the buffer derived
    from the loaded state (see ``drop_derived_model_keys``).
    """
    model_builder = registry.get_model(config.model.model_type)
    model = model_builder(config.model).to(device=device, dtype=dtype)

    load_path = config.checkpoint.load_path
    if load_path:
        ckpt_path = Path(load_path)
        if not ckpt_path.exists():
            print(f"Error: checkpoint path does not exist: {ckpt_path}", file=sys.stderr)
            sys.exit(1)

        saved = dcp.FileSystemReader(str(ckpt_path)).read_metadata().state_dict_metadata
        check_saved_experts(model, saved, ckpt_path)
        state_dict = {"model": model.state_dict()}
        drop_derived_model_keys(state_dict["model"], model, saved)
        dcp.load(state_dict, checkpoint_id=str(ckpt_path))
        model.load_state_dict(state_dict["model"])
        print(f"Loaded checkpoint: {ckpt_path}")
    else:
        print("Warning: no checkpoint specified, using random weights", file=sys.stderr)

    return model


def _generate_and_print(model, tokenizer, prompt, args):
    """Tokenize prompt, generate, decode, and print."""
    device = next(model.parameters()).device
    input_ids = tokenizer.encode(prompt, return_tensors="pt").to(device)

    output_ids = generate(
        model,
        input_ids,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        eos_token_id=tokenizer.eos_token_id,
        window_cache=args.window_cache,
    )

    generated_ids = output_ids[0, input_ids.shape[1] :]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

    print(f"\n--- Prompt ---\n{prompt}")
    print(f"\n--- Generated ({len(generated_ids)} tokens) ---\n{generated_text}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate text from a KempnerForge checkpoint")
    parser.add_argument("config", help="Path to config TOML file")
    parser.add_argument("--prompt", type=str, default="", help="Input prompt text")
    parser.add_argument("--max_tokens", type=int, default=128, help="Max new tokens to generate")
    parser.add_argument(
        "--temperature", type=float, default=1.0, help="Sampling temperature (0=greedy)"
    )
    parser.add_argument("--top_k", type=int, default=0, help="Top-k filtering (0=disabled)")
    parser.add_argument("--top_p", type=float, default=1.0, help="Nucleus sampling threshold")
    parser.add_argument("--interactive", action="store_true", help="Interactive REPL mode")
    parser.add_argument(
        "--window_cache",
        action="store_true",
        help="Keep only the last model.sliding_window keys per layer in the KV cache "
        "(needs model.sliding_window)",
    )
    parser.add_argument(
        "--device", type=str, default=None, help="Device (default: cuda if available)"
    )
    parser.add_argument(
        "--dtype", type=str, default="bfloat16", choices=["float32", "bfloat16", "float16"]
    )

    args, config_overrides = parser.parse_known_args()

    config = load_config(args.config, cli_args=[*config_overrides, UNSET_RESUME_PATH])
    if args.window_cache and config.model.sliding_window is None:
        print(
            "Error: --window_cache needs model.sliding_window; set it in the config or pass "
            "--model.sliding_window=W as the model was trained",
            file=sys.stderr,
        )
        sys.exit(1)

    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    dtype = getattr(torch, args.dtype)
    config.model.check_grouped_mm_dims(dtype, f"--dtype {args.dtype}")
    apply_flash_attention_impl(config.model, device)

    model = _load_model(config, device, dtype)

    if not config.data.tokenizer_path:
        print("Error: --data.tokenizer_path is required for generation", file=sys.stderr)
        sys.exit(1)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(config.data.tokenizer_path)

    print(f"Model: {config.model.num_params_estimate / 1e6:.0f}M params on {device} ({dtype})")

    if args.interactive:
        print("Interactive mode: type a prompt and press Enter. Ctrl+C to exit.\n")
        while True:
            try:
                prompt = input(">>> ")
            except (EOFError, KeyboardInterrupt):
                print("\nExiting.")
                break
            if not prompt.strip():
                continue
            _generate_and_print(model, tokenizer, prompt, args)
    elif args.prompt:
        _generate_and_print(model, tokenizer, args.prompt, args)
    else:
        print("Error: provide --prompt or use --interactive", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
