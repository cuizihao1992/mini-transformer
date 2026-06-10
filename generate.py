import argparse
from pathlib import Path

import torch

from train_tiny_transformer import TinyTransformerLM


def encode(text: str, stoi: dict[str, int]) -> list[int]:
    return [stoi[ch] for ch in text if ch in stoi]


def decode(ids: list[int] | torch.Tensor, itos: dict[int, str]) -> str:
    if isinstance(ids, torch.Tensor):
        ids = ids.tolist()
    return "".join(itos[i] for i in ids)


def main() -> None:
    parser = argparse.ArgumentParser(description="Load a trained tiny Transformer checkpoint and generate text.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/tiny_transformer.pt"))
    parser.add_argument("--prompt", type=str, default="小明")
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.9)
    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(
            f"{args.checkpoint} does not exist. Run train_tiny_transformer.py first."
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    train_args = checkpoint["args"]
    stoi = checkpoint["stoi"]
    itos = checkpoint["itos"]

    model = TinyTransformerLM(
        vocab_size=len(stoi),
        block_size=train_args["block_size"],
        n_embd=train_args["n_embd"],
        n_head=train_args["n_head"],
        n_layer=train_args["n_layer"],
        dropout=0.0,
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    prompt_ids = encode(args.prompt, stoi)
    if not prompt_ids:
        first_char = next(iter(stoi))
        prompt_ids = [stoi[first_char]]
        print(f"Prompt has no known characters. Falling back to: {first_char!r}")

    start = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        output = model.generate(
            start,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )[0]

    print(decode(output, itos))


if __name__ == "__main__":
    main()
