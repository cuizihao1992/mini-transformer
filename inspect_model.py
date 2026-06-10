import argparse
from pathlib import Path

from train_tiny_transformer import CharDataset, TinyTransformerLM


def count_params(module) -> int:
    return sum(p.numel() for p in module.parameters())


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect TinyTransformerLM architecture and parameter counts.")
    parser.add_argument("--data", type=Path, default=Path("data/tiny_corpus.txt"))
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--n-embd", type=int, default=64)
    parser.add_argument("--n-head", type=int, default=4)
    parser.add_argument("--n-layer", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    args = parser.parse_args()

    dataset = CharDataset(args.data)
    model = TinyTransformerLM(
        vocab_size=dataset.vocab_size,
        block_size=args.block_size,
        n_embd=args.n_embd,
        n_head=args.n_head,
        n_layer=args.n_layer,
        dropout=args.dropout,
    )

    print("Model config")
    print(f"vocab_size: {dataset.vocab_size}")
    print(f"block_size: {args.block_size}")
    print(f"n_embd:     {args.n_embd}")
    print(f"n_head:     {args.n_head}")
    print(f"n_layer:    {args.n_layer}")
    print()

    print("Parameter counts")
    rows = [
        ("token_embedding", model.token_embedding),
        ("position_embedding", model.position_embedding),
        ("all_transformer_blocks", model.blocks),
        ("final_layer_norm", model.ln_f),
        ("lm_head", model.lm_head),
    ]
    for name, module in rows:
        print(f"{name:24s} {count_params(module):10,d}")
    print(f"{'total':24s} {count_params(model):10,d}")
    print()

    print("Per block")
    for i, block in enumerate(model.blocks):
        print(f"block {i}:")
        print(f"  attention:    {count_params(block.attn):10,d}")
        print(f"  feed_forward: {count_params(block.ffwd):10,d}")
        print(f"  layer_norms:  {count_params(block.ln1) + count_params(block.ln2):10,d}")


if __name__ == "__main__":
    main()
