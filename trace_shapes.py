from pathlib import Path

import torch

from train_tiny_transformer import CharDataset, TinyTransformerLM


def attach_shape_hooks(model: torch.nn.Module) -> list:
    interesting_names = {
        "token_embedding",
        "position_embedding",
        "blocks.0.ln1",
        "blocks.0.attn.qkv",
        "blocks.0.attn.proj",
        "blocks.0.ffwd.net.0",
        "blocks.0.ffwd.net.2",
        "ln_f",
        "lm_head",
    }
    hooks = []

    def shape_of(value):
        if isinstance(value, torch.Tensor):
            return list(value.shape)
        if isinstance(value, tuple):
            return [shape_of(item) for item in value]
        return type(value).__name__

    for name, module in model.named_modules():
        if name in interesting_names:
            hooks.append(
                module.register_forward_hook(
                    lambda _module, inputs, output, layer=name: print(
                        f"{layer:24s} input={shape_of(inputs)} output={shape_of(output)}"
                    )
                )
            )
    return hooks


def main() -> None:
    torch.manual_seed(1337)

    dataset = CharDataset(Path("data/tiny_corpus.txt"))
    block_size = 16
    batch_size = 2

    model = TinyTransformerLM(
        vocab_size=dataset.vocab_size,
        block_size=block_size,
        n_embd=32,
        n_head=4,
        n_layer=1,
        dropout=0.0,
    )

    x, y = dataset.get_batch("train", batch_size, block_size, "cpu")
    print("Input batch")
    print(f"x shape: {list(x.shape)}")
    print(f"y shape: {list(y.shape)}")
    print(f"x text[0]: {dataset.decode(x[0])}")
    print(f"y text[0]: {dataset.decode(y[0])}")
    print()

    print("Forward pass shapes")
    hooks = attach_shape_hooks(model)
    logits, loss = model(x, y)
    for hook in hooks:
        hook.remove()

    print()
    print("Final outputs")
    print(f"logits shape: {list(logits.shape)}")
    print(f"loss shape: scalar, value={loss.item():.4f}")
    print()
    print("How to read logits")
    print(
        "logits[batch, position, vocab] means: for each text sample and each position, "
        "the model scores every possible next character."
    )


if __name__ == "__main__":
    main()
