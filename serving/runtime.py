from __future__ import annotations

import threading
from pathlib import Path

import torch
import torch.nn.functional as F

from train_tiny_transformer import TinyTransformerLM


class TinyTransformerRuntime:
    """Load a trained checkpoint once and expose text generation for API servers."""

    def __init__(self, checkpoint_path: str | Path = "checkpoints/tiny_transformer.pt"):
        self.checkpoint_path = Path(checkpoint_path)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.lock = threading.Lock()

        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"{self.checkpoint_path} does not exist. Run train_tiny_transformer.py first."
            )

        checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        train_args = checkpoint["args"]

        self.stoi: dict[str, int] = checkpoint["stoi"]
        self.itos: dict[int, str] = checkpoint["itos"]
        self.block_size = train_args["block_size"]

        self.model = TinyTransformerLM(
            vocab_size=len(self.stoi),
            block_size=train_args["block_size"],
            n_embd=train_args["n_embd"],
            n_head=train_args["n_head"],
            n_layer=train_args["n_layer"],
            dropout=0.0,
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model"])
        self.model.eval()

    def encode(self, text: str) -> list[int]:
        return [self.stoi[ch] for ch in text if ch in self.stoi]

    def decode(self, ids: list[int] | torch.Tensor) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        return "".join(self.itos[i] for i in ids)

    def generate_text(
        self,
        prompt: str,
        max_new_tokens: int = 120,
        temperature: float = 0.9,
        stop: str | list[str] | None = None,
    ) -> dict:
        """Generate text and return prompt/completion metadata.

        This project is a character-level model. Unknown input characters are ignored.
        Usage counts are approximate character counts, not OpenAI tokenizer counts.
        """
        if max_new_tokens <= 0:
            return {
                "text": "",
                "finish_reason": "length",
                "prompt_chars": len(prompt),
                "completion_chars": 0,
            }

        temperature = max(float(temperature), 1e-6)
        stop_sequences = []
        if isinstance(stop, str):
            stop_sequences = [stop]
        elif isinstance(stop, list):
            stop_sequences = [s for s in stop if isinstance(s, str) and s]

        prompt_ids = self.encode(prompt)
        if not prompt_ids:
            # Fallback to the first known character, same idea as generate.py.
            first_char = next(iter(self.stoi))
            prompt_ids = [self.stoi[first_char]]

        idx = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        generated: list[int] = []
        finish_reason = "length"

        with self.lock:
            with torch.no_grad():
                for _ in range(max_new_tokens):
                    idx_cond = idx[:, -self.block_size :]
                    logits, _ = self.model(idx_cond)
                    logits = logits[:, -1, :] / temperature
                    probs = F.softmax(logits, dim=-1)
                    idx_next = torch.multinomial(probs, num_samples=1)
                    next_id = int(idx_next.item())
                    generated.append(next_id)
                    idx = torch.cat((idx, idx_next), dim=1)

                    text = self.decode(generated)
                    for stop_seq in stop_sequences:
                        stop_pos = text.find(stop_seq)
                        if stop_pos != -1:
                            finish_reason = "stop"
                            text = text[:stop_pos]
                            return {
                                "text": text,
                                "finish_reason": finish_reason,
                                "prompt_chars": len(prompt),
                                "completion_chars": len(text),
                            }

        text = self.decode(generated)
        return {
            "text": text,
            "finish_reason": finish_reason,
            "prompt_chars": len(prompt),
            "completion_chars": len(text),
        }
