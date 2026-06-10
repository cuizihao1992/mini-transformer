import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path


EXPERIMENTS = [
    {
        "name": "baseline_2layer_64embd",
        "description": "2 layers, 64 embedding dims, context 64. This is the default small model.",
        "args": ["--steps", "300", "--eval-interval", "50", "--eval-iters", "10"],
    },
    {
        "name": "tiny_1layer_32embd",
        "description": "1 layer, 32 embedding dims. Faster and smaller, but lower capacity.",
        "args": [
            "--steps",
            "300",
            "--eval-interval",
            "50",
            "--eval-iters",
            "10",
            "--n-layer",
            "1",
            "--n-embd",
            "32",
            "--n-head",
            "4",
        ],
    },
    {
        "name": "short_context_32",
        "description": "2 layers, 64 embedding dims, context 32. Tests shorter context.",
        "args": [
            "--steps",
            "300",
            "--eval-interval",
            "50",
            "--eval-iters",
            "10",
            "--block-size",
            "32",
        ],
    },
]


LOSS_RE = re.compile(r"step\s+(\d+): train loss ([0-9.]+), val loss ([0-9.]+)")
PARAM_RE = re.compile(r"parameters: ([0-9,]+)")


def run_experiment(exp: dict, log_dir: Path) -> dict:
    cmd = [sys.executable, "train_tiny_transformer.py", *exp["args"]]
    print(f"\n== {exp['name']} ==")
    print(" ".join(cmd))

    proc = subprocess.run(cmd, text=True, capture_output=True, check=False)
    output = proc.stdout + proc.stderr

    log_path = log_dir / f"{exp['name']}.txt"
    log_path.write_text(output, encoding="utf-8")

    losses = LOSS_RE.findall(output)
    params = PARAM_RE.search(output)
    generated = ""
    if "--- generated ---" in output:
        generated = output.split("--- generated ---", 1)[1].strip()

    if proc.returncode != 0:
        raise RuntimeError(f"{exp['name']} failed. See {log_path}")

    last_step, train_loss, val_loss = losses[-1]
    return {
        "name": exp["name"],
        "description": exp["description"],
        "command": " ".join(cmd),
        "parameters": params.group(1) if params else "unknown",
        "final_step": last_step,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "generated": generated,
        "log_path": log_path.as_posix(),
    }


def write_summary(results: list[dict], path: Path) -> None:
    lines = [
        "# Experiment Results",
        "",
        f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "These runs are intentionally small CPU experiments for understanding Transformer behavior.",
        "",
        "| Experiment | Params | Final Step | Train Loss | Val Loss |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]

    for row in results:
        lines.append(
            f"| `{row['name']}` | {row['parameters']} | {row['final_step']} | "
            f"{row['train_loss']} | {row['val_loss']} |"
        )

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Lower train loss means the model fit the training text better.",
            "- Lower validation loss means the model generalized better to held-out text.",
            "- When train loss falls but validation loss rises, the model is memorizing the tiny corpus.",
            "- On this dataset, the point is not to produce good Chinese text. The point is to observe the mechanics.",
            "",
            "## Generated Samples",
            "",
        ]
    )

    for row in results:
        lines.extend(
            [
                f"### {row['name']}",
                "",
                row["description"],
                "",
                "```text",
                row["generated"],
                "```",
                "",
            ]
        )

    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    log_dir = Path("experiments/logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    results = [run_experiment(exp, log_dir) for exp in EXPERIMENTS]
    summary_path = Path("experiments/results.md")
    write_summary(results, summary_path)
    print(f"\nWrote {summary_path}")


if __name__ == "__main__":
    main()
