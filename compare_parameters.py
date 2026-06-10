import argparse
import html
import json
from pathlib import Path

import torch

from train_tiny_transformer import TinyTransformerLM


def tensor_stats(tensor: torch.Tensor) -> dict:
    flat = tensor.detach().float().reshape(-1)
    return {
        "count": flat.numel(),
        "mean": flat.mean().item(),
        "std": flat.std(unbiased=False).item() if flat.numel() > 1 else 0.0,
        "min": flat.min().item(),
        "max": flat.max().item(),
    }


def histogram(values: torch.Tensor, bins: int = 80) -> dict:
    flat = values.detach().float().reshape(-1)
    min_value = flat.min().item()
    max_value = flat.max().item()
    if min_value == max_value:
        min_value -= 1.0
        max_value += 1.0

    counts = torch.histc(flat, bins=bins, min=min_value, max=max_value)
    width = (max_value - min_value) / bins
    centers = [min_value + (i + 0.5) * width for i in range(bins)]
    return {
        "min": min_value,
        "max": max_value,
        "centers": centers,
        "counts": [int(x) for x in counts.tolist()],
    }


def format_values(tensor: torch.Tensor, limit: int) -> list[str]:
    flat = tensor.detach().float().reshape(-1)
    return [f"{value:.6f}" for value in flat[:limit].tolist()]


def build_initial_model(checkpoint: dict) -> TinyTransformerLM:
    args = checkpoint["args"]
    torch.manual_seed(args.get("seed", 1337))
    model = TinyTransformerLM(
        vocab_size=len(checkpoint["stoi"]),
        block_size=args["block_size"],
        n_embd=args["n_embd"],
        n_head=args["n_head"],
        n_layer=args["n_layer"],
        dropout=args["dropout"],
    )
    model.eval()
    return model


def collect_comparison(checkpoint: dict, sample_values: int) -> dict:
    initial_model = build_initial_model(checkpoint)
    initial_params = dict(initial_model.named_parameters())
    trained_state = checkpoint["model"]

    rows = []
    all_initial = []
    all_trained = []
    all_delta = []

    for name, initial in initial_params.items():
        trained = trained_state[name].detach().cpu()
        initial = initial.detach().cpu()
        delta = trained - initial
        abs_delta = delta.abs()

        rows.append(
            {
                "name": name,
                "shape": list(initial.shape),
                "count": initial.numel(),
                "initial": tensor_stats(initial),
                "trained": tensor_stats(trained),
                "delta": tensor_stats(delta),
                "abs_delta_mean": abs_delta.mean().item(),
                "abs_delta_max": abs_delta.max().item(),
                "changed_pct": (abs_delta > 1e-8).float().mean().item() * 100.0,
                "initial_sample": format_values(initial, sample_values),
                "trained_sample": format_values(trained, sample_values),
                "delta_sample": format_values(delta, sample_values),
            }
        )
        all_initial.append(initial.reshape(-1).float())
        all_trained.append(trained.reshape(-1).float())
        all_delta.append(delta.reshape(-1).float())

    initial_flat = torch.cat(all_initial)
    trained_flat = torch.cat(all_trained)
    delta_flat = torch.cat(all_delta)

    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in checkpoint["args"].items()
    }

    return {
        "config": config,
        "total_params": initial_flat.numel(),
        "overall": {
            "initial": tensor_stats(initial_flat),
            "trained": tensor_stats(trained_flat),
            "delta": tensor_stats(delta_flat),
            "abs_delta_mean": delta_flat.abs().mean().item(),
            "abs_delta_max": delta_flat.abs().max().item(),
        },
        "histograms": {
            "initial": histogram(initial_flat),
            "trained": histogram(trained_flat),
            "delta": histogram(delta_flat),
        },
        "rows": rows,
    }


def write_full_text(checkpoint: dict, path: Path) -> None:
    initial_model = build_initial_model(checkpoint)
    initial_params = dict(initial_model.named_parameters())
    trained_state = checkpoint["model"]

    lines = [
        "Full parameter value dump",
        "This file is intentionally verbose. Use parameter_compare.html first.",
        "",
    ]

    for name, initial in initial_params.items():
        trained = trained_state[name].detach().cpu()
        initial = initial.detach().cpu()
        delta = trained - initial
        lines.extend(
            [
                f"## {name}",
                f"shape: {list(initial.shape)}",
                "initial:",
                " ".join(f"{value:.8f}" for value in initial.reshape(-1).float().tolist()),
                "trained:",
                " ".join(f"{value:.8f}" for value in trained.reshape(-1).float().tolist()),
                "delta:",
                " ".join(f"{value:.8f}" for value in delta.reshape(-1).float().tolist()),
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def html_template(data: dict) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    safe_payload = html.escape(payload, quote=False)
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Tiny Transformer Parameter Comparison</title>
  <style>
    :root {{
      --bg: #f6f7f9;
      --panel: #ffffff;
      --ink: #20242a;
      --muted: #5f6b7a;
      --line: #d9dee7;
      --blue: #2563eb;
      --green: #0f8f5f;
      --red: #d64545;
      --code: #f0f3f8;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--ink);
      font-family: Segoe UI, Microsoft YaHei, Arial, sans-serif;
      line-height: 1.45;
    }}
    header {{
      padding: 24px 32px 12px;
      border-bottom: 1px solid var(--line);
      background: var(--panel);
    }}
    h1 {{ margin: 0 0 8px; font-size: 28px; }}
    h2 {{ margin: 0 0 14px; font-size: 20px; }}
    h3 {{ margin: 0 0 10px; font-size: 16px; }}
    p {{ margin: 0 0 10px; color: var(--muted); }}
    main {{ padding: 20px 32px 36px; }}
    section {{
      margin-bottom: 20px;
      padding: 18px;
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
      gap: 12px;
    }}
    .metric {{
      padding: 12px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #fbfcfe;
    }}
    .metric span {{
      display: block;
      color: var(--muted);
      font-size: 12px;
    }}
    .metric strong {{
      display: block;
      margin-top: 4px;
      font-size: 20px;
    }}
    .charts {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 16px;
    }}
    canvas {{
      width: 100%;
      height: 260px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #fff;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13px;
    }}
    th, td {{
      padding: 8px 10px;
      border-bottom: 1px solid var(--line);
      text-align: right;
      vertical-align: top;
      white-space: nowrap;
    }}
    th:first-child, td:first-child {{
      text-align: left;
      white-space: normal;
      min-width: 220px;
    }}
    th {{ color: var(--muted); font-weight: 600; background: #fbfcfe; }}
    code {{
      padding: 2px 5px;
      border-radius: 4px;
      background: var(--code);
      font-family: Consolas, monospace;
    }}
    details {{
      margin-top: 10px;
      border: 1px solid var(--line);
      border-radius: 6px;
      background: #fbfcfe;
    }}
    summary {{ cursor: pointer; padding: 10px 12px; font-weight: 600; }}
    pre {{
      overflow: auto;
      margin: 0;
      padding: 12px;
      border-top: 1px solid var(--line);
      font-family: Consolas, monospace;
      font-size: 12px;
      background: #fff;
    }}
    .legend {{ display: flex; gap: 16px; flex-wrap: wrap; margin-bottom: 10px; }}
    .legend span::before {{
      content: "";
      display: inline-block;
      width: 10px;
      height: 10px;
      margin-right: 6px;
      border-radius: 2px;
      background: currentColor;
    }}
    .initial {{ color: var(--blue); }}
    .trained {{ color: var(--green); }}
    .delta {{ color: var(--red); }}
  </style>
</head>
<body>
  <script id="payload" type="application/json">{safe_payload}</script>
  <header>
    <h1>Tiny Transformer 参数训练前后对比</h1>
    <p>同一视图对比初始化参数、训练后参数和变化量。初始化模型使用 checkpoint 中保存的 seed 和结构重建。</p>
  </header>
  <main>
    <section>
      <h2>总览</h2>
      <div class="grid" id="summary"></div>
    </section>
    <section>
      <h2>参数分布</h2>
      <div class="legend">
        <span class="initial">初始化</span>
        <span class="trained">训练后</span>
        <span class="delta">训练后 - 初始化</span>
      </div>
      <div class="charts">
        <div>
          <h3>初始化 vs 训练后</h3>
          <canvas id="weightsChart" width="720" height="320"></canvas>
        </div>
        <div>
          <h3>参数变化量</h3>
          <canvas id="deltaChart" width="720" height="320"></canvas>
        </div>
      </div>
    </section>
    <section>
      <h2>按参数矩阵对比</h2>
      <div style="overflow:auto">
        <table id="paramTable"></table>
      </div>
    </section>
    <section>
      <h2>参数样本</h2>
      <p>每个张量展示前几个值。完整参数保存在 checkpoint 的二进制 state_dict 中，通常不需要全部转成文本。</p>
      <div id="samples"></div>
    </section>
  </main>
  <script>
    const data = JSON.parse(document.getElementById("payload").textContent);
    const fmt = (x, digits = 6) => Number(x).toLocaleString(undefined, {{ maximumFractionDigits: digits }});

    function metric(label, value) {{
      return `<div class="metric"><span>${{label}}</span><strong>${{value}}</strong></div>`;
    }}

    document.getElementById("summary").innerHTML = [
      metric("总参数量", data.total_params.toLocaleString()),
      metric("初始化 mean/std", `${{fmt(data.overall.initial.mean)}} / ${{fmt(data.overall.initial.std)}}`),
      metric("训练后 mean/std", `${{fmt(data.overall.trained.mean)}} / ${{fmt(data.overall.trained.std)}}`),
      metric("平均绝对变化", fmt(data.overall.abs_delta_mean)),
      metric("最大绝对变化", fmt(data.overall.abs_delta_max)),
      metric("训练步数", data.config.steps),
    ].join("");

    function drawHistogram(canvasId, series) {{
      const canvas = document.getElementById(canvasId);
      const ctx = canvas.getContext("2d");
      const pad = 42;
      const width = canvas.width - pad * 2;
      const height = canvas.height - pad * 2;
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      const maxCount = Math.max(...series.flatMap(s => s.hist.counts));
      const minX = Math.min(...series.map(s => s.hist.min));
      const maxX = Math.max(...series.map(s => s.hist.max));

      ctx.strokeStyle = "#d9dee7";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(pad, pad);
      ctx.lineTo(pad, pad + height);
      ctx.lineTo(pad + width, pad + height);
      ctx.stroke();

      ctx.fillStyle = "#5f6b7a";
      ctx.font = "12px Segoe UI";
      ctx.fillText(fmt(minX, 3), pad, pad + height + 24);
      ctx.fillText(fmt(maxX, 3), pad + width - 48, pad + height + 24);
      ctx.fillText(maxCount.toLocaleString(), 8, pad + 4);

      for (const item of series) {{
        ctx.strokeStyle = item.color;
        ctx.lineWidth = 2;
        ctx.beginPath();
        item.hist.centers.forEach((x, i) => {{
          const px = pad + ((x - minX) / (maxX - minX)) * width;
          const py = pad + height - (item.hist.counts[i] / maxCount) * height;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }});
        ctx.stroke();
      }}
    }}

    drawHistogram("weightsChart", [
      {{ hist: data.histograms.initial, color: "#2563eb" }},
      {{ hist: data.histograms.trained, color: "#0f8f5f" }},
    ]);
    drawHistogram("deltaChart", [
      {{ hist: data.histograms.delta, color: "#d64545" }},
    ]);

    const header = `
      <tr>
        <th>参数名</th><th>shape</th><th>数量</th>
        <th>init mean</th><th>trained mean</th>
        <th>init std</th><th>trained std</th>
        <th>abs Δ mean</th><th>abs Δ max</th><th>changed</th>
      </tr>`;
    const rows = data.rows.map(row => `
      <tr>
        <td><code>${{row.name}}</code></td>
        <td>${{JSON.stringify(row.shape)}}</td>
        <td>${{row.count.toLocaleString()}}</td>
        <td>${{fmt(row.initial.mean)}}</td>
        <td>${{fmt(row.trained.mean)}}</td>
        <td>${{fmt(row.initial.std)}}</td>
        <td>${{fmt(row.trained.std)}}</td>
        <td>${{fmt(row.abs_delta_mean)}}</td>
        <td>${{fmt(row.abs_delta_max)}}</td>
        <td>${{fmt(row.changed_pct, 2)}}%</td>
      </tr>`).join("");
    document.getElementById("paramTable").innerHTML = header + rows;

    document.getElementById("samples").innerHTML = data.rows.map(row => `
      <details>
        <summary>${{row.name}} ${{JSON.stringify(row.shape)}}</summary>
        <pre>initial: ${{row.initial_sample.join(" ")}}
trained: ${{row.trained_sample.join(" ")}}
delta:   ${{row.delta_sample.join(" ")}}</pre>
      </details>`).join("");
  </script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare initial and trained parameters in one HTML view."
    )
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/tiny_transformer.pt"))
    parser.add_argument("--output", type=Path, default=Path("parameter_view/parameter_compare.html"))
    parser.add_argument("--sample-values", type=int, default=12)
    parser.add_argument("--dump-all-text", action="store_true")
    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise FileNotFoundError(
            f"{args.checkpoint} does not exist. Run train_tiny_transformer.py first."
        )

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    data = collect_comparison(checkpoint, args.sample_values)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(html_template(data), encoding="utf-8")

    if args.dump_all_text:
        write_full_text(checkpoint, args.output.parent / "full_parameter_values.txt")

    print(f"wrote: {args.output}")
    print(f"parameters compared: {data['total_params']:,}")
    print(f"mean abs delta: {data['overall']['abs_delta_mean']:.6f}")
    print(f"max abs delta: {data['overall']['abs_delta_max']:.6f}")


if __name__ == "__main__":
    main()
