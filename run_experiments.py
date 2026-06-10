import re  # 导入正则表达式模块，用来从训练输出中提取 loss 和参数量
import subprocess  # 导入 subprocess，用来在脚本里运行另一个 Python 训练命令
import sys  # 导入 sys，用来获取当前 Python 解释器路径
from datetime import datetime  # 导入 datetime，用来在结果文件里记录生成时间
from pathlib import Path  # 导入 Path，用来处理日志和结果文件路径


EXPERIMENTS = [  # 定义要自动运行的多组实验配置
    {  # 第 1 组实验：默认小模型
        "name": "baseline_2layer_64embd",  # 实验名称，用于日志文件名和结果表格
        "description": "2 layers, 64 embedding dims, context 64. This is the default small model.",  # 实验说明
        "args": ["--steps", "300", "--eval-interval", "50", "--eval-iters", "10"],  # 传给训练脚本的命令行参数
    },
    {  # 第 2 组实验：更小的模型
        "name": "tiny_1layer_32embd",  # 实验名称
        "description": "1 layer, 32 embedding dims. Faster and smaller, but lower capacity.",  # 实验说明：更快更小，但表达能力弱一些
        "args": [  # 传给训练脚本的参数列表
            "--steps",  # 训练步数参数名
            "300",  # 训练 300 步
            "--eval-interval",  # 每隔多少步评估一次
            "50",  # 每 50 步评估一次
            "--eval-iters",  # 每次评估用多少个 batch
            "10",  # 每次评估 10 个 batch
            "--n-layer",  # Transformer block 层数参数名
            "1",  # 只用 1 层
            "--n-embd",  # embedding 维度参数名
            "32",  # 使用 32 维 embedding
            "--n-head",  # 注意力头数参数名
            "4",  # 使用 4 个注意力头
        ],
    },
    {  # 第 3 组实验：更短上下文
        "name": "short_context_32",  # 实验名称
        "description": "2 layers, 64 embedding dims, context 32. Tests shorter context.",  # 实验说明：测试更短上下文长度的影响
        "args": [  # 传给训练脚本的参数列表
            "--steps",  # 训练步数参数名
            "300",  # 训练 300 步
            "--eval-interval",  # 评估间隔参数名
            "50",  # 每 50 步评估一次
            "--eval-iters",  # 评估迭代次数参数名
            "10",  # 每次评估 10 个 batch
            "--block-size",  # 上下文长度参数名
            "32",  # 上下文长度设为 32
        ],
    },
]


LOSS_RE = re.compile(r"step\s+(\d+): train loss ([0-9.]+), val loss ([0-9.]+)")  # 匹配训练输出中的 step、train loss、val loss
PARAM_RE = re.compile(r"parameters: ([0-9,]+)")  # 匹配训练输出中的模型参数量


def run_experiment(exp: dict, log_dir: Path) -> dict:  # 运行单个实验，并返回整理后的结果字典
    cmd = [sys.executable, "train_tiny_transformer.py", *exp["args"]]  # 拼出训练命令；sys.executable 表示当前 Python
    print(f"\n== {exp['name']} ==")  # 打印当前实验名称
    print(" ".join(cmd))  # 打印实际执行的命令，方便复现

    proc = subprocess.run(cmd, text=True, capture_output=True, check=False)  # 执行训练命令，并捕获 stdout/stderr
    output = proc.stdout + proc.stderr  # 合并标准输出和错误输出，方便统一保存和解析

    log_path = log_dir / f"{exp['name']}.txt"  # 为当前实验生成日志文件路径
    log_path.write_text(output, encoding="utf-8")  # 把完整训练输出写入日志文件

    losses = LOSS_RE.findall(output)  # 从输出中提取所有 loss 记录
    params = PARAM_RE.search(output)  # 从输出中提取参数量
    generated = ""  # 默认生成文本为空
    if "--- generated ---" in output:  # 如果训练脚本输出了生成文本分隔符
        generated = output.split("--- generated ---", 1)[1].strip()  # 提取分隔符后面的生成文本

    if proc.returncode != 0:  # 如果训练命令返回码不是 0，说明实验失败
        raise RuntimeError(f"{exp['name']} failed. See {log_path}")  # 抛出错误，并提示查看对应日志

    last_step, train_loss, val_loss = losses[-1]  # 取最后一次评估的 step、训练 loss、验证 loss
    return {  # 返回本次实验的汇总结果
        "name": exp["name"],  # 实验名称
        "description": exp["description"],  # 实验说明
        "command": " ".join(cmd),  # 实际运行的命令
        "parameters": params.group(1) if params else "unknown",  # 参数量；如果没匹配到就写 unknown
        "final_step": last_step,  # 最终训练步数
        "train_loss": train_loss,  # 最终训练 loss
        "val_loss": val_loss,  # 最终验证 loss
        "generated": generated,  # 训练结束后生成的文本样例
        "log_path": log_path.as_posix(),  # 日志文件路径，转成通用斜杠格式
    }


def write_summary(results: list[dict], path: Path) -> None:  # 把所有实验结果写成 Markdown 汇总文件
    lines = [  # 先准备 Markdown 文件的开头内容
        "# Experiment Results",  # 标题
        "",  # 空行
        f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",  # 记录结果生成时间
        "",  # 空行
        "These runs are intentionally small CPU experiments for understanding Transformer behavior.",  # 说明这些实验是小型 CPU 实验
        "",  # 空行
        "| Experiment | Params | Final Step | Train Loss | Val Loss |",  # Markdown 表格表头
        "| --- | ---: | ---: | ---: | ---: |",  # Markdown 表格对齐规则
    ]

    for row in results:  # 遍历每个实验结果
        lines.append(  # 向 Markdown 表格中追加一行
            f"| `{row['name']}` | {row['parameters']} | {row['final_step']} | "  # 写入实验名、参数量、最终 step
            f"{row['train_loss']} | {row['val_loss']} |"  # 写入训练 loss 和验证 loss
        )

    lines.extend(  # 继续追加说明文字
        [
            "",  # 空行
            "## Interpretation",  # 解释部分标题
            "",  # 空行
            "- Lower train loss means the model fit the training text better.",  # 训练 loss 越低，说明越拟合训练集
            "- Lower validation loss means the model generalized better to held-out text.",  # 验证 loss 越低，说明泛化相对更好
            "- When train loss falls but validation loss rises, the model is memorizing the tiny corpus.",  # 训练 loss 降但验证 loss 升，可能过拟合
            "- On this dataset, the point is not to produce good Chinese text. The point is to observe the mechanics.",  # 强调目标是学习机制，不是生成高质量文本
            "",  # 空行
            "## Generated Samples",  # 生成样例部分标题
            "",  # 空行
        ]
    )

    for row in results:  # 遍历每个实验结果
        lines.extend(  # 为每个实验追加生成文本样例
            [
                f"### {row['name']}",  # 实验小标题
                "",  # 空行
                row["description"],  # 实验说明
                "",  # 空行
                "```text",  # Markdown 代码块开始
                row["generated"],  # 生成文本内容
                "```",  # Markdown 代码块结束
                "",  # 空行
            ]
        )

    path.write_text("\n".join(lines), encoding="utf-8")  # 把所有 Markdown 行写入结果文件


def main() -> None:  # 主函数入口
    log_dir = Path("experiments/logs")  # 设置实验日志目录
    log_dir.mkdir(parents=True, exist_ok=True)  # 创建日志目录；如果已存在则不报错

    results = [run_experiment(exp, log_dir) for exp in EXPERIMENTS]  # 依次运行所有实验，并收集结果
    summary_path = Path("experiments/results.md")  # 设置汇总结果文件路径
    write_summary(results, summary_path)  # 写入 Markdown 汇总文件
    print(f"\nWrote {summary_path}")  # 打印结果文件路径


if __name__ == "__main__":  # 只有直接运行本文件时才执行 main；被导入时不会自动执行
    main()  # 调用主函数，开始跑所有实验
