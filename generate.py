import argparse  # 导入命令行参数解析模块，用来读取 --checkpoint、--prompt 等参数
from pathlib import Path  # 导入 Path，用面向对象的方式处理文件路径

import torch  # 导入 PyTorch，用于加载模型、创建张量和执行推理

from train_tiny_transformer import TinyTransformerLM  # 从训练脚本中导入模型结构，加载 checkpoint 时必须和训练时结构一致


def encode(text: str, stoi: dict[str, int]) -> list[int]:  # 把输入文本转换成模型能理解的数字 ID 列表
    return [stoi[ch] for ch in text if ch in stoi]  # 逐字符查字典；只保留训练语料里出现过的字符


def decode(ids: list[int] | torch.Tensor, itos: dict[int, str]) -> str:  # 把模型输出的数字 ID 转回字符串
    if isinstance(ids, torch.Tensor):  # 如果输入是 PyTorch Tensor，需要先转成 Python 列表
        ids = ids.tolist()  # Tensor 转 list，方便后面遍历
    return "".join(itos[i] for i in ids)  # 根据 id->字符 字典逐个还原字符，并拼成完整文本


def main() -> None:  # 程序主入口函数
    parser = argparse.ArgumentParser(description="Load a trained tiny Transformer checkpoint and generate text.")  # 创建命令行参数解析器
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/tiny_transformer.pt"))  # 模型 checkpoint 路径，默认读取 checkpoints/tiny_transformer.pt
    parser.add_argument("--prompt", type=str, default="小明")  # 生成文本的开头提示词，默认是“小明”
    parser.add_argument("--max-new-tokens", type=int, default=120)  # 最多新生成多少个字符/token
    parser.add_argument("--temperature", type=float, default=0.9)  # 采样温度；越高越随机，越低越保守
    args = parser.parse_args()  # 解析用户在命令行中传入的参数

    if not args.checkpoint.exists():  # 检查 checkpoint 文件是否存在
        raise FileNotFoundError(  # 如果不存在，抛出文件未找到错误
            f"{args.checkpoint} does not exist. Run train_tiny_transformer.py first."  # 提示用户需要先训练模型
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"  # 如果有可用 CUDA 就用 GPU，否则用 CPU
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)  # 加载训练保存的 checkpoint，并映射到当前设备
    train_args = checkpoint["args"]  # 读取训练时使用的模型参数，如 block_size、n_embd 等
    stoi = checkpoint["stoi"]  # 读取 字符->ID 的字典，用于编码 prompt
    itos = checkpoint["itos"]  # 读取 ID->字符 的字典，用于解码模型输出

    model = TinyTransformerLM(  # 按训练时的配置重新创建同样结构的模型
        vocab_size=len(stoi),  # 词表大小，也就是训练语料中不同字符的数量
        block_size=train_args["block_size"],  # 上下文长度，必须和训练时一致
        n_embd=train_args["n_embd"],  # 字符嵌入维度，必须和训练时一致
        n_head=train_args["n_head"],  # 注意力头数量，必须和训练时一致
        n_layer=train_args["n_layer"],  # Transformer block 层数，必须和训练时一致
        dropout=0.0,  # 推理时关闭 dropout，保证生成更稳定
    ).to(device)  # 把模型移动到 CPU 或 GPU
    model.load_state_dict(checkpoint["model"])  # 把 checkpoint 中保存的模型权重加载进模型
    model.eval()  # 切换到评估/推理模式，关闭训练专用行为

    prompt_ids = encode(args.prompt, stoi)  # 把用户输入的 prompt 转成数字 ID 列表
    if not prompt_ids:  # 如果 prompt 里的字符都不在训练词表中，就无法直接作为输入
        first_char = next(iter(stoi))  # 从词表中随便取第一个已知字符作为备用输入
        prompt_ids = [stoi[first_char]]  # 把备用字符转换成 ID 列表
        print(f"Prompt has no known characters. Falling back to: {first_char!r}")  # 提示用户已经使用备用字符

    start = torch.tensor([prompt_ids], dtype=torch.long, device=device)  # 把 prompt ID 列表转成形状为 [batch=1, length] 的 Tensor
    with torch.no_grad():  # 推理时不计算梯度，节省内存和加快速度
        output = model.generate(  # 调用模型的 generate 方法继续生成文本
            start,  # 初始输入，也就是 prompt 对应的 ID Tensor
            max_new_tokens=args.max_new_tokens,  # 控制最多生成多少个新 token/字符
            temperature=args.temperature,  # 控制生成随机性
        )[0]  # 取 batch 中第 0 条生成结果

    print(decode(output, itos))  # 把生成的 ID 序列解码成字符串并打印


if __name__ == "__main__":  # 只有直接运行本文件时才执行 main；被其他文件导入时不会自动执行
    main()  # 调用主函数，开始加载模型并生成文本
