from pathlib import Path  # 导入 Path，用来处理数据文件路径

import torch  # 导入 PyTorch，用于创建模型、张量和执行前向传播

from train_tiny_transformer import CharDataset, TinyTransformerLM  # 导入字符数据集和迷你 Transformer 模型


def attach_shape_hooks(model: torch.nn.Module) -> list:  # 给模型的关键层挂 hook，用于打印输入/输出张量形状
    interesting_names = {  # 只关注这些比较重要的层，避免打印太多无关信息
        "token_embedding",  # token/字符嵌入层：把字符 ID 转成向量
        "position_embedding",  # 位置嵌入层：给每个位置加入位置信息
        "blocks.0.ln1",  # 第 0 个 Transformer block 里的第一个 LayerNorm
        "blocks.0.attn.qkv",  # 第 0 个 block 中注意力层的 Q/K/V 线性变换
        "blocks.0.attn.proj",  # 第 0 个 block 中注意力输出投影层
        "blocks.0.ffwd.net.0",  # 第 0 个 block 中前馈网络的第一层线性层
        "blocks.0.ffwd.net.2",  # 第 0 个 block 中前馈网络的第二层线性层
        "ln_f",  # 最后的 LayerNorm
        "lm_head",  # 语言模型输出层：把隐藏向量映射到词表大小
    }
    hooks = []  # 保存所有 hook，后面用来移除，避免影响其他代码

    def shape_of(value):  # 辅助函数：把 Tensor 或 tuple 转换成可读的 shape 信息
        if isinstance(value, torch.Tensor):  # 如果是 Tensor，就返回它的形状
            return list(value.shape)  # 把 torch.Size 转成普通 list，打印更直观
        if isinstance(value, tuple):  # 如果是 tuple，说明输入/输出可能包含多个对象
            return [shape_of(item) for item in value]  # 递归处理 tuple 里的每一项
        return type(value).__name__  # 其他类型就打印类型名称

    for name, module in model.named_modules():  # 遍历模型中所有子模块，拿到模块名和模块对象
        if name in interesting_names:  # 只给我们关心的层挂 hook
            hooks.append(  # 保存 hook 句柄，方便之后 remove
                module.register_forward_hook(  # 注册前向传播 hook：该层执行完 forward 后自动调用
                    lambda _module, inputs, output, layer=name: print(  # 打印该层名称、输入形状、输出形状
                        f"{layer:24s} input={shape_of(inputs)} output={shape_of(output)}"  # 格式化输出 shape 信息
                    )
                )
            )
    return hooks  # 返回所有 hook 句柄


def main() -> None:  # 主函数入口
    torch.manual_seed(1337)  # 固定随机种子，让每次取样和初始化尽量可复现

    dataset = CharDataset(Path("data/tiny_corpus.txt"))  # 读取字符级训练数据
    block_size = 16  # 每段输入文本长度为 16 个字符，用较小长度方便观察形状
    batch_size = 2  # 一次取 2 段文本作为一个 batch

    model = TinyTransformerLM(  # 创建一个很小的 Transformer 语言模型，用于演示形状变化
        vocab_size=dataset.vocab_size,  # 词表大小，等于语料中不同字符的数量
        block_size=block_size,  # 最大上下文长度
        n_embd=32,  # 每个字符被表示成 32 维向量
        n_head=4,  # 使用 4 个注意力头
        n_layer=1,  # 只使用 1 层 Transformer block，方便观察
        dropout=0.0,  # 关闭 dropout，让输出更稳定
    )

    x, y = dataset.get_batch("train", batch_size, block_size, "cpu")  # 从训练集取一个 batch，x 是输入，y 是目标答案
    print("Input batch")  # 打印输入 batch 标题
    print(f"x shape: {list(x.shape)}")  # 打印输入 x 的形状，通常是 [batch_size, block_size]
    print(f"y shape: {list(y.shape)}")  # 打印目标 y 的形状，通常也是 [batch_size, block_size]
    print(f"x text[0]: {dataset.decode(x[0])}")  # 把第 0 条输入 ID 解码成文本，便于理解
    print(f"y text[0]: {dataset.decode(y[0])}")  # 把第 0 条目标 ID 解码成文本，通常是 x 右移一位
    print()  # 打印空行，让输出更清晰

    print("Forward pass shapes")  # 打印前向传播形状标题
    hooks = attach_shape_hooks(model)  # 给模型关键层挂上 shape 打印 hook
    logits, loss = model(x, y)  # 执行一次前向传播，同时计算 logits 和 loss
    for hook in hooks:  # 遍历所有 hook 句柄
        hook.remove()  # 移除 hook，避免后续重复打印或影响其他逻辑

    print()  # 打印空行
    print("Final outputs")  # 打印最终输出标题
    print(f"logits shape: {list(logits.shape)}")  # logits 形状通常是 [batch_size, block_size, vocab_size]
    print(f"loss shape: scalar, value={loss.item():.4f}")  # loss 是一个标量，打印它的数值
    print()  # 打印空行
    print("How to read logits")  # 打印解释标题
    print(  # 解释 logits 三个维度的含义
        "logits[batch, position, vocab] means: for each text sample and each position, "  # batch 表示样本，position 表示位置
        "the model scores every possible next character."  # vocab 表示每个可能下一个字符的得分
    )


if __name__ == "__main__":  # 只有直接运行本文件时才执行 main；被导入时不会自动执行
    main()  # 调用主函数
