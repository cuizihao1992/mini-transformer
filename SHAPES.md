# Transformer 张量形状速查

运行：

```powershell
python trace_shapes.py
```

会打印一次前向传播里的关键张量形状。

默认演示配置：

```text
batch_size = 2
block_size = 16
n_embd = 32
n_head = 4
n_layer = 1
```

## 最重要的形状

输入：

```text
x: [batch_size, block_size]
y: [batch_size, block_size]
```

这里每个数字都是一个字符 id。

经过 token embedding：

```text
[batch_size, block_size] -> [batch_size, block_size, n_embd]
```

位置 embedding：

```text
[block_size] -> [block_size, n_embd]
```

二者相加后，模型得到每个字符的位置感知向量：

```text
[batch_size, block_size, n_embd]
```

输出 logits：

```text
[batch_size, block_size, vocab_size]
```

意思是：每个样本、每个位置，都给词表里每个可能的下一个字符打一个分数。

## 注意力里的 Q K V

在 `MultiHeadSelfAttention` 里：

```text
x:   [B, T, C]
qkv: [B, T, 3C]
q:   [B, n_head, T, head_dim]
k:   [B, n_head, T, head_dim]
v:   [B, n_head, T, head_dim]
```

默认演示里：

```text
B = 2
T = 16
C = 32
n_head = 4
head_dim = 8
```

注意力分数：

```text
scores: [B, n_head, T, T]
```

`T x T` 表示每个位置看其它位置的程度。因为这是语言模型，代码用因果 mask 禁止当前位置看未来字符。

## 为什么 loss 是一个标量

模型对每个位置都预测下一个字符，原始误差其实覆盖：

```text
batch_size * block_size
```

个预测点。

`cross_entropy` 默认会把这些预测点的误差取平均，所以最终打印出来的 loss 是一个标量。
