# Transformer 代码理解笔记

这个项目里的模型是 decoder-only Transformer，也就是 GPT 类语言模型的最小教学版本。它的任务是：

```text
给定前面的字，预测下一个字。
```

例如输入：

```text
小明喜欢
```

训练目标可能是：

```text
明喜欢研
```

也就是每个位置都预测它右边的下一个字。

## 张量形状

训练时，`x` 和 `y` 的形状是：

```text
x: [batch_size, block_size]
y: [batch_size, block_size]
```

默认值：

```text
batch_size = 16
block_size = 64
```

所以一次训练会处理 16 段文本，每段 64 个字符。

## 模型结构

默认结构：

```text
字符 id
  -> token embedding
  -> position embedding
  -> TransformerBlock x 2
  -> LayerNorm
  -> Linear 输出每个字符的概率
```

参数量约 134,249。

## TransformerBlock 里有什么

每一层 block 是：

```text
x = x + SelfAttention(LayerNorm(x))
x = x + FeedForward(LayerNorm(x))
```

这里有 4 个关键点：

- `SelfAttention`：让每个位置查看它前面的上下文
- `FeedForward`：对每个位置的向量做非线性变换
- `LayerNorm`：稳定训练
- `残差连接 x + ...`：让梯度更容易传回前面的层

## 因果 mask

语言模型预测下一个字时，不能偷看未来。

所以注意力分数里用了下三角矩阵：

```python
self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
scores = scores.masked_fill(self.tril[:t, :t] == 0, float("-inf"))
```

这会禁止当前位置看到右边未来的字符。

## 为什么验证 loss 会变高

800 step 的训练结果大致是：

```text
train loss: 0.24
val loss:   6.44
```

这说明模型把很小的训练文本记住了，但没有学到足够通用的语言规律。这是小数据训练的正常现象。

你可以用这些方式改善：

- 增加 `data/tiny_corpus.txt` 的文本量
- 减少训练步数，比如 `--steps 200`
- 缩小模型，比如 `--n-embd 32 --n-layer 1`
- 增大 dropout，比如 `--dropout 0.2`

## 推荐实验命令

更适合理解训练趋势：

```powershell
python train_tiny_transformer.py --steps 300 --eval-interval 50
```

更小更快：

```powershell
python train_tiny_transformer.py --steps 300 --n-embd 32 --n-head 4 --n-layer 1
```

更容易过拟合、方便观察模型记忆：

```powershell
python train_tiny_transformer.py --steps 1000
```
