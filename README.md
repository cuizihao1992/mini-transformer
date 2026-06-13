# Mini Transformer

这是一个用于理解 Transformer 的超小字符级语言模型。它不会训练出真正可用的大模型，目标是让你在自己的电脑上看到完整流程：

1. 准备文本数据
2. 切分训练集和验证集
3. 搭建 decoder-only Transformer
4. 训练并观察 loss
5. 用模型生成文字

## 你的电脑配置建议

当前机器有 8 核 CPU 和 NVIDIA GeForce GTX 860M 4GB。这个 GPU 太老，现代 PyTorch 通常不能直接用它做 CUDA 训练，所以默认按 CPU 小模型训练。

默认模型大约 13 万参数，适合学习：

- `block_size=64`：每次最多看 64 个字
- `n_embd=64`：每个字用 64 维向量表示
- `n_head=4`：4 个注意力头
- `n_layer=2`：2 层 Transformer block

## 安装

建议在这个目录里创建虚拟环境：

```powershell
cd D:\zhc\mini-transformer
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

如果安装 PyTorch 很慢，可以先尝试：

```powershell
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## 训练

```powershell
python train_tiny_transformer.py
```

更快的试跑：

```powershell
python train_tiny_transformer.py --steps 100 --eval-interval 20
```

稍微认真一点的学习训练：

```powershell
python train_tiny_transformer.py --steps 1500 --batch-size 16
```

训练结束会保存：

```text
checkpoints/tiny_transformer.pt
```

## 生成文本

训练完成后，可以单独加载 checkpoint 生成文本：

```powershell
python generate.py --prompt 小明 --max-new-tokens 120
```

## 数据

训练文本在：

```text
data/tiny_corpus.txt
```

你可以直接改这个文件。字符级模型只认识训练文本里出现过的字，所以提示词最好也使用数据里出现过的字。

## 代码阅读顺序

建议按这个顺序看 `train_tiny_transformer.py`：

1. `CharDataset`：把文字变成数字，并切分训练/验证数据
2. `MultiHeadSelfAttention`：计算 Q、K、V 和因果注意力
3. `FeedForward`：每个位置独立的小 MLP
4. `TransformerBlock`：注意力、前馈、残差、层归一化
5. `TinyTransformerLM`：嵌入、多个 block、输出 logits
6. `main`：训练循环、验证 loss、保存模型、生成文本

## 可以尝试的实验

- 把 `--n-layer 2` 改成 `--n-layer 1`，看 loss 和生成效果变化
- 把 `--n-embd 64` 改成 `--n-embd 32`，看速度和效果变化
- 往 `data/tiny_corpus.txt` 加更多中文文本，再重新训练
- 把 `--block-size 64` 改成 `--block-size 32`，理解上下文长度的影响

## 查看张量形状

```powershell
python trace_shapes.py
```

配合 `SHAPES.md` 阅读，可以看到一次前向传播中 embedding、attention、feed-forward 和 logits 的形状变化。

## 查看模型参数

```powershell
python inspect_model.py
```

这个命令会按 embedding、Transformer block、输出层统计参数量。

## 对比训练前后参数

```powershell
python compare_parameters.py
```

生成 `parameter_view/parameter_compare.html`，在同一个页面里对比初始化参数、训练后参数和变化量。更多说明见 `PARAMETERS.md`。

## 让其他 Agent 调用这个模型

本项目已提供一个 OpenAI 兼容 API 服务，方便其他 Agent 通过 `base_url + api_key + model` 调用。支持非流式返回和 `stream: true` SSE 流式返回格式。

```powershell
$env:API_KEY="my-local-key"
python api_server.py
```

Agent 配置：

- `base_url`: `http://127.0.0.1:8000/v1`
- `api_key`: `my-local-key`
- `model`: `tiny-transformer-local`

更多设计说明与限制见：

- `API_SERVING.md`
