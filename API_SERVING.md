# 让这个项目支持 OpenAI / Anthropic 接口，供其他 Agent 调用

## 当前实现状态

本仓库已经实现了一个**OpenAI 兼容接口**：

- `api_server.py`
- `serving/runtime.py`
- `GET /`
- `GET /health`
- `GET /v1/models`
- `GET /v1/models/{model}`
- `POST /v1/chat/completions`
- `POST /v1/completions`
- 支持 `Authorization: Bearer <API_KEY>`
- 支持 `stream: true` 的 SSE 响应格式

启动方式：

```powershell
$env:API_KEY="my-local-key"
python api_server.py
```

其他 Agent 推荐配置：

- `base_url`: `http://127.0.0.1:8000/v1`
- `api_key`: `my-local-key`
- `model`: `tiny-transformer-local`

Anthropic 兼容接口目前没有实现；建议先使用 OpenAI 兼容方式。

## 结论先说

这个项目原本只是一个本地训练 + 命令行生成的玩具级字符模型；现在已经增加了 OpenAI 兼容 HTTP 服务层，其他 Agent 可以通过 OpenAI 风格配置接入。

如果你想让它被别的 Agent 当成“模型服务”来调用，建议按下面顺序做：

1. **先做 OpenAI 兼容接口**（最重要）
2. **再按需补 Anthropic 兼容接口**
3. 把当前 `generate.py` 里的推理逻辑抽成可复用模块
4. 用 `FastAPI` 暴露 HTTP API
5. 增加模型加载、请求转 prompt、采样、返回结果的适配层
6. 明确这个模型的能力边界（它不是指令微调模型）

---

## 为什么优先做 OpenAI 兼容接口

因为大多数 Agent / SDK / IDE / 工作流工具都优先支持 OpenAI 风格接口，例如：

- `POST /v1/chat/completions`
- `POST /v1/completions`
- `GET /v1/models`

很多 Agent 只要能配置：

- `base_url`
- `api_key`
- `model`

就能直接接入。

**建议：先把你的模型包装成 OpenAI 兼容服务。**

Anthropic 兼容接口可以后面再加：

- `POST /v1/messages`

---

## 这个项目当前的现实情况

当前仓库核心文件：

- `train_tiny_transformer.py`：定义模型和训练逻辑
- `generate.py`：加载 checkpoint 并生成文本
- `checkpoints/tiny_transformer.pt`：训练后的模型权重

目前已经具备的能力：

- HTTP 服务
- 统一的推理入口
- OpenAI `models` / `chat.completions` / `completions` 接口
- OpenAI 风格 SSE 流式输出格式
- system / assistant / user 多轮消息转 prompt

仍然缺少或不建议承诺的能力：

- 真正高并发推理
- Anthropic 请求格式转换
- 工具调用（tool calling）
- 高质量指令遵循

所以你要做的，本质上是：

> 在现有模型外面包一层“协议适配 + 推理服务”。

---

## 推荐改造方案

## 第一步：把推理逻辑从 `generate.py` 抽出来

现在 `generate.py` 是命令行脚本，不适合 API 服务直接复用。

建议拆成：

```text
serving/
  runtime.py          # 加载 checkpoint、编码、解码、生成
  openai_adapter.py   # OpenAI 请求 -> prompt -> OpenAI 响应
  anthropic_adapter.py# Anthropic 请求 -> prompt -> Anthropic 响应
api_server.py         # FastAPI 入口
```

`runtime.py` 里建议封装一个类，比如：

- `TinyTransformerRuntime`
  - `load()`
  - `generate_text(prompt, max_new_tokens, temperature, stop=None)`

这样 API 层只管收请求和返回 JSON，不直接碰训练代码细节。

---

## 第二步：先实现最小 OpenAI 兼容接口

### 最小必做接口

#### 1. `GET /v1/models`
返回可用模型列表，例如：

```json
{
  "object": "list",
  "data": [
    {
      "id": "tiny-transformer-local",
      "object": "model",
      "owned_by": "mini-transformer"
    }
  ]
}
```

#### 2. `POST /v1/chat/completions`
把消息数组拼成 prompt，再调用模型生成。

请求示例：

```json
{
  "model": "tiny-transformer-local",
  "messages": [
    {"role": "system", "content": "你是一个中文助手"},
    {"role": "user", "content": "介绍一下 Transformer"}
  ],
  "temperature": 0.7,
  "max_tokens": 80
}
```

你可以先把它转成简单 prompt：

```text
[system]\n你是一个中文助手\n
[user]\n介绍一下 Transformer\n
[assistant]\n
```

然后将生成结果填回 OpenAI 风格响应：

```json
{
  "id": "chatcmpl-xxx",
  "object": "chat.completion",
  "created": 1710000000,
  "model": "tiny-transformer-local",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "...模型输出..."
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "total_tokens": 0
  }
}
```

> 说明：你这个项目是**字符级模型**，严格来说这里的 tokens 很难和 OpenAI 真正对齐。第一版可以把“字符数”近似当 token 数。

#### 3. 可选：`POST /v1/completions`
有些旧工具还会走这个接口，可以顺手兼容。

---

## 第三步：再补 Anthropic 兼容接口

Anthropic 常用接口是：

- `POST /v1/messages`

请求大致是：

```json
{
  "model": "tiny-transformer-local",
  "system": "你是一个中文助手",
  "messages": [
    {"role": "user", "content": "你好"}
  ],
  "max_tokens": 80
}
```

你同样需要把它转成内部 prompt，例如：

```text
[system]\n你是一个中文助手\n
[user]\n你好\n
[assistant]\n
```

返回 Anthropic 风格结果即可。

---

## 你实际需要修改什么

## 1. 新增依赖

`requirements.txt` 建议增加：

```text
fastapi
uvicorn
pydantic
```

如果要做更完整的流式输出，还可以考虑：

```text
sse-starlette
```

---

## 2. 新增运行时封装

建议新增 `serving/runtime.py`，负责：

- 启动时只加载一次 checkpoint
- 保存 `model / stoi / itos / device / block_size`
- 提供线程安全或至少串行安全的生成函数
- 支持：
  - `prompt`
  - `temperature`
  - `max_new_tokens`
  - `stop`

### 注意点

当前 `generate.py` 的 `encode()` 会忽略词表外字符：

```python
return [stoi[ch] for ch in text if ch in stoi]
```

这对 API 服务会有问题：

- 用户传入的大量字符可能被丢掉
- prompt 语义可能严重失真

所以你需要在文档里告诉调用方：

1. 模型只认识训练语料里出现过的字符
2. 如果想支持更多输入，必须扩充训练语料重新训练

---

## 3. 新增 API 服务入口

建议新增 `api_server.py`，提供：

- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions`
- `POST /v1/messages`（可选）

并支持：

- `Authorization: Bearer <key>`
- 环境变量：
  - `MODEL_ID`
  - `API_KEY`
  - `CHECKPOINT_PATH`
  - `HOST`
  - `PORT`

---

## 4. 增加鉴权

即使是本地服务，也建议最少做一个固定 API Key。

例如：

```bash
set API_KEY=my-local-key
```

请求头：

```text
Authorization: Bearer my-local-key
```

这样其他 Agent 就可以按标准方式配置。

---

## 5. 增加 prompt 模板

这个模型不是聊天模型，所以你必须人为定义聊天模板。

建议先固定一种简单模板：

```text
[system]
{system}

[user]
{user}

[assistant]
```

多轮对话则按顺序拼接：

```text
[system]
...

[user]
...

[assistant]
...

[user]
...

[assistant]
```

---

## 6. 增加停止条件

Agent 调用时通常需要 `stop` 支持，否则模型可能一直续写。

你至少要支持：

- 请求中的 `stop`
- 默认停在某些分隔标记前
- 达到 `max_tokens` 时停止

由于当前模型的 `generate()` 是逐 token 采样，你需要在每次解码后检查是否命中 stop 字符串。

---

## 7. 明确“不支持”项

第一版文档中建议明确写出：

### 第一版可支持

- 基础文本生成
- OpenAI chat.completions 兼容
- OpenAI completions 兼容
- 非流式返回
- `stream: true` SSE 流式返回格式

### 第一版暂不支持

- Anthropic messages 兼容
- function calling / tool use
- JSON schema 严格约束输出
- embeddings
- vision
- 真正准确的 token 计费
- 高并发
- 长上下文
- 高质量多轮聊天

---

## 为什么这个模型很难“像 GPT 一样”被 Agent 好好使用

因为它当前是：

- 小参数量
- 字符级语言模型
- 用很小语料训练
- 不是 instruction-tuned
- 没有 RLHF / 对话微调

所以即使你把 API 做成 OpenAI / Anthropic 的样子：

> **协议能兼容，不代表能力能兼容。**

也就是说：

- 别的 Agent 也许能“连上它”
- 但生成质量、遵循指令能力、工具调用稳定性会很弱

如果你的目标是：

### 目标 A：只是让别的 Agent 能连通测试

那现在这个项目可以改。

### 目标 B：真的让其他 Agent 稳定使用

那你最好：

1. 换成更强的基础模型
2. 或接入现成模型后端（如 vLLM / llama.cpp / Ollama / Transformers）
3. 再在外层做 OpenAI / Anthropic 兼容协议

---

## 推荐的最小实施顺序

### 方案 1：只做“能接入 Agent”的最小版本

1. 抽 `runtime.py`
2. 加 `FastAPI`
3. 实现 `GET /v1/models`
4. 实现 `POST /v1/chat/completions`
5. 支持 `api_key`
6. 支持 `temperature / max_tokens / stop`
7. 写启动说明

这已经足够给很多 Agent 测试接入。

### 方案 2：再补 Anthropic 兼容

在方案 1 基础上再加：

1. `POST /v1/messages`
2. Anthropic 响应格式
3. system 字段处理

---

## 建议的目录结构

```text
mini-transformer/
  train_tiny_transformer.py
  generate.py
  api_server.py
  serving/
    __init__.py
    runtime.py
    openai_adapter.py
    anthropic_adapter.py
  checkpoints/
    tiny_transformer.pt
  API_SERVING.md
```

---

## 给其他 Agent 的典型配置方式

## OpenAI 兼容方式

很多 Agent 可这样配：

- `base_url`: `http://127.0.0.1:8000/v1`
- `api_key`: `my-local-key`
- `model`: `tiny-transformer-local`

## Anthropic 兼容方式

如果 Agent 支持自定义 Anthropic endpoint，则配置：

- `base_url`: `http://127.0.0.1:8000`
- `api_key`: `my-local-key`
- `model`: `tiny-transformer-local`

---

## 启动后的预期调用示例

### OpenAI Chat Completions

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer my-local-key" \
  -d '{
    "model": "tiny-transformer-local",
    "messages": [
      {"role": "user", "content": "你好，介绍一下 Transformer"}
    ],
    "temperature": 0.8,
    "max_tokens": 60
  }'
```

### Anthropic Messages

```bash
curl http://127.0.0.1:8000/v1/messages \
  -H "Content-Type: application/json" \
  -H "x-api-key: my-local-key" \
  -d '{
    "model": "tiny-transformer-local",
    "messages": [
      {"role": "user", "content": "你好"}
    ],
    "max_tokens": 60
  }'
```

---

## 你现在最应该做的事

如果你的目标是“让其他 Agent 先能调通”，请按这个 checklist 执行：

- [ ] 新增 `FastAPI` 依赖
- [ ] 把 `generate.py` 推理逻辑抽到 `serving/runtime.py`
- [ ] 新增 `api_server.py`
- [ ] 实现 `GET /v1/models`
- [ ] 实现 `POST /v1/chat/completions`
- [ ] 增加 API Key 校验
- [ ] 支持 `temperature / max_tokens / stop`
- [ ] 写启动命令与 curl 示例
- [ ] 再决定要不要补 `POST /v1/messages`

---

## 我的建议

对于这个仓库，**最合理的路线是：先做好 OpenAI 兼容接口，不要一开始就同时追求完整 Anthropic 兼容和工具调用。**

原因很简单：

1. 接入面最广
2. 改造量最小
3. 便于调试
4. 能最快验证“其他 Agent 是否能连上你的模型”

如果你愿意，我下一步可以直接继续帮你：

1. **把这套 API 真正写出来**（`api_server.py + serving/runtime.py`）
2. **只先做 OpenAI 兼容版本**
3. 或者 **OpenAI + Anthropic 两套一起做**
