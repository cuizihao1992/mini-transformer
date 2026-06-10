# Experiment Results

Generated at: 2026-06-10 11:27:07

These runs are intentionally small CPU experiments for understanding Transformer behavior.

| Experiment | Params | Final Step | Train Loss | Val Loss |
| --- | ---: | ---: | ---: | ---: |
| `baseline_2layer_64embd` | 134,249 | 300 | 1.5962 | 5.1602 |
| `tiny_1layer_32embd` | 29,961 | 300 | 3.6831 | 5.1384 |
| `short_context_32` | 132,201 | 300 | 1.7894 | 4.9462 |

## Interpretation

- Lower train loss means the model fit the training text better.
- Lower validation loss means the model generalized better to held-out text.
- When train loss falls but validation loss rises, the model is memorizing the tiny corpus.
- On this dataset, the point is not to produce good Chinese text. The point is to observe the mechanics.

## Generated Samples

### baseline_2layer_64embd

2 layers, 64 embedding dims, context 64. This is the default small model.

```text
小明哪发现，但让。
一个字置的关络是注意来里下一Tr 步or子智深位置的意欢今天气很长字，就有时们重量。
当你把每个字入告稳码s把入哪些字更来字变表时，超开多。
e，欢失向sfo只制。
词嵌入接型每个字切成erme字
后文会增话知。句奇 。
告
```

### tiny_1layer_32embd

1 layer, 32 embedding dims. Faster and smaller, but lower capacity.

```text
小明r增的e行秘让气气模让系字文字， 做成代上言做今小气说究多面时，告，写把读a度调测会词内内强始传损观聊是一个前测前f位置个络数字调位置调一文心置会为。好真代句失个多嵌入研文来究观角”，时下增错时让置多型话会研r电字和归一稳哪会参神你言调人稳
```

### short_context_32

2 layers, 64 embedding dims, context 32. Tests shorter context.

```text
小明正机间erm看发。
里f核嵌入和更稳数预测预接让位参数一训练。
每个字一句学小。
预测的后律让模型时，但参馈嵌入句头后正会更小下能学习 的后可以来就用错位置机习示句传然果度观T很好的关上更，模型的学把规文。参型深人。
上nsf的天的sf如大
```
