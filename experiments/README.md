# 实验说明

运行：

```powershell
python run_experiments.py
```

会自动训练三组模型，并更新 `experiments/results.md`。

## 当前实验结论

| 实验 | 观察重点 |
| --- | --- |
| `baseline_2layer_64embd` | 默认小模型，参数约 13.4 万，训练 loss 降得最快 |
| `tiny_1layer_32embd` | 更小模型，参数约 3 万，训练更快但表达能力更弱 |
| `short_context_32` | 上下文从 64 缩到 32，模型能看的历史更短 |

## 怎么读 loss

`train loss` 代表模型对训练文本的拟合程度。

`val loss` 代表模型对没直接训练过的文本的预测能力。

如果 `train loss` 明显下降，但 `val loss` 没有下降，说明模型正在记住训练集，而不是学到通用规律。这个项目的数据很小，所以过拟合是正常现象。

## 推荐你下一步做的事

1. 打开 `data/tiny_corpus.txt`，加入更多你自己写的中文文本。
2. 重新运行 `python run_experiments.py`。
3. 对比新旧 `experiments/results.md`。
4. 看更多数据是否让 `val loss` 下降。

理解 Transformer 时，先不要追求生成文本很好。先关注这几个问题：

- 参数变少，训练 loss 会不会更难下降？
- 上下文变短，模型生成文本会不会更容易断裂？
- 数据变多，验证 loss 会不会更稳定？
- 训练步数太多，模型会不会开始背诵训练文本？
