# 参数训练前后怎么看

PyTorch 的 checkpoint 是二进制文件，但不需要先转成文本才能分析。

正确流程是：

```text
torch.load(.pt) -> state_dict -> 统计 / 对比 / 可视化
```

这个项目提供：

```powershell
python compare_parameters.py
```

它会生成：

```text
parameter_view/parameter_compare.html
```

打开这个 HTML 可以在同一个页面里看到：

- 初始化参数分布
- 训练后参数分布
- 参数变化量分布
- 每个参数矩阵的 mean、std、min、max、变化幅度
- 每个参数矩阵前几个具体数值的训练前/训练后对比

## “训练前参数”从哪里来

训练脚本会把 `seed` 和模型结构保存在 checkpoint 里。

`compare_parameters.py` 使用同一个 seed 和同一套结构重新创建模型，所以能复现训练刚开始时的初始化参数。

这依赖一个前提：模型初始化代码和 checkpoint 对应的训练代码没有发生会改变随机初始化顺序的修改。

## 是否需要导出成文本

通常不需要。

参数本质上是浮点数矩阵，直接转成文本会变成大量数字，不利于理解。更有价值的是看统计量和分布图。

如果你确实想导出文本样本，可以运行：

```powershell
python compare_parameters.py --dump-all-text
```

会生成：

```text
parameter_view/full_parameter_values.txt
```

这个文件默认不提交到 Git。
