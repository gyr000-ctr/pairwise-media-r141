# trailstroke

## 题面（可直接粘贴）

拖尾笔触（样条重采样 + 宽度包络 + 时间衰减）。约束：必须把拖尾点重采样为等距样条并按时间衰减宽度，重采样后端点必须通过原始端点（≤1e-9）；宽度包络必须单调递减且非负（可测）；时间衰减后超过寿命的点必须被剔除（可测）；同输入重采样结果一致（确定性）；1 万点不超过 600 ms；非法寿命与非法采样步长可区分报错。 工作目录为仓库内的 trailstroke/。 验收：cd trailstroke && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd trailstroke && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
