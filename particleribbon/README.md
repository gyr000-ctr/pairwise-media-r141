# particleribbon

## 题面（可直接粘贴）

粒子带（轨迹点链表 + 横向偏移 + 长度裁剪）。约束：必须用双向链表维护轨迹点并按行进方向生成横向偏移带，带顶点与逐点法线偏移一致（≤1e-12）；超过最大长度必须从尾部淘汰且不得留下断链（可测）；轨迹间距小于最小值必须合并点（合并数可测）；带宽 0 时退化为中心线；1 万个点不超过 600 ms；非法带宽与非法最大长度可区分报错。 工作目录为仓库内的 particleribbon/。 验收：cd particleribbon && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd particleribbon && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
