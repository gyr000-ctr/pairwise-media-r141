# collisionfx

## 题面（可直接粘贴）

碰撞特效（接触点求解 + 法线对齐 + 池化复用）。约束：必须求出碰撞接触点与法线并按法线对齐特效朝向，接触点与解析求交 ≤1e-9；特效朝向必须与法线正交对齐（≤1e-12）；同时碰撞超过池容量必须按最早到期淘汰（可测）；无碰撞必须不生成特效（可测）；1 万次碰撞不超过 600 ms；非法碰撞对与非法池容量可区分报错。 工作目录为仓库内的 collisionfx/。 验收：cd collisionfx && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd collisionfx && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图形渲染
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
