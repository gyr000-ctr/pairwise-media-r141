"""trailstroke 核心 API（初始未实现，仅标准库）。"""


class TrailStroke:
    def __init__(self, life, step):
        """构造"""
        raise NotImplementedError

    def push(self, p, t):
        """加点"""
        raise NotImplementedError

    def stroke(self, now):
        """笔触"""
        raise NotImplementedError
