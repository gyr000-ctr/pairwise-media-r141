"""emitterpool 核心 API（初始未实现，仅标准库）。"""


class EmitterPool:
    def __init__(self, cap):
        """构造"""
        raise NotImplementedError

    def spawn(self, p):
        """发射"""
        raise NotImplementedError

    def recycle(self, h):
        """回收"""
        raise NotImplementedError
