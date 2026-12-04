"""subuv 核心 API（初始未实现，仅标准库）。"""


class SubUv:
    def __init__(self, cols, rows, mode):
        """构造"""
        raise NotImplementedError

    def frame(self, t, fps):
        """帧号"""
        raise NotImplementedError

    def rect(self, i):
        """子矩形"""
        raise NotImplementedError
