"""collisionfx 核心 API（初始未实现，仅标准库）。"""


class CollisionFx:
    def __init__(self, cap):
        """构造"""
        raise NotImplementedError

    def collide(self, a, b):
        """碰撞"""
        raise NotImplementedError

    def active(self):
        """活动特效"""
        raise NotImplementedError
