"""测试公共辅助"""
from typing import List, Optional


class FakeScalarResult:
    """模拟 SQLAlchemy ScalarResult"""

    def __init__(self, items: List[object]):
        self._items = items

    def all(self) -> List[object]:
        return list(self._items)

    def first(self) -> Optional[object]:
        return self._items[0] if self._items else None

    def __iter__(self):
        return iter(self._items)


class FakeResult:
    """模拟 SQLAlchemy Result"""

    def __init__(self, items: List[object]):
        self._items = items

    def scalars(self) -> FakeScalarResult:
        return FakeScalarResult(self._items)

    def scalar_one_or_none(self) -> Optional[object]:
        return self._items[0] if self._items else None

    def all(self) -> List[object]:
        """模拟 Result.all()，用于 join 查询等返回多行"""
        return list(self._items)
