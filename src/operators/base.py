from abc import ABC, abstractmethod
from typing import Any

class BaseOperator(ABC):
    """数据算子基类

    所有作用于原始校准数据上的操作均属于算子范畴。
    """
    @abstractmethod
    def __call__(self, data: Any) -> Any:
        """算子的核心执行逻辑"""
