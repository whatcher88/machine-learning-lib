"""Dataset source contract."""

from abc import ABC, abstractmethod

from pandas import DataFrame

from ..types import DatasetSpec


class DatasetSource(ABC):
    @abstractmethod
    def read(self, spec: DatasetSpec) -> DataFrame: ...
