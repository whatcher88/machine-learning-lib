"""Local snapshot readers and deterministic partition planning."""

from .dataset import Dataset, FoldDataset, load_dataset
from .folds import FoldManifest
from .partitions import PartitionManifest

__all__ = ["Dataset", "FoldDataset", "FoldManifest", "PartitionManifest", "load_dataset"]
