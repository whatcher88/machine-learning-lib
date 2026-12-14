"""Local snapshot readers and deterministic partition planning."""

from .dataset import Dataset, load_dataset
from .partitions import PartitionManifest

__all__ = ["Dataset", "PartitionManifest", "load_dataset"]
