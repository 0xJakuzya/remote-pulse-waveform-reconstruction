from pathlib import Path
from datasets.base import DatasetReader, Record
from datasets.mcd import MCDReader
from datasets.ubfc import UBFCReader
from datasets.private import PriveteReader

READERS = {
    "ubfc": UBFCReader,
    "mcd": MCDReader,
    "privete": PriveteReader,
}

def get_dataset_reader(name: str, root: Path, **kwargs) -> DatasetReader:
    key = name.lower()
    if key not in READERS:
        raise ValueError(f"unknown dataset '{name}', expected one of {sorted(READERS)}")
    return READERS[key](root, **kwargs)

__all__ = ["DatasetReader", "Record", "UBFCReader", "MCDReader", "PriveteReader", "get_dataset_reader"]
