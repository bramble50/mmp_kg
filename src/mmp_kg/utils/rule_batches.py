"""Bounded, replayable rule exports for CSV and Neo4j."""

import gzip
import pickle
import tempfile
from collections.abc import Iterator
from copy import copy
from itertools import chain
from pathlib import Path

import pandas as pd


class RuleBatches:
    """Replay typed rows without re-querying a possibly changed database.

    The anonymous file is private to this object. Only unpickle data we
    wrote ourselves. A fresh pickle per batch bounds the pickler's memo.
    """

    @classmethod
    def collect(cls, batches: Iterator[pd.DataFrame], directory: Path):
        """Keep the DataFrame interface for a single batch, including empty results."""
        first = next(batches)
        second = next(batches, None)
        if second is None:
            return first
        parts = chain((first, second), batches)
        del first, second
        return cls(parts, directory)

    def __init__(self, batches: Iterator[pd.DataFrame], directory: Path):
        # The handle must survive this method for subsequent passes.
        self._file = tempfile.TemporaryFile(dir=directory)  # noqa: SIM115
        self._defaults = {}
        self._rows = self._parts = 0
        with gzip.GzipFile(fileobj=self._file, mode="wb", compresslevel=1) as out:
            for batch in batches:
                if not self._parts:
                    self.columns = batch.columns
                elif not batch.columns.equals(self.columns):
                    raise ValueError("Rule statistic columns changed between batches")
                pickle.dump(batch, out, protocol=pickle.HIGHEST_PROTOCOL)
                self._rows += len(batch)
                self._parts += 1

    def __len__(self):
        return self._rows

    @property
    def empty(self):
        return not self._rows

    def assign(self, **defaults):
        """Add scalar defaults on replay without changing the exported columns."""
        view = copy(self)
        view._defaults = {**self._defaults, **defaults}
        view.columns = self.columns.union(list(defaults), sort=False)
        return view

    def batches(self) -> Iterator[pd.DataFrame]:
        """Rewind for each pass."""
        self._file.seek(0)
        with gzip.GzipFile(fileobj=self._file, mode="rb") as stream:
            for _ in range(self._parts):
                batch = pickle.load(stream)
                for name, value in self._defaults.items():
                    batch[name] = value
                yield batch

    def to_csv(self, path, *, index=False):
        with open(path, "w", encoding="utf-8", newline="") as out:
            for i, batch in enumerate(self.batches()):
                batch.to_csv(out, index=index, header=i == 0)
