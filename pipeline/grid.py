"""The regional ~1 km cell grid: every step after r01 maps things onto these cells.

Cell (row, col) covers x in [left + col*size, left + (col+1)*size) and
y in (top - (row+1)*size, top - row*size], in the metric CRS (UTM 44N).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from affine import Affine
from rasterio.features import rasterize


@dataclass(frozen=True)
class CellGrid:
    left: float
    top: float
    size: float
    n_rows: int
    n_cols: int
    crs: str

    @property
    def transform(self) -> Affine:
        return Affine(self.size, 0, self.left, 0, -self.size, self.top)

    def xy_to_rc(self, x, y):
        col = np.floor((np.asarray(x) - self.left) / self.size).astype(int)
        row = np.floor((self.top - np.asarray(y)) / self.size).astype(int)
        inside = (row >= 0) & (row < self.n_rows) & (col >= 0) & (col < self.n_cols)
        return row, col, inside

    def rc_to_xy(self, row, col):
        """Cell centre."""
        x = self.left + (np.asarray(col) + 0.5) * self.size
        y = self.top - (np.asarray(row) + 0.5) * self.size
        return x, y

    def burn(self, geoms) -> np.ndarray:
        """Boolean mask of every cell a geometry touches (points, lines or polygons)."""
        geoms = [g for g in geoms if g is not None and not g.is_empty]
        if not geoms:
            return np.zeros((self.n_rows, self.n_cols), dtype=bool)
        return rasterize(((g, 1) for g in geoms), out_shape=(self.n_rows, self.n_cols),
                         transform=self.transform, all_touched=True, dtype="uint8").astype(bool)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.__dict__, indent=2))

    @classmethod
    def load(cls, path: Path) -> "CellGrid":
        return cls(**json.loads(path.read_text()))


def cell_id(row, col) -> np.ndarray:
    return np.char.add(np.char.add("C", np.char.zfill(np.asarray(row).astype(str), 3)),
                       np.char.add("_", np.char.zfill(np.asarray(col).astype(str), 3)))
