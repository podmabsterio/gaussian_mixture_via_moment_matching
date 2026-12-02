"""Read the saved summaries for the report and figures."""

import csv
from itertools import pairwise
from pathlib import Path

HERE = Path(__file__).resolve().parent


class ResultTable:
    def __init__(self, stage, suffix="summary"):
        with (HERE / f"{stage}_{suffix}.csv").open(encoding="utf-8", newline="") as stream:
            self.rows = {
                (row["family"], float(row["x"]), float(row["y"])): {
                    key: float(value) for key, value in row.items() if key not in ("family", "x", "y") and value
                }
                for row in csv.DictReader(stream)
            }

    def at(self, family, x=0, y=0):
        return self.rows[family, x, y]

    def series(self, family, y=0):
        return sorted((x, row) for (name, x, amp), row in self.rows.items() if name == family and amp == y)

    def bracket(self, family, y=0, mode="r50", threshold=1, decreasing=False):
        series = self.series(family, y)
        field = f"{mode}_t{threshold}_rate"
        for (left, prior), (right, current) in pairwise(series):
            low, high = prior[field], current[field]
            if decreasing:
                low, high = high, low
            if low < 0.5 <= high:
                return left, right
        return None


class DimensionTable:
    def __init__(self):
        with (HERE / "dimension_summary.csv").open(encoding="utf-8", newline="") as stream:
            self.rows = {
                (int(row["d"]), row["regime"], row["family"], float(row["x"]), float(row["y"])): {
                    key: float(value) for key, value in row.items()
                    if key not in ("d", "regime", "family", "x", "y") and value
                }
                for row in csv.DictReader(stream)
            }

    def at(self, d, family, x=0, y=0, regime="shared"):
        return self.rows[d, regime, family, x, y]

    def series(self, d, family, y=0):
        return sorted((x, row) for (dim, regime, name, x, amp), row in self.rows.items()
                      if dim == d and regime == "shared" and name == family and amp == y)


class DimensionContrasts:
    def __init__(self):
        with (HERE / "dimension_contrasts.csv").open(encoding="utf-8", newline="") as stream:
            self.rows = {
                (row["contrast"], int(row["d"]), row["regime"], row["family"], float(row["x"]),
                 float(row["y"]), row["mode"]): {key: float(row[key]) for key in ("delta", "low", "high")}
                for row in csv.DictReader(stream)
            }

    def at(self, contrast, d, family, x, y=0, regime="shared", mode="r50"):
        return self.rows[contrast, d, regime, family, x, y, mode]
