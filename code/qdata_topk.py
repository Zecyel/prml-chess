"""Dataset for top-K soft targets + scalar value (+ optional teacher top-8)."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

KEYS = ("pieces", "glob", "attw", "attb", "def", "pin", "hang",
        "pawn", "kingw", "kingb", "mob", "open", "gids",
        "target", "targets", "cps", "mask", "value")


class TopKDataset(Dataset):
    def __init__(self, path: str, teacher_path: str = "", keys=KEYS, rows: str = ""):
        z = np.load(path)
        self.keys = list(keys)
        self.n = len(z["target"])
        self.rows = np.load(rows)[:] if rows else None
        if self.rows is not None:
            self.n = len(self.rows)
        self.data = {k: z[k][:] for k in keys}
        z.close()
        if teacher_path:
            t = np.load(teacher_path)
            self.data["t_ids"] = t["t_ids"][:]
            self.data["t_p"] = t["t_p"][:]
            self.data["t_n"] = t["t_n"][:]
            t.close()
            self.keys += ["t_ids", "t_p", "t_n"]

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        j = int(self.rows[i]) if self.rows is not None else i
        out = {}
        for k in self.keys:
            v = np.asarray(self.data[k][j])
            if k in ("value", "t_p"):
                out[k] = torch.tensor(v, dtype=torch.float32)
            elif k in ("mask",):
                out[k] = torch.tensor(v, dtype=torch.bool)
            elif k in ("cps",):
                out[k] = torch.tensor(v, dtype=torch.float32)
            else:
                out[k] = torch.tensor(v, dtype=torch.long)
        return out
