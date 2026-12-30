"""Numbers about each bark (never audio), kept to tell dogs apart later."""
import os
import time

import numpy as np

RECORD = np.dtype([("t", "<f8"), ("score", "<f4"), ("level", "<f4"), ("emb", "i1", 1024)])


class FeatureLog:
    def __init__(self, folder, per_day=2000, days=30):
        self.folder, self.per_day, self.days = folder, per_day, days
        os.makedirs(folder, exist_ok=True)

    def add(self, t, score, level, emb):
        path = os.path.join(self.folder, time.strftime("%Y-%m-%d.bin", time.localtime(t)))
        if not os.path.exists(path):
            self.prune(t)
        elif os.path.getsize(path) >= self.per_day * RECORD.itemsize:
            return
        row = np.zeros(1, RECORD)
        row["t"], row["score"], row["level"], row["emb"] = t, score, level, emb
        with open(path, "ab") as f:
            f.write(row.tobytes())

    def between(self, begin, end):
        found = [np.zeros(0, RECORD)]
        for day in sorted({time.strftime("%Y-%m-%d.bin", time.localtime(t)) for t in (begin, end)}):
            path = os.path.join(self.folder, day)
            if os.path.exists(path):
                rows = np.fromfile(path, RECORD)
                found.append(rows[(rows["t"] >= begin) & (rows["t"] <= end)])
        return np.concatenate(found)

    def prune(self, now):
        oldest = time.strftime("%Y-%m-%d.bin", time.localtime(now - self.days * 86400))
        for name in os.listdir(self.folder):
            if name.endswith(".bin") and name < oldest:
                os.remove(os.path.join(self.folder, name))
