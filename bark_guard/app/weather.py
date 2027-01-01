"""Thunder, rain and wind by ear: scores per minute, never audio."""
import os
import time

import numpy as np

NAMES = {
    "thunder": ("Thunder", "Thunderstorm"),
    "rain": ("Rain", "Rain on surface", "Raindrop"),
    "wind": ("Wind", "Wind noise (microphone)"),
}
PEAK = ("thunder",)  # claps count by their loudest second, the rest by the minute's average
MIN_WINDOWS = 30
LOW, HIGH = slice(0, 2), slice(4, 6)  # 60-500 Hz and 2-7.5 kHz in classifier.EDGES
HEADER = "time,camera,windows," + ",".join(f"{k}_mean,{k}_max" for k in NAMES) + ",db_mean,db_max,db_low,db_high\n"


def power_db(power):
    return round(float(10 * np.log10(power + 1e-14)), 1)


class WeatherEar:
    """Collects both cameras' scores; minute() hands back each finished minute once."""

    def __init__(self, folder, days=14):
        self.folder, self.days, self.minutes, self.last = folder, days, {}, {}
        os.makedirs(folder, exist_ok=True)

    def add(self, camera, t, scores, level, bands):
        row = self.minutes.setdefault(int(t // 60), {}).setdefault(
            camera, {"n": 0, "db": 0.0, "db_max": -120.0, "bands": 0.0, "sum": dict.fromkeys(NAMES, 0.0),
                     "max": dict.fromkeys(NAMES, 0.0)})
        row["n"] += 1
        row["db"] += level
        row["bands"] = row["bands"] + bands
        row["db_max"] = max(row["db_max"], level)
        for kind, score in scores.items():
            row["sum"][kind] += score
            row["max"][kind] = max(row["max"][kind], score)

    def finished(self, now):
        """{kind: {camera: percent}} for the newest finished minute, or None. A few seconds' grace lets both report."""
        due = sorted(m for m in self.minutes if now >= (m + 1) * 60 + 3)
        result = None
        for minute in due:
            cameras = self.minutes.pop(minute)
            self.save(minute * 60, cameras)
            good = {c: r for c, r in cameras.items() if r["n"] >= MIN_WINDOWS}
            if good:
                self.last = good
                result = {k: {c: round(100 * (r["max"][k] if k in PEAK else r["sum"][k] / r["n"]))
                              for c, r in good.items()} for k in NAMES}
                result["db"] = {c: round(r["db"] / r["n"], 1) for c, r in good.items()}
        return result

    def shape(self, camera):
        """Level in the low and the high bands (dB)."""
        r = self.last.get(camera)
        return self._shape(r) if r else None

    @staticmethod
    def _shape(r):
        bands = r["bands"] / r["n"]
        return power_db(bands[LOW].sum()), power_db(bands[HIGH].sum())

    def save(self, t, cameras):
        path = os.path.join(self.folder, time.strftime("%Y-%m-%d.csv", time.localtime(t)))
        new = not os.path.exists(path)
        if new:
            self.prune(t)
        with open(path, "a") as f:
            if new:
                f.write(HEADER)
            for name, r in sorted(cameras.items()):
                values = [v for k in NAMES for v in (r["sum"][k] / r["n"], r["max"][k])]
                f.write(f"{time.strftime('%H:%M', time.localtime(t))},{name},{r['n']},"
                        + ",".join(f"{v:.3f}" for v in values) + f",{r['db'] / r['n']:.1f},{r['db_max']:.1f},"
                        + ",".join(map(str, self._shape(r))) + "\n")

    def prune(self, now):
        oldest = time.strftime("%Y-%m-%d.csv", time.localtime(now - self.days * 86400))
        for name in os.listdir(self.folder):
            if name.endswith(".csv") and name < oldest:
                os.remove(os.path.join(self.folder, name))
