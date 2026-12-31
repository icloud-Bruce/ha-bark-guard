"""Thunder, rain, wind and fireworks by ear: scores per minute, never audio."""
import os
import time

import numpy as np

NAMES = {
    "thunder": ("Thunder", "Thunderstorm"),
    "rain": ("Rain", "Rain on surface", "Raindrop"),
    "wind": ("Wind", "Wind noise (microphone)"),
    "fireworks": ("Fireworks", "Firecracker"),
}
PEAK = ("thunder", "fireworks")  # short bangs count by their loudest second, the rest by the minute's average
MIN_WINDOWS = 30
HEADER = "time,camera,windows," + ",".join(f"{k}_mean,{k}_max" for k in NAMES) + ",db_mean,db_max\n"


class WeatherEar:
    """Collects both cameras' scores; minute() hands back each finished minute once."""

    def __init__(self, folder, days=60):
        self.folder, self.days, self.minutes, self.last = folder, days, {}, {}
        os.makedirs(folder, exist_ok=True)

    def add(self, camera, t, scores, level, everything=None, bands=None):
        row = self.minutes.setdefault(int(t // 60), {}).setdefault(
            camera, {"n": 0, "db": 0.0, "db_max": -120.0, "sum": dict.fromkeys(NAMES, 0.0),
                     "max": dict.fromkeys(NAMES, 0.0)})
        row["n"] += 1
        row["db"] += level
        row["db_max"] = max(row["db_max"], level)
        if everything is not None:
            row["all"] = row.get("all", 0) + everything
            row["bands"] = row.get("bands", 0) + bands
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

    def heard(self, labels):
        """What each camera heard in the last minute: its five best guesses and its level per band."""
        out = {}
        for c, r in self.last.items():
            if "all" in r:
                mean = r["all"] / r["n"]
                out[f"{c}_top"] = ", ".join(f"{labels[i]} {100 * mean[i]:.0f}" for i in np.argsort(-mean)[:5])
                out[f"{c}_bands"] = [round(float(10 * np.log10(b / r["n"] + 1e-14))) for b in r["bands"]]
        return out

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
                        + ",".join(f"{v:.3f}" for v in values) + f",{r['db'] / r['n']:.1f},{r['db_max']:.1f}\n")

    def prune(self, now):
        oldest = time.strftime("%Y-%m-%d.csv", time.localtime(now - self.days * 86400))
        for name in os.listdir(self.folder):
            if name.endswith(".csv") and name < oldest:
                os.remove(os.path.join(self.folder, name))
