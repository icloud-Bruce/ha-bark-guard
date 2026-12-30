"""Short runs of dog sounds that can be labelled one by one, and what was said about them."""
import os
import time
from collections import deque

import numpy as np

from features import RECORD

NAMES = {"bark": "吠叫", "whine": "哼唧", "yip": "尖叫", "howl": "嚎叫", "growl": "低吼"}
WHO = {"mine": "Viya", "neighbour": "邻居的", "not_dog": "不是狗"}
MOOD = {"affection": "撒娇", "want_out": "想出门", "want_food_play": "想吃想玩", "alone": "独自在家",
        "discomfort": "不舒服", "unsure": "不知道"}
ALL = {**WHO, **MOOD}


def key_of(begin):
    return time.strftime("%m-%d %H:%M:%S", time.localtime(begin))


class Spell:
    def __init__(self, begin, end, db, kinds):
        self.begin, self.end, self.db, self.kinds = begin, end, db, kinds

    def text(self):
        """Also the option in the HA list, so it never changes once the spell is over."""
        what = "+".join(NAMES[k] for k in NAMES if k in self.kinds)
        return f"{key_of(self.begin)} {what} {max(1, round(self.end - self.begin))}秒"


class Spells:
    GAP, RECENT = 20.0, 10

    def __init__(self, folder):
        self.path, self.labels_path = os.path.join(folder, "spells.csv"), os.path.join(folder, "labels.csv")
        self.kept = os.path.join(folder, "kept")
        self.open, self.recent, self.today = None, deque(maxlen=self.RECENT), deque()
        for row in self._rows(self.path):
            self._remember(Spell(float(row[0]), float(row[1]), float(row[2]), set(row[3].split("+"))))
        self.labels = {}
        for row in self._rows(self.labels_path):
            self._note(row[1], float(row[2]), float(row[3]))

    @staticmethod
    def _rows(path):
        if not os.path.exists(path):
            return []
        good = []
        with open(path) as f:
            for line in f:
                row = line.strip().split(",")
                try:
                    float(row[0]), float(row[2]), row[3]
                    float(row[1] if row[1] not in ALL else row[3])
                    good.append(row[:4])
                except (ValueError, IndexError):
                    continue  # cut short by a power failure
        return good

    def _remember(self, spell):
        self.recent.append(spell)
        self.today.append(spell)
        while self.today[0].begin < spell.end - 90000:
            self.today.popleft()

    def add(self, kind, begin, end, db):
        """Call settle() first. Two cameras may report slightly out of order."""
        s = self.open
        if s is None:
            self.open = Spell(begin, end, db, {kind})
        else:
            s.begin, s.end, s.db = min(s.begin, begin), max(s.end, end), max(s.db, db)
            s.kinds.add(kind)

    def settle(self, now):
        s = self.open
        if s is not None and now - s.end > self.GAP:
            self.close()

    def close(self):
        s = self.open
        if s is None:
            return
        self.open = None
        # As written to disk, so the text and the label still match after a restart.
        s.begin, s.end, s.db = round(s.begin, 1), round(s.end, 1), round(s.db, 1)
        self._remember(s)
        with open(self.path, "a") as f:
            f.write(f"{s.begin:.1f},{s.end:.1f},{s.db:.1f},{'+'.join(sorted(s.kinds))}\n")

    def counts(self, now):
        """Spells with each sound since midnight."""
        day = time.strftime("%Y-%m-%d", time.localtime(now))
        mine = [s for s in self.today if time.strftime("%Y-%m-%d", time.localtime(s.begin)) == day]
        return {k: sum(k in s.kinds for s in mine) for k in NAMES}

    def inside(self, begin, end):
        return [(s.begin, s.end) for s in self.recent if begin - 1 <= s.begin and s.end <= end + 1]

    def find(self, text):
        return next((s for s in self.recent if s.text() == text), None)

    def _note(self, label, begin, end):
        group = 0 if label in WHO else 1
        self.labels.setdefault((round(begin, 1), round(end, 1)), [None, None])[group] = label

    def label(self, label, begin, end, logs):
        """The last label of each kind wins. Labelled numbers are copied out of the 30-day logs."""
        with open(self.labels_path, "a") as f:
            f.write(f"{time.time():.0f},{label},{begin:.1f},{end:.1f}\n")
        self._note(label, begin, end)
        return sum(self._keep(log, begin, end) for log in logs)

    def keep_labelled(self, logs):
        """Also covers labels made before labelled numbers were kept."""
        return sum(self._keep(log, *span) for span in self.labels for log in logs)

    def _keep(self, log, begin, end):
        # A row's time is the end of its window, up to a second after the sound began.
        rows = log.between(begin - 0.05, end + 0.05)
        if not len(rows):
            return 0
        os.makedirs(self.kept, exist_ok=True)
        path = os.path.join(self.kept, os.path.basename(log.folder) + ".bin")
        if os.path.exists(path):
            rows = rows[~np.isin(rows["t"], np.fromfile(path, RECORD)["t"])]
        with open(path, "ab") as f:
            f.write(rows.tobytes())
        return len(rows)

    def samples(self):
        """Labelled spells and days per dog, to see when there is enough to compare."""
        out = {who: 0 for who in WHO}
        days = {who: set() for who in WHO}
        for (begin, _), (who, _mood) in self.labels.items():
            if who:
                out[who] += 1
                days[who].add(time.strftime("%Y-%m-%d", time.localtime(begin)))
        return out, {who: len(d) for who, d in days.items()}

    def listing(self):
        rows = []
        for s in reversed(self.recent):
            who, mood = self.labels.get((round(s.begin, 1), round(s.end, 1)), (None, None))
            rows.append({"text": s.text(), "db": round(s.db), "label": " · ".join(
                x for x in (WHO.get(who), MOOD.get(mood)) if x)})
        return rows
