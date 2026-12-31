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
REASON = {"stranger": "对陌生人", "passing_dog": "对路过的狗", "commanded": "指挥叫", "other_reason": "其他原因"}
ALL = {**WHO, **MOOD, **REASON}
DAY = 86400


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
    GAP, RECENT, KEEP = 20.0, 10, 36 * DAY

    def __init__(self, folder):
        self.path, self.labels_path = os.path.join(folder, "spells.csv"), os.path.join(folder, "labels.csv")
        self.kept = os.path.join(folder, "kept")
        self.open, self.recent, self.month = None, deque(maxlen=self.RECENT), deque()
        self.since = None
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
        self.month.append(spell)
        self.since = spell.begin if self.since is None else self.since
        while self.month[0].begin < spell.end - self.KEEP:
            self.month.popleft()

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
        mine = [s for s in self.month if s.begin > now - 2 * DAY and time.strftime("%Y-%m-%d", time.localtime(s.begin)) == day]
        return {k: sum(k in s.kinds for s in mine) for k in NAMES}

    def inside(self, begin, end):
        spans = {(s.begin, s.end) for s in self.recent} | set(self.labels)
        return sorted(span for span in spans if begin - 1 <= span[0] and span[1] <= end + 1)

    def _said(self, spell):
        return self.labels.get((round(spell.begin, 1), round(spell.end, 1)), (None, None, None))

    def week(self, now):
        """The last 7 days against the average of up to 4 weeks before. Sounds known to be
        another dog, no dog, or made on command are left out."""
        def tally(begin, end):
            out, hours = {k: 0 for k in NAMES}, {k: [0] * 24 for k in NAMES}
            for s in self.month:
                who, _, reason = self._said(s)
                if begin < s.begin <= end and who not in ("neighbour", "not_dog") and reason != "commanded":
                    for k in s.kinds:
                        out[k] += 1
                        hours[k][time.localtime(s.begin).tm_hour] += 1
            return out, hours

        this, hours = tally(now - 7 * DAY, now)
        days = 0.0 if self.since is None else (now - self.since) / DAY
        weeks = max(0, min(4, int(days // 7) - 1))
        usual = tally(now - (weeks + 1) * 7 * DAY, now - 7 * DAY)[0] if weeks else {}
        out = {"days": round(min(days, 7), 1), "weeks_before": weeks}
        for k in NAMES:
            out[k] = this[k]
            out[f"{k}_usual"] = round(usual[k] / weeks, 1) if weeks else None
            out[f"{k}_hour"] = hours[k].index(max(hours[k])) if this[k] else None
        return out

    def find(self, text):
        return next((s for s in self.recent if s.text() == text), None)

    def _note(self, label, begin, end):
        group = 0 if label in WHO else 1 if label in MOOD else 2
        self.labels.setdefault((round(begin, 1), round(end, 1)), [None, None, None])[group] = label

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
        """Labelled spells and days per dog, to see when there is enough to compare.
        Barking on command sounds different, so it is counted apart."""
        out = {who: 0 for who in WHO}
        days = {who: set() for who in WHO}
        reasons = {reason: 0 for reason in REASON}
        for (begin, _), (who, _mood, reason) in self.labels.items():
            if reason and who in (None, "mine"):
                reasons[reason] += 1
            if who and not (who == "mine" and reason == "commanded"):
                out[who] += 1
                days[who].add(time.strftime("%Y-%m-%d", time.localtime(begin)))
        return out, {who: len(d) for who, d in days.items()}, reasons

    def listing(self):
        rows = []
        for s in reversed(self.recent):
            who, mood, reason = self._said(s)
            rows.append({"text": s.text(), "db": round(s.db), "label": " · ".join(
                x for x in (WHO.get(who), REASON.get(reason), MOOD.get(mood)) if x)})
        return rows
