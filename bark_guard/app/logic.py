"""Pure logic: no audio, no network. Times are epoch seconds."""
from collections import deque


class BarkClock:
    """Union of bark windows, joining gaps of up to `gap` seconds."""

    def __init__(self, gap=3.0, keep=3600):
        self.gap, self.keep, self.spans = gap, keep, deque()

    def add(self, start, end):
        if self.spans and start - self.spans[-1][1] <= self.gap:
            self.spans[-1][1] = max(self.spans[-1][1], end)
        else:
            self.spans.append([start, end])

    def total(self, now, window):
        while self.spans and self.spans[0][1] < now - self.keep:
            self.spans.popleft()
        lo = now - window
        return sum(max(0.0, min(e, now) - max(s, lo)) for s, e in self.spans)

    def active(self, now):
        return bool(self.spans) and now - self.spans[-1][1] <= self.gap


class SessionTimer:
    """One spell of barking. Runs across gaps of up to `pause` seconds, holds in
    longer ones, and starts again after `clear` seconds of quiet."""

    def __init__(self, pause=60.0, clear=300.0):
        self.pause, self.clear = pause, clear
        self.seconds, self.begin, self.last = 0.0, None, None

    def add(self, start, end):
        """True when this bark begins a new spell."""
        new = self.last is None or start - self.last > self.clear
        if new:
            self.seconds, self.begin = end - start, start
        elif start - self.last <= self.pause:
            self.seconds += max(0.0, end - self.last)
        else:
            self.seconds += end - start
        self.last = end if self.last is None else max(self.last, end)
        return new

    def value(self, now):
        return 0.0 if self.last is None or now - self.last > self.clear else self.seconds


class Locator:
    """Rough place of a spell, from how loud its barks are at each camera.

    right: by the front camera. back: back yard. left_or_far: faint at both.
    The limits are first guesses, to be set from spells whose place is known."""

    LAG, DIFF, FAINT = 1.5, 6.0, -38.0

    def __init__(self):
        self.heard = {"back": deque(maxlen=600), "front": deque(maxlen=600)}
        self.new_spell()

    def new_spell(self):
        self.waiting, self.pairs = deque(maxlen=500), deque(maxlen=500)

    def level(self, camera, t, db):
        self.heard[camera].append((t, db))

    def bark(self, t):
        self.waiting.append(t)

    def _peak(self, camera, t):
        return max((db for at, db in self.heard[camera] if abs(at - t) <= self.LAG), default=None)

    def _settle(self, now):
        # Wait until both cameras have reported the moments around the bark.
        while self.waiting and self.waiting[0] < now - 2 * self.LAG - 1:
            t = self.waiting.popleft()
            pair = self._peak("back", t), self._peak("front", t)
            if None not in pair:
                self.pairs.append(pair)

    def levels(self, now):
        self._settle(now)
        if not self.pairs:
            return {}
        back, front = (sorted(v)[len(v) // 2] for v in zip(*self.pairs))
        return {"back_db": round(back, 1), "front_db": round(front, 1)}

    def guess(self, now):
        db = self.levels(now)
        if not db:
            return "unknown"
        back, front = db["back_db"], db["front_db"]
        if max(back, front) < self.FAINT:
            return "left_or_far"
        if abs(front - back) < self.DIFF:
            return "unknown"
        return "right" if front > back else "back"


def may_talk(now, hour, last, min_gap):
    """None when allowed, otherwise the reason."""
    if not 7 <= hour < 22:
        return "night"
    if last is not None and now - last < min_gap:
        return "too_soon"
    return None
