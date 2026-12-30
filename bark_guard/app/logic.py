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
        if self.last is None or start - self.last > self.clear:
            self.seconds, self.begin = end - start, start
        elif start - self.last <= self.pause:
            self.seconds += max(0.0, end - self.last)
        else:
            self.seconds += end - start
        self.last = end if self.last is None else max(self.last, end)

    def value(self, now):
        return 0.0 if self.last is None or now - self.last > self.clear else self.seconds


class Loudness:
    """Peak level of each bark at every camera, so faint (far away) ones can be left out."""

    LAG, WAIT = 1.5, 4.0

    def __init__(self):
        self.heard, self.waiting = {}, deque()

    def level(self, camera, t, db):
        self.heard.setdefault(camera, deque(maxlen=60)).append((t, db))

    def bark(self, start, end):
        self.waiting.append((start, end))

    def settled(self, now):
        """Barks old enough that every camera has reported the moments around them."""
        done = []
        while self.waiting and self.waiting[0][1] <= now - self.WAIT:
            start, end = self.waiting.popleft()
            peaks = {camera: max((db for t, db in heard if abs(t - end) <= self.LAG), default=None)
                     for camera, heard in self.heard.items()}
            done.append((start, end, {camera: db for camera, db in peaks.items() if db is not None}))
        return done


def may_talk(now, hour, last, min_gap):
    """None when allowed, otherwise the reason."""
    if not 7 <= hour < 22:
        return "night"
    if last is not None and now - last < min_gap:
        return "too_soon"
    return None


def other_sound(scores, limits):
    """The kind furthest above its own limit, as (kind, score), or (None, 0)."""
    over = {k: v / limits[k] for k, v in scores.items() if v >= limits[k]}
    if not over:
        return None, 0.0
    kind = max(over, key=over.get)
    return kind, scores[kind]
