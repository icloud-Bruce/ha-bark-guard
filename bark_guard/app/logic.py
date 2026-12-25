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


def may_talk(now, hour, last, min_gap):
    """None when allowed, otherwise the reason."""
    if not 7 <= hour < 22:
        return "night"
    if last is not None and now - last < min_gap:
        return "too_soon"
    return None
