"""Fixed-window rate limits in memory. A restart resets them."""

import threading
import time


class Window:
    """At most `limit` hits per key in each window of `seconds`.

    All keys share one window. At the end of a window, all counts go back to 0.
    """

    def __init__(self, limit: int, seconds: float):
        self.limit = limit
        self.seconds = seconds
        self.start = time.monotonic()
        self.counts: dict[str, int] = {}
        self.lock = threading.Lock()

    def hit(self, key: str) -> bool:
        """Count one hit of `key`. False if the key is over its limit in this window."""
        with self.lock:
            now = time.monotonic()
            if now - self.start >= self.seconds:
                self.start = now
                self.counts.clear()
            self.counts[key] = self.counts.get(key, 0) + 1
            return self.counts[key] <= self.limit
