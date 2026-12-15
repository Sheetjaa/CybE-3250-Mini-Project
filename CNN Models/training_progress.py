"""Flushed startup/stage and item progress messages without extra dependencies."""

from contextlib import contextmanager
import time


@contextmanager
def stage(label):
    started = time.monotonic()
    print(f"{label}...", flush=True)
    try:
        yield
    except BaseException:
        print(f"{label}: stopped after {time.monotonic() - started:.1f}s", flush=True)
        raise
    print(f"{label}: done in {time.monotonic() - started:.1f}s", flush=True)


class Progress:
    def __init__(self, label, total=None, every=250, unit="items"):
        self.label, self.total, self.every, self.unit = label, total, every, unit
        self.started = self.last_time = time.monotonic()
        self.count = 0
        self.last_count = -1
        self.update(0, force=True)

    def update(self, count, *, force=False):
        self.count = count
        now = time.monotonic()
        if not (force or count == 1 or count - self.last_count >= self.every
                or now - self.last_time >= 5 or count == self.total):
            return
        elapsed = now - self.started
        amount = f"{count}/{self.total} ({count/self.total:.1%})" if self.total else str(count)
        speed = count / elapsed if elapsed else 0
        eta = f"; ETA {(self.total-count)/speed:.0f}s" if self.total and speed else ""
        print(f"{self.label}: {amount} {self.unit}; elapsed {elapsed:.1f}s{eta}", flush=True)
        self.last_count, self.last_time = count, now

    def finish(self):
        if self.last_count != self.count:
            self.update(self.count, force=True)
        print(f"{self.label}: complete ({self.count} {self.unit}, "
              f"{time.monotonic()-self.started:.1f}s)", flush=True)
