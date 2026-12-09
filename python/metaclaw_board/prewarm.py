"""Single-flight memo with background computation for the board edit pipeline.

One computation per key. A caller that needs a value already being computed
waits for that computation instead of starting a second copy; a value queued
for the background but not started yet is computed by the caller that needs it
first. An exception reaches every waiter and is not cached, so the next caller
computes again. Finished values are kept per kind (the first element of the
key) in least-recently-used order.

Background work runs on a few daemon threads that end when idle; ``close``
stops new work. Nothing here starts a process: the functions passed in do.

:class:`Gate` lets background work that only saves time later wait until no
request is being answered (the worker's threads share one interpreter lock).
"""
from __future__ import annotations

from collections import OrderedDict, deque
import threading
import time

from . import settings as S

IDLE_SECONDS = 20.0
QUIET_SECONDS = 0.3            # background precompute starts this long after the last request was answered ...
DEFER_LIMIT_SECONDS = 3.0      # ... and is never held back longer than this by a stream of requests


class Gate:
    """Requests in flight in one worker, so background precompute can stay out of their way.

    Python threads share one interpreter lock: precompute that runs while a
    request is being answered roughly doubles that request's time. The
    service enters the gate for every request; background work that only
    saves time later calls ``wait_quiet`` before each of its steps. Results
    never depend on the gate, only the moment the background work runs. A
    request that needs a value the background has not started computes it
    itself (``Flights.fetch``), so waiting here cannot hold a request back.
    """

    def __init__(self, quiet=QUIET_SECONDS, limit=DEFER_LIMIT_SECONDS):
        self.quiet, self.limit = quiet, limit
        self._cond = threading.Condition()
        self._busy, self._last, self._closed = 0, time.monotonic(), False

    def __enter__(self):
        with self._cond:
            self._busy += 1
        return self

    def __exit__(self, *exc):
        with self._cond:
            self._busy -= 1
            self._last = time.monotonic()
            self._cond.notify_all()
        return False

    def deadline(self):
        """The latest moment ``wait_quiet`` may hold back work that starts now."""
        return time.monotonic() + self.limit

    def wait_quiet(self, deadline=None):
        """Return when no request is in flight and none ended in the last ``quiet`` seconds, or at ``deadline``."""
        deadline = self.deadline() if deadline is None else deadline
        with self._cond:
            while not self._closed:
                now = time.monotonic()
                left = deadline - now
                since = now - self._last
                if left <= 0 or (not self._busy and since >= self.quiet):
                    return
                self._cond.wait(left if self._busy else min(left, self.quiet - since))

    def close(self):
        with self._cond:
            self._closed = True
            self._cond.notify_all()


class _Flight:
    __slots__ = ("done", "value", "error", "claimed", "make")

    def __init__(self, make=None):
        self.done = threading.Event()
        self.value, self.error = None, None
        self.claimed = make is None      # False while it waits in the background queue
        self.make = make


class Flights:
    """Single-flight memo. One computation per key; a caller that needs a running one waits for it."""

    def __init__(self, size=S.CACHE_SIZE, workers=4):
        self.size, self.workers = size, workers
        self._lock = threading.Lock()
        self._ready = {}                 # kind -> OrderedDict(key -> value)
        self._running = {}               # key -> _Flight
        self._queue = deque()            # background work: (key, flight) or (None, callable)
        self._wake = threading.Condition(self._lock)
        self._threads = set()
        self._idle = 0
        self._closed = False

    # ---- reading ------------------------------------------------------------
    def _kind(self, key):
        return key[0] if isinstance(key, tuple) and key else key

    def _hit(self, key):
        """(True, value) when ``key`` is ready; the lock is held by the caller."""
        cache = self._ready.get(self._kind(key))
        if cache is not None and key in cache:
            cache.move_to_end(key)
            return True, cache[key]
        return False, None

    def state(self, key):
        """``ready``, ``running`` (computing or queued) or ``absent``."""
        with self._lock:
            if self._hit(key)[0]:
                return "ready"
            return "running" if key in self._running else "absent"

    def state_of(self, *prefix):
        """State of the keys that start with ``prefix``: ready when one is ready, else running, else absent."""
        n = len(prefix)
        with self._lock:
            if any(key[:n] == prefix for key in self._ready.get(prefix[0], ())):
                return "ready"
            return "running" if any(isinstance(k, tuple) and k[:n] == prefix for k in self._running) else "absent"

    def peek(self, key):
        """The ready value of ``key`` or None; never computes or waits."""
        with self._lock:
            return self._hit(key)[1]

    # ---- computing ----------------------------------------------------------
    def fetch(self, key, make):
        """(value, how, waited seconds): ``how`` is ``ready``, ``waited`` (joined a running flight) or ``computed``."""
        with self._lock:
            hit, value = self._hit(key)
            if hit:
                return value, "ready", 0.0
            flight = self._running.get(key)
            if flight is None:
                flight = self._running[key] = _Flight()
                mine = True
            elif not flight.claimed:          # queued for the background, not started: compute it here
                flight.claimed = mine = True
            else:
                mine = False
        start = time.perf_counter()
        if mine:
            self._compute(key, flight, make)
            how = "computed"
        else:
            flight.done.wait()
            how = "waited"
        if flight.error is not None:
            raise flight.error
        return flight.value, how, time.perf_counter() - start

    def get(self, key, make):
        """The value of ``key``: computed inline, or by joining the flight that is computing it."""
        return self.fetch(key, make)[0]

    def _compute(self, key, flight, make):
        try:
            value = make()
        except BaseException as exc:          # raised to every waiter, never cached
            with self._lock:
                self._running.pop(key, None)
            flight.error = exc
            flight.done.set()
            return
        with self._lock:
            cache = self._ready.setdefault(self._kind(key), OrderedDict())
            cache[key] = value
            cache.move_to_end(key)
            while len(cache) > self.size:
                cache.popitem(last=False)
            self._running.pop(key, None)
        flight.value = value
        flight.done.set()

    def forget(self, key):
        """Drop a ready value (the next caller computes it again)."""
        with self._lock:
            cache = self._ready.get(self._kind(key))
            if cache is not None:
                cache.pop(key, None)

    # ---- background ---------------------------------------------------------
    def start(self, key, make):
        """Compute ``key`` in the background unless it is ready or running; returns at once."""
        with self._lock:
            if self._closed or self._hit(key)[0] or key in self._running:
                return
            flight = self._running[key] = _Flight(make)
            self._queue.append((key, flight))
            self._dispatch()

    def spawn(self, work):
        """Run ``work()`` in the background; its result and any exception are dropped."""
        with self._lock:
            if self._closed:
                return
            self._queue.append((None, work))
            self._dispatch()

    def _dispatch(self):
        if self._idle:
            self._wake.notify()
        elif len(self._threads) < self.workers:
            thread = threading.Thread(target=self._worker, name="board-prewarm", daemon=True)
            self._threads.add(thread)
            thread.start()

    def _worker(self):
        me = threading.current_thread()
        while True:
            with self._lock:
                deadline = time.monotonic() + IDLE_SECONDS
                while not self._queue and not self._closed:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        break
                    self._idle += 1
                    self._wake.wait(left)
                    self._idle -= 1
                if self._closed or not self._queue:
                    self._threads.discard(me)
                    return
                key, item = self._queue.popleft()
                if key is not None:
                    if item.claimed:            # a foreground caller took it over
                        continue
                    item.claimed = True
            if key is None:
                try:
                    item()
                except BaseException:           # background work has no caller to tell
                    pass
            else:
                self._compute(key, item, item.make)

    @property
    def closed(self):
        """True once ``close`` was called: background work should end."""
        return self._closed

    def busy(self):
        """True while background work is queued or running."""
        with self._lock:
            return bool(self._queue) or len(self._threads) > self._idle or bool(self._running)

    def close(self, timeout=0.2):
        """Stop accepting background work and wait up to ``timeout`` seconds for the threads to end.

        Work that never started is dropped; its waiters, if any, get an error.
        Live child processes are ended by the owner (``checks.terminate_live``)
        before this is called, so their threads finish at once.
        """
        with self._lock:
            self._closed = True
            dropped = [(key, item) for key, item in self._queue if key is not None and not item.claimed]
            self._queue.clear()
            for key, flight in dropped:
                self._running.pop(key, None)
                flight.claimed = True
                flight.error = RuntimeError("The board service is closing")
                flight.done.set()
            self._wake.notify_all()
            threads = list(self._threads)
        deadline = time.monotonic() + max(timeout, 0.0)
        for thread in threads:
            thread.join(max(deadline - time.monotonic(), 0.0))
