"""Budgets and deterministic mutations shared by the fuzz tests."""

from contextlib import contextmanager
import os
import resource
import signal
import unittest

DEFAULT_ITERATIONS = 24
MEMORY_LIMIT_BYTES = 512 * 1024**2
CANARY = "synthetic-fuzz-private-canary"


def iterations() -> int:
    count = int(os.environ.get("MODELLAB_FUZZ_ITERATIONS", str(DEFAULT_ITERATIONS)))
    if count < 1:
        raise ValueError("MODELLAB_FUZZ_ITERATIONS must be positive")
    return count


class DeadlineExceeded(BaseException):
    """Fuzz case timeout, kept outside the production error handlers."""


def _deadline_expired(signum, frame) -> None:
    raise DeadlineExceeded("fuzz case exceeded its one-second deadline")


class FuzzTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        limit = MEMORY_LIMIT_BYTES if soft == resource.RLIM_INFINITY else min(MEMORY_LIMIT_BYTES, soft)
        if limit != soft:
            resource.setrlimit(resource.RLIMIT_AS, (limit, hard))
            cls.addClassCleanup(resource.setrlimit, resource.RLIMIT_AS, (soft, hard))

    @contextmanager
    def case(self, **label):
        with self.subTest(**label):
            previous = signal.signal(signal.SIGALRM, _deadline_expired)
            signal.setitimer(signal.ITIMER_REAL, 1)
            try:
                yield
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, previous)
