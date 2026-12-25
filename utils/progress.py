"""Terminal progress for benchmark stages, including concurrent operations."""

import sys
import threading
from contextlib import contextmanager

from tqdm.auto import tqdm


@contextmanager
def progress_bar(owner, total, desc, *, unit="query", initial=0, enabled=None):
    """Always close the display, including on interruption or provider failure."""
    if enabled is None:
        enabled = getattr(owner, "verbose", True)
    bar = tqdm(
        total=total, initial=initial, desc=desc, unit=unit,
        dynamic_ncols=True, file=sys.stdout, disable=not enabled or total == 0,
    )
    try:
        yield bar
    finally:
        bar.close()


@contextmanager
def progress_iter(owner, iterable, desc, *, total=None, unit="query", enabled=None):
    """Count an item only after its loop body completes."""
    if total is None:
        total = len(iterable)
    with progress_bar(owner, total, desc, unit=unit, enabled=enabled) as bar:
        pending = False

        def items():
            nonlocal pending
            for item in iterable:
                pending = True
                yield item
                pending = False
                bar.update(1)

        yield items()
        if pending:
            # A normal break still finishes the current item.
            bar.update(1)


def run_batch_stage(owner, client, stage, requests, *, desc, enabled=None, **kwargs):
    """Display collected request counts without inventing cloud-job progress."""
    with progress_bar(owner, len(requests), desc, unit="request", enabled=enabled) as bar:
        bar.set_postfix_str("waiting for batch")
        responses = client.run_stage(stage, requests, **kwargs)
        bar.set_postfix_str("collected")
        bar.update(len({request.request_id for request in requests} & set(responses)))
        return responses


class PhaseProgress:
    """Lazy stage counters shared by shallow evaluator copies and query workers."""

    def __init__(self, owner, totals):
        self.owner = owner
        self.totals = totals
        self.bars = {}
        self.lock = threading.RLock()
        self.closed = False

    @contextmanager
    def operation(self, phase):
        with self.lock:
            if not self.closed and phase not in self.bars:
                self.bars[phase] = tqdm(
                    total=self.totals.get(phase, 0), desc=phase, unit="query",
                    dynamic_ncols=True, file=sys.stdout,
                    disable=not getattr(self.owner, "verbose", True),
                )
        try:
            yield
        except Exception:
            # A handled provider failure is a processed stage item.
            self.advance(phase)
            raise
        else:
            self.advance(phase)

    def advance(self, phase):
        with self.lock:
            if not self.closed and phase in self.bars:
                self.bars[phase].update(1)

    def close(self):
        with self.lock:
            self.closed = True
            for bar in reversed(list(self.bars.values())):
                bar.close()
