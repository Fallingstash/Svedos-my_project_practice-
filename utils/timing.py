import logging
import time
from contextlib import contextmanager
from functools import wraps


logger = logging.getLogger("ownflow.timing")
logger.setLevel(logging.INFO)
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    )
    logger.addHandler(handler)
logger.propagate = False


def record_timing(stage, started_at):
    duration_ms = (time.perf_counter() - started_at) * 1000
    logger.info(
        "ownflow_timing stage=%s duration_ms=%.2f",
        stage,
        duration_ms,
    )
    return duration_ms


def record_timing_event(stage, event):
    logger.info(
        "ownflow_timing stage=%s event=%s",
        stage,
        event,
    )


@contextmanager
def timed_stage(stage):
    started_at = time.perf_counter()
    try:
        yield
    finally:
        record_timing(stage, started_at)


def timed(stage):
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            with timed_stage(stage):
                return function(*args, **kwargs)

        return wrapped

    return decorate
