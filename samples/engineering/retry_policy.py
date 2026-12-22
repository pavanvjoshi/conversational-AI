"""Shared retry helper used by internal HTTP clients."""

import random
import time

MAX_ATTEMPTS = 5
BASE_DELAY_SECONDS = 0.2


def with_retry(call, retryable=(TimeoutError, ConnectionError)):
    """Retry `call` with exponential backoff and full jitter, up to MAX_ATTEMPTS."""
    for attempt in range(MAX_ATTEMPTS):
        try:
            return call()
        except retryable:
            if attempt == MAX_ATTEMPTS - 1:
                raise
            time.sleep(random.uniform(0, BASE_DELAY_SECONDS * 2 ** attempt))
