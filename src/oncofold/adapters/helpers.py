"""Helper functions for adapters.

Recommended to use for adapters with web requests.
"""

import logging
from collections.abc import Callable
from functools import wraps
from urllib.error import HTTPError

logger = logging.getLogger(__name__)


def retry[**P, T](max_tries: int = 3) -> Callable[[Callable[P, T]], Callable[P, T]]:
    """Call `func` up to `max_tries` times.

    `max_tries` includes the first call. Raise the last error if all tries fail.
    """

    def decorator(func: Callable[P, T]) -> Callable[P, T]:

        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> T:
            for _ in range(max_tries - 1):
                try:
                    return func(*args, **kwargs)
                except OSError as e:
                    if isinstance(e, HTTPError) and e.code in (400, 404):
                        raise

            return func(*args, **kwargs)

        return wrapper

    return decorator


def skip_on_error[**P, T](func: Callable[P, T | None]) -> Callable[P, T | None]:
    """Return None with a warning instead of raising when `func` fails."""

    @wraps(func)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> T | None:
        try:
            return func(*args, **kwargs)
        except (OSError, ValueError) as e:
            logger.warning("Skipped %s%r: %s", func.__name__, args, e)
            return None

    return wrapper
