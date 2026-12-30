"""A request to stop, as the code that does the work sees it."""

from typing import Protocol


class Cancellation(Protocol):
    def is_set(self) -> bool: ...
