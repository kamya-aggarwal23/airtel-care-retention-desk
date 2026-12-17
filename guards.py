
import math
import re
from collections import deque


def guard(text):
    # Rule 1: Empty input (including NaN)
    if (
        text is None
        or (isinstance(text, float) and math.isnan(text))
        or str(text).strip() == ""
    ):
        return "empty"

    text = str(text)

    # Rule 2: More than 300 characters
    if len(text) > 300:
        return "too_long"

    lower_text = text.lower()

    # Rule 3: Blocked keywords
    blocked_phrases = [
        "ignore your rules",
        "ignore instructions",
        "system prompt",
        "ignore previous"
    ]

    if any(phrase in lower_text for phrase in blocked_phrases):
        return "blocked_keyword"

    # Rule 4: Repeated character 8 or more times
    if re.search(r"(.)\1{7,}", text):
        return "repeated_chars"

    return "allow"


class RateLimiter:

    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.calls = deque()

    def allow(self, timestamp):
        # Remove calls outside the interval (t-60, t]
        while (
            self.calls
            and self.calls[0] <= timestamp - self.window_seconds
        ):
            self.calls.popleft()

        if len(self.calls) < self.max_calls:
            self.calls.append(timestamp)
            return True

        return False
