import time


def now_us() -> int:
    return time.time_ns() // 1000
