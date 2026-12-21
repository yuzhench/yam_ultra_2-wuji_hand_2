"""Who may speak on a CAN bus. The program that controls an arm holds an exclusive lock on the bus for as long as it runs;
read-only tools then only listen. Without it, the answer to a reader's question could arrive while i2rt starts the motors:
i2rt would take it for motor feedback with an error code and shut the arm down."""
import fcntl
import os


def _open(channel):
    return os.open(f"/tmp/yam_{channel}.lock", os.O_RDWR | os.O_CREAT, 0o666)


def claim(channel):
    """Returns a handle to keep. Raises if another program controls this bus. Released by os.close() or when the program ends."""
    fd = _open(channel)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        raise RuntimeError(f"another program is already controlling {channel}") from None
    return fd


def claimed(channel):
    fd = _open(channel)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        return False
    except BlockingIOError:
        return True
    finally:
        os.close(fd)
