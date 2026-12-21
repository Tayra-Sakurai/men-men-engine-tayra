"""Mutex management module."""
import ctypes
import sys
import threading
from .config import ERR_ALREADY_EXISTS, STOP_EVENT_NAME, MUTEX_NAME, INFINITE

kernel32 = ctypes.windll.kernel32

def acquire_single_instance_lock():
    """Acquires the single instance locking with mutex."""
    mutex = kernel32.CreateMutexW(None, False, MUTEX_NAME)
    if kernel32.GetLastError() == ERR_ALREADY_EXISTS:
        sys.exit(0)
    return mutex


def start_stop_event_listener(on_stop_callback):
    stop_event = kernel32.CreateEventW(None, True, False, STOP_EVENT_NAME)

    def wait_for_stop():
        kernel32.WaitForSingleObject(stop_event, INFINITE)
        on_stop_callback()

    thread = threading.Thread(target=wait_for_stop, daemon=True)
    thread.start()
    return stop_event


def release_mutex(mutex):
    if mutex:
        kernel32.ReleaseMutex(mutex)
        kernel32.CloseHandle(mutex)
