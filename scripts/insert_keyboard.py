"""Operator key presses from the Windows console."""
import ctypes as ct
from ctypes import wintypes as wt


ENABLE_PROCESSED_INPUT = 0x0001
ENABLE_QUICK_EDIT_MODE = 0x0040
ENABLE_EXTENDED_FLAGS = 0x0080
ENABLE_VIRTUAL_TERMINAL_INPUT = 0x0200
CTRL_PRESSED = 0x0004 | 0x0008
ALT_PRESSED = 0x0001 | 0x0002
VK_O = ord("O")


class _KeyEvent(ct.Structure):
    _fields_ = [("down", wt.BOOL), ("repeat", wt.WORD), ("virtual_key", wt.WORD),
                ("scan_code", wt.WORD), ("character", wt.WCHAR), ("modifiers", wt.DWORD)]


class _Event(ct.Union):
    _fields_ = [("key", _KeyEvent), ("focused", wt.BOOL), ("storage", wt.DWORD * 4)]


class _InputRecord(ct.Structure):
    _fields_ = [("type", wt.WORD), ("event", _Event)]


class ConsoleKeys:
    def __init__(self, stdin):
        import msvcrt

        self.handle = msvcrt.get_osfhandle(stdin.fileno())
        kernel = ct.WinDLL("kernel32", use_last_error=True)
        self.wait = kernel.WaitForSingleObject
        self.wait.argtypes = (wt.HANDLE, wt.DWORD)
        self.wait.restype = wt.DWORD
        self.count = kernel.GetNumberOfConsoleInputEvents
        self.count.argtypes = (wt.HANDLE, ct.POINTER(wt.DWORD))
        self.read = kernel.ReadConsoleInputW
        self.read.argtypes = (wt.HANDLE, ct.POINTER(_InputRecord), wt.DWORD, ct.POINTER(wt.DWORD))
        self.key_state = ct.WinDLL("user32").GetAsyncKeyState
        self.key_state.argtypes = (ct.c_int,)
        self.key_state.restype = ct.c_short
        self.pressed = set()
        self.toggle_keys_down = {}  # virtual key -> scan code of an unambiguous press
        get_mode = kernel.GetConsoleMode
        get_mode.argtypes = (wt.HANDLE, ct.POINTER(wt.DWORD))
        self.set_mode = kernel.SetConsoleMode
        self.set_mode.argtypes = (wt.HANDLE, wt.DWORD)
        mode = wt.DWORD()
        if not get_mode(self.handle, ct.byref(mode)):
            raise ct.WinError(ct.get_last_error())
        self.original_mode = mode.value
        # Quick Edit can suspend the foreground program during text selection.
        # Read native key edges, with the console's normal Ctrl+C handling.
        active = ((mode.value | ENABLE_PROCESSED_INPUT | ENABLE_EXTENDED_FLAGS)
                  & ~(ENABLE_QUICK_EDIT_MODE | ENABLE_VIRTUAL_TERMINAL_INPUT))
        if not self.set_mode(self.handle, active):
            raise ct.WinError(ct.get_last_error())

    def close(self):
        self.set_mode(self.handle, self.original_mode)

    def wait_for_input(self):
        # A console handle wakes on the first record. The timeout only bounds
        # the wait for SSH output and Ctrl+C when no input arrives.
        status = self.wait(self.handle, 10)
        if status not in (0, 258):  # WAIT_OBJECT_0, WAIT_TIMEOUT
            raise ct.WinError(ct.get_last_error())

    def _edge(self, record):
        if record.type == 0x10 and not record.event.focused:  # FOCUS_EVENT
            self.pressed.clear()
            return None
        if record.type != 1:  # KEY_EVENT
            return None
        event = record.event.key
        vk = event.virtual_key
        if not event.down:
            self.pressed.discard(vk)
            if vk in self.toggle_keys_down:
                # A matched native release can rearm g/t/O before the queue drains.
                # Some terminals synthesize up/down pairs while still held.
                # Missing scan codes, repeats or an up while physically down
                # keep the latch until the queue is empty and the key is released.
                scan = self.toggle_keys_down[vk]
                if (scan and event.scan_code == scan and event.repeat == 1
                        and not self.key_state(vk) & 0x8000):
                    del self.toggle_keys_down[vk]
                else:
                    self.toggle_keys_down[vk] = None
            return None
        if event.character == "\x03" or (vk == ord("C") and event.modifiers & CTRL_PRESSED):
            return "\x03"
        key = event.character.lower()
        if key in ("o", "ｏ") or (key == "\x00" and vk == VK_O):
            if event.modifiers & (CTRL_PRESSED | ALT_PRESSED):
                return None
            key = "O"
        if key in ("g", "t", "O"):
            physical_key = ord(key.upper())
            if physical_key in self.toggle_keys_down:
                self.toggle_keys_down[physical_key] = None
                return None
            self.toggle_keys_down[physical_key] = (
                event.scan_code if vk == physical_key and event.repeat == 1 else None
            )
            return key
        if key not in "racsfq" or vk in self.pressed:
            return None
        self.pressed.add(vk)
        return key

    def next_key(self):
        count = wt.DWORD()
        while True:
            if not self.count(self.handle, ct.byref(count)):
                raise ct.WinError(ct.get_last_error())
            if not count.value:
                # An embedded terminal can emit alternating down/up records
                # throughout one physical press. Drain them before rearming.
                for vk in tuple(self.toggle_keys_down):
                    if not self.key_state(vk) & 0x8000:
                        del self.toggle_keys_down[vk]
                return None
            record = _InputRecord()
            if not self.read(self.handle, ct.byref(record), 1, ct.byref(count)):
                raise ct.WinError(ct.get_last_error())
            edge = self._edge(record)
            if edge:
                return edge
