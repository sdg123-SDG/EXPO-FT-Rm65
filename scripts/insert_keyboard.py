"""Windows console key edges for momentary gripper control."""
import ctypes as ct
from ctypes import wintypes as wt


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
        self.count = kernel.GetNumberOfConsoleInputEvents
        self.count.argtypes = (wt.HANDLE, ct.POINTER(wt.DWORD))
        self.read = kernel.ReadConsoleInputW
        self.read.argtypes = (wt.HANDLE, ct.POINTER(_InputRecord), wt.DWORD, ct.POINTER(wt.DWORD))
        self.key_state = ct.WinDLL("user32").GetAsyncKeyState
        self.key_state.argtypes = (ct.c_int,)
        self.key_state.restype = ct.c_short
        self.pressed = set()

    def _edge(self, record):
        if record.type == 0x10 and not record.event.focused:  # FOCUS_EVENT
            held = ord("O") in self.pressed
            self.pressed.clear()
            return "]" if held else None
        if record.type != 1:  # KEY_EVENT
            return None
        event = record.event.key
        vk = event.virtual_key
        if not event.down:
            held = vk in self.pressed
            self.pressed.discard(vk)
            return "]" if vk == ord("O") and held else None
        key = event.character.lower()
        if key not in "rgtaocsfq" or vk in self.pressed:
            return None
        self.pressed.add(vk)
        return "[" if key == "o" else key

    def next_key(self):
        count = wt.DWORD()
        while True:
            if not self.count(self.handle, ct.byref(count)):
                raise ct.WinError(ct.get_last_error())
            if not count.value:
                # Recover a release lost when focus changes. Only a console
                # key-down event can initiate a close.
                if ord("O") in self.pressed and not self.key_state(ord("O")) & 0x8000:
                    self.pressed.remove(ord("O"))
                    return "]"
                return None
            record = _InputRecord()
            if not self.read(self.handle, ct.byref(record), 1, ct.byref(count)):
                raise ct.WinError(ct.get_last_error())
            edge = self._edge(record)
            if edge:
                return edge
