"""Windows taskbar identity and relaunch properties for the self-unpacking launcher.

When Elmer Studio runs through its Windows self-unpacking launcher, sys.executable points inside
%LOCALAPPDATA%\\ElmerStudio\\app\\<version>-<hash>\\, which is removed when a newer version runs.
Pinning the running window to the taskbar would otherwise pin that temporary inner executable.
Setting the explicit AppUserModelID and the window's relaunch properties directs Windows to pin
the downloaded launcher file (ELMERSTUDIO_LAUNCHER) instead.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import os
import sys

APP_USER_MODEL_ID = "AltElmer.ElmerStudio"
DISPLAY_NAME = "Elmer Studio"

_VT_LPWSTR = 31


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", wintypes.DWORD),
        ("Data2", wintypes.WORD),
        ("Data3", wintypes.WORD),
        ("Data4", ctypes.c_ubyte * 8),
    ]


class _PROPERTYKEY(ctypes.Structure):
    _fields_ = [
        ("fmtid", _GUID),
        ("pid", wintypes.DWORD),
    ]


class _PROPVARIANT(ctypes.Structure):
    _fields_ = [
        ("vt", ctypes.c_ushort),
        ("wReserved1", ctypes.c_ushort),
        ("wReserved2", ctypes.c_ushort),
        ("wReserved3", ctypes.c_ushort),
        ("pwszVal", ctypes.c_void_p),
        ("_pad", ctypes.c_uint64),
    ]


_IID_IPROPERTYSTORE = _GUID(
    0x886D8EEB, 0x8CF2, 0x4446, (ctypes.c_ubyte * 8)(0x8D, 0x02, 0xCD, 0xBA, 0x1D, 0xBD, 0xCF, 0x99)
)
_FMTID_APPUSERMODEL = _GUID(
    0x9F4C2855, 0x9F79, 0x4B39, (ctypes.c_ubyte * 8)(0xA8, 0xD0, 0xE1, 0xD4, 0x2D, 0xE1, 0xD5, 0xF3)
)

_PKEY_RELAUNCH_COMMAND = _PROPERTYKEY(_FMTID_APPUSERMODEL, 2)
_PKEY_RELAUNCH_ICON = _PROPERTYKEY(_FMTID_APPUSERMODEL, 3)
_PKEY_RELAUNCH_DISPLAY_NAME = _PROPERTYKEY(_FMTID_APPUSERMODEL, 4)
_PKEY_ID = _PROPERTYKEY(_FMTID_APPUSERMODEL, 5)

_PKEY_MAP = (
    ("id", _PKEY_ID),
    ("relaunch_command", _PKEY_RELAUNCH_COMMAND),
    ("relaunch_display_name", _PKEY_RELAUNCH_DISPLAY_NAME),
    ("relaunch_icon", _PKEY_RELAUNCH_ICON),
)


def _launcher_path() -> str:
    if sys.platform != "win32":
        return ""
    return os.environ.get("ELMERSTUDIO_LAUNCHER", "").strip()


def _vtbl_entry(com_ptr: ctypes.c_void_p, index: int, proto):
    vtbl = ctypes.cast(com_ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    return proto(vtbl[index])


def set_process_app_id() -> bool:
    """Give the process the explicit AppUserModelID when started through ELMERSTUDIO_LAUNCHER."""
    if not _launcher_path():
        return False
    try:
        shell32 = ctypes.windll.shell32
        fn = shell32.SetCurrentProcessExplicitAppUserModelID
        fn.argtypes = [wintypes.LPCWSTR]
        fn.restype = ctypes.c_long
        return fn(APP_USER_MODEL_ID) >= 0
    except Exception:  # noqa: BLE001 - taskbar metadata must never stop the app
        return False


def get_process_app_id() -> str | None:
    """Read back the process's explicit AppUserModelID on Windows (None if unset or unavailable)."""
    if sys.platform != "win32":
        return None
    try:
        shell32 = ctypes.windll.shell32
        ole32 = ctypes.windll.ole32
        fn = shell32.GetCurrentProcessExplicitAppUserModelID
        fn.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        fn.restype = ctypes.c_long
        ole32.CoTaskMemFree.argtypes = [ctypes.c_void_p]
        ole32.CoTaskMemFree.restype = None
        ptr = ctypes.c_void_p()
        if fn(ctypes.byref(ptr)) < 0 or not ptr.value:
            return None
        try:
            return ctypes.wstring_at(ptr.value)
        finally:
            ole32.CoTaskMemFree(ptr)
    except Exception:  # noqa: BLE001
        return None


def _open_window_property_store(hwnd: int) -> ctypes.c_void_p | None:
    if sys.platform != "win32" or not hwnd:
        return None
    shell32 = ctypes.windll.shell32
    fn = shell32.SHGetPropertyStoreForWindow
    fn.argtypes = [wintypes.HWND, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)]
    fn.restype = ctypes.c_long
    store = ctypes.c_void_p()
    hr = fn(wintypes.HWND(hwnd), ctypes.byref(_IID_IPROPERTYSTORE), ctypes.byref(store))
    if hr < 0 or not store.value:
        return None
    return store


def _release_com(store: ctypes.c_void_p) -> None:
    release = _vtbl_entry(store, 2, ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p))
    release(store)


def apply_window_relaunch_properties(hwnd: int) -> bool:
    """Set taskbar relaunch properties on *hwnd* so pinning pins ELMERSTUDIO_LAUNCHER."""
    launcher = _launcher_path()
    if not launcher or not hwnd:
        return False
    try:
        store = _open_window_property_store(hwnd)
        if store is None:
            return False
        try:
            set_value = _vtbl_entry(
                store, 6,
                ctypes.WINFUNCTYPE(
                    ctypes.c_long, ctypes.c_void_p,
                    ctypes.POINTER(_PROPERTYKEY), ctypes.POINTER(_PROPVARIANT),
                ),
            )
            commit = _vtbl_entry(store, 7, ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p))

            values = (
                (_PKEY_ID, APP_USER_MODEL_ID),
                (_PKEY_RELAUNCH_COMMAND, f'"{launcher}"'),
                (_PKEY_RELAUNCH_DISPLAY_NAME, DISPLAY_NAME),
                (_PKEY_RELAUNCH_ICON, f"{launcher},0"),
            )
            for pkey, text in values:
                buf = ctypes.create_unicode_buffer(text)
                pv = _PROPVARIANT()
                pv.vt = _VT_LPWSTR
                pv.pwszVal = ctypes.addressof(buf)
                if set_value(store, ctypes.byref(pkey), ctypes.byref(pv)) < 0:
                    return False
            return commit(store) >= 0
        finally:
            _release_com(store)
    except Exception:  # noqa: BLE001 - taskbar metadata must never stop the app
        return False


def read_window_app_properties(hwnd: int) -> dict[str, str]:
    """Read back the four AppUserModel string properties stored on *hwnd*."""
    if sys.platform != "win32" or not hwnd:
        return {}
    try:
        store = _open_window_property_store(hwnd)
        if store is None:
            return {}
        ole32 = ctypes.windll.ole32
        ole32.PropVariantClear.argtypes = [ctypes.POINTER(_PROPVARIANT)]
        ole32.PropVariantClear.restype = ctypes.c_long
        try:
            get_value = _vtbl_entry(
                store, 5,
                ctypes.WINFUNCTYPE(
                    ctypes.c_long, ctypes.c_void_p,
                    ctypes.POINTER(_PROPERTYKEY), ctypes.POINTER(_PROPVARIANT),
                ),
            )
            out: dict[str, str] = {}
            for name, pkey in _PKEY_MAP:
                pv = _PROPVARIANT()
                if get_value(store, ctypes.byref(pkey), ctypes.byref(pv)) >= 0:
                    try:
                        if pv.vt == _VT_LPWSTR and pv.pwszVal:
                            out[name] = ctypes.wstring_at(pv.pwszVal)
                    finally:
                        ole32.PropVariantClear(ctypes.byref(pv))
            return out
        finally:
            _release_com(store)
    except Exception:  # noqa: BLE001
        return {}
