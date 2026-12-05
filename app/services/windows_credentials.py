"""Store desktop credentials encrypted for the current Windows user."""

import base64
import ctypes
from ctypes import wintypes


class _DataBlob(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("data", ctypes.c_void_p)]


def _dpapi(value: bytes, *, decrypt: bool) -> bytes:
    crypt = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    operation = crypt.CryptUnprotectData if decrypt else crypt.CryptProtectData
    operation.argtypes = (
        ctypes.POINTER(_DataBlob),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(_DataBlob),
    )
    operation.restype = wintypes.BOOL
    kernel.LocalFree.argtypes = (ctypes.c_void_p,)
    kernel.LocalFree.restype = ctypes.c_void_p
    raw = ctypes.create_string_buffer(value)
    source = _DataBlob(len(value), ctypes.addressof(raw))
    result = _DataBlob()
    try:
        if not operation(
            ctypes.byref(source), None, None, None, None, 1, ctypes.byref(result)
        ):
            raise OSError("Windows 无法读取或保护 API Key。")
        return ctypes.string_at(result.data, result.size)
    finally:
        if result.data:
            if decrypt:
                ctypes.memset(result.data, 0, result.size)
            kernel.LocalFree(result.data)
        ctypes.memset(source.data, 0, source.size)


def protect(value: str) -> str:
    return base64.b64encode(_dpapi(value.encode("utf-8"), decrypt=False)).decode(
        "ascii"
    )


def unprotect(value: str) -> str:
    return _dpapi(base64.b64decode(value, validate=True), decrypt=True).decode("utf-8")
