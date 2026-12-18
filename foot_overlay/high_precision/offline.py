"""Apply an inherited Linux network restriction before loading any model."""

from __future__ import annotations

import ctypes as c
import errno
import os
import socket
import sys
from pathlib import Path

_installed = False


class _Compare(c.Structure):
    _fields_ = [("arg", c.c_uint), ("op", c.c_int), ("datum_a", c.c_uint64), ("datum_b", c.c_uint64)]


def restrict_network() -> None:
    global _installed
    if _installed:
        return
    if sys.platform == "win32":
        def deny_network(event: str, args: tuple) -> None:
            if event in {"socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr",
                         "socket.getnameinfo", "socket.connect", "socket.sendto", "socket.sendmsg"}:
                raise PermissionError(errno.EPERM, "ネットワーク通信は無効です")

        sys.addaudithook(deny_network)
        _installed = True
        return
    if sys.platform != "linux":
        raise RuntimeError("高精度モードのオフライン実行には Linux が必要です")
    try:
        lib = c.CDLL("libseccomp.so.2")
    except OSError as exc:
        raise RuntimeError("libseccomp2 をオフライン導入してください") from exc
    lib.seccomp_init.argtypes = [c.c_uint32]
    lib.seccomp_init.restype = c.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [c.c_char_p]
    lib.seccomp_rule_add_array.argtypes = [c.c_void_p, c.c_uint32, c.c_int, c.c_uint, c.POINTER(_Compare)]
    lib.seccomp_attr_set.argtypes = [c.c_void_p, c.c_uint, c.c_uint32]
    lib.seccomp_load.argtypes = [c.c_void_p]
    lib.seccomp_release.argtypes = [c.c_void_p]
    allow = 0x7FFF0000
    deny = 0x00050000 | errno.EPERM
    filter_ctx = lib.seccomp_init(allow)
    if not filter_ctx:
        raise RuntimeError("seccomp フィルターを初期化できません")
    try:
        # SCMP_FLTATR_CTL_TSYNC applies the restriction to threads already present.
        if lib.seccomp_attr_set(filter_ctx, 4, 1) != 0:
            raise RuntimeError("seccomp のスレッド同期を有効化できません")
        # SCMP_CMP_NE: only local Unix-domain IPC remains available.
        domain = _Compare(0, 1, socket.AF_UNIX, 0)
        for name, comparison in ((b"socket", domain), (b"socketpair", domain), (b"io_uring_setup", None)):
            syscall = lib.seccomp_syscall_resolve_name(name)
            result = lib.seccomp_rule_add_array(filter_ctx, deny, syscall, int(comparison is not None),
                                                c.byref(comparison) if comparison is not None else None)
            if result != 0:
                raise RuntimeError(f"ネットワーク制限を設定できません: {name.decode()}")
        if lib.seccomp_load(filter_ctx) != 0:
            raise RuntimeError("seccomp フィルターを適用できません")
    finally:
        lib.seccomp_release(filter_ctx)
    _installed = True


def configure_runtime(work_dir: Path) -> None:
    restrict_network()
    os.environ.update({
        "YOLO_OFFLINE": "true",
        "YOLO_AUTOINSTALL": "false",
        "YOLO_CONFIG_DIR": str(work_dir / "ultralytics"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "PIP_NO_INDEX": "1",
        "MPLCONFIGDIR": str(work_dir / "matplotlib"),
    })
