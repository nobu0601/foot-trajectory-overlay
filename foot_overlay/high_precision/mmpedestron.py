"""Stream full-resolution BGR frames to the isolated MMPedestron runtime."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from ..runtime import app_dir, bundle_dir, is_frozen
from .adapters import Detection, Frame, _asset, _box, _options
from .config import Model, integer, probability
from .offline import restrict_network

FRAME_HEADER = struct.Struct("!II")
MAX_RESPONSE_BYTES = 1024 * 1024
LOG_TAIL_BYTES = 4096
EXIT_SECONDS = 3


class MMPedestron:
    def __init__(self, model: Model, device: str):
        options = _options(model, {"confidence": 0.05, "width": 640, "height": 384})
        width = integer(options["width"], "mmpedestron width", 32)
        height = integer(options["height"], "mmpedestron height", 32)
        confidence = probability(options["confidence"], "mmpedestron confidence")
        if sys.platform == "win32":
            python = (app_dir() / "mmpedestron/python.exe" if is_frozen()
                      else Path(sys.prefix) / "mmpedestron/Scripts/python.exe")
        else:
            python = Path(sys.prefix) / "mmpedestron/bin/python"
        if not python.is_file():
            raise RuntimeError(f"MMPedestron の仮想環境がありません: {python}。"
                               " --mmpedestron を付けて準備したバンドルでオフライン導入してください")
        worker = _asset(model, "worker", ".py")
        source = _asset(model, "source_manifest", ".json")
        config = _asset(model, "config", ".py")
        weights = _asset(model, "weights", ".safetensors")
        command = [str(python), "-I", "-B", "-u", "-X", "utf8", str(worker), "--source", str(source.parent),
                   "--config", str(config), "--weights", str(weights), "--device", device,
                   "--width", str(width), "--height", str(height), "--confidence", str(confidence)]

        restrict_network()
        self.log = tempfile.TemporaryFile()
        try:
            if sys.platform == "win32" and is_frozen():
                from ctypes import windll

                # The embedded CPython must load its own DLLs.
                windll.kernel32.SetDllDirectoryW(None)
                try:
                    self.process = subprocess.Popen(
                        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                        creationflags=subprocess.CREATE_NO_WINDOW,
                    )
                finally:
                    windll.kernel32.SetDllDirectoryW(str(bundle_dir()))
            else:
                self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log)
        except BaseException:
            self.log.close()
            raise
        try:
            if self._receive() != {"ready": True}:
                raise self._error("起動応答が無効です")
        except BaseException:
            self.close()
            raise

    def _error(self, reason: str) -> RuntimeError:
        size = os.fstat(self.log.fileno()).st_size
        position = max(0, size - LOG_TAIL_BYTES)
        if sys.platform == "win32":
            self.log.seek(position)
            detail = self.log.read(LOG_TAIL_BYTES)
        else:
            detail = os.pread(self.log.fileno(), LOG_TAIL_BYTES, position)
        tail = detail.decode("utf-8", errors="replace").strip()
        return RuntimeError(f"MMPedestron: {reason}" + (f"\n{tail}" if tail else ""))

    def _receive(self) -> Any:
        assert self.process.stdout is not None
        response = self.process.stdout.readline(MAX_RESPONSE_BYTES + 1)
        if not response:
            raise self._error("推論プロセスが応答せず終了しました")
        if len(response) > MAX_RESPONSE_BYTES or not response.endswith(b"\n"):
            raise self._error("推論プロセスの応答サイズが不正です")
        try:
            return json.loads(response)
        except ValueError as exc:
            raise self._error("推論プロセスの応答を読み込めません") from exc

    def detect(self, frame: Frame) -> list[Detection]:
        assert self.process.stdin is not None
        height, width = frame.shape[:2]
        try:
            self.process.stdin.write(FRAME_HEADER.pack(width, height))
            self.process.stdin.write(frame.tobytes())
            self.process.stdin.flush()
        except BrokenPipeError as exc:
            raise self._error("フレームの転送中に推論プロセスが終了しました") from exc
        rows = self._receive()
        if not isinstance(rows, list) or any(not isinstance(row, list) or len(row) != 5 for row in rows):
            raise self._error("人物検出の出力形式が不正です")
        return [Detection(_box(row[:4]), probability(row[4], "mmpedestron score")) for row in rows]

    def close(self) -> None:
        assert self.process.stdin is not None and self.process.stdout is not None
        try:
            try:
                self.process.stdin.close()
            except BrokenPipeError:
                pass
            try:
                self.process.wait(timeout=EXIT_SECONDS)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=EXIT_SECONDS)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
        finally:
            self.process.stdout.close()
            self.log.close()
