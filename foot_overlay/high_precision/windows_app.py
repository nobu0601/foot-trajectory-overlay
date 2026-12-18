"""Windows launcher for offline CPU analysis and the existing count editor."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk


def main(args: list[str]) -> int:
    from ..app import main as editor

    initial = Path(args[0]) if args else None
    if initial is not None and initial.is_dir():
        return editor([str(initial)])

    title = "足元軌跡カウントツール 高精度版"
    window = tk.Tk()
    window.title(title)
    panel = ttk.Frame(window, padding=24)
    panel.grid(sticky="nsew")
    status = tk.StringVar(value="動画を選ぶと、人物追跡と柱・通路検知を実行します。")
    ttk.Label(panel, textvariable=status, wraplength=470).grid(columnspan=2, sticky="w", pady=(0, 16))
    mode = tk.StringVar(value="速度優先")
    model_choice = ttk.Combobox(panel, textvariable=mode, values=("速度優先", "検出精度優先"), state="readonly")
    model_choice.grid(row=1, column=0, columnspan=2, sticky="w", pady=(0, 12))
    process: subprocess.Popen | None = None
    result: Path | None = None

    def open_result(directory: Path) -> None:
        nonlocal result
        result = directory
        window.destroy()

    def choose_result() -> None:
        directory = filedialog.askdirectory(parent=window, title="解析結果フォルダ")
        if directory:
            open_result(Path(directory))

    def run(video: Path) -> None:
        nonlocal process
        fast = mode.get() == "速度優先"
        suffix = "_precision_fast_compact" if fast else "_precision_compact"
        output = video.with_name(f"{video.name}{suffix}")
        command = [sys.executable, "--precision", "analyze", str(video), "--device", "cpu",
                   "--scene", "--suggest", "--suggest-mode", "area", "--compact"]
        if fast:
            command.append("--fast")
        env = os.environ.copy()
        threads = str(min(4, os.cpu_count() or 1))
        env.setdefault("OMP_NUM_THREADS", threads)
        env.setdefault("MKL_NUM_THREADS", threads)
        try:
            process = subprocess.Popen(command, env=env)
        except OSError as exc:
            messagebox.showerror(title, str(exc), parent=window)
            return
        analyze_button.state(["disabled"])
        open_button.state(["disabled"])
        model_choice.state(["disabled"])
        status.set(f"解析中 {video.name}\nCPUで全フレームを処理するため、時間がかかります。")
        active = process

        def poll() -> None:
            nonlocal process
            code = active.poll()
            if code is None:
                window.after(500, poll)
                return
            process = None
            if code == 0:
                open_result(output)
                return
            analyze_button.state(["!disabled"])
            open_button.state(["!disabled"])
            model_choice.state(["!disabled"])
            log = Path(os.environ.get("LOCALAPPDATA") or tempfile.gettempdir()) / "FootTrajectoryCounter/log.txt"
            status.set(f"解析に失敗しました。ログ {log}")

        window.after(500, poll)

    def choose_video() -> None:
        video = filedialog.askopenfilename(parent=window, title="解析する動画",
                                          filetypes=[("動画", "*.mp4 *.avi *.mkv *.mov *.m4v *.webm")])
        if video:
            run(Path(video))

    def close() -> None:
        if process is not None:
            if not messagebox.askyesno(title, "解析を中断して閉じますか？", parent=window):
                return
            process.terminate()
        window.destroy()

    analyze_button = ttk.Button(panel, text="動画を選んで解析", command=choose_video)
    analyze_button.grid(row=2, column=0, padx=(0, 8), sticky="w")
    open_button = ttk.Button(panel, text="解析済みの結果を開く", command=choose_result)
    open_button.grid(row=2, column=1, sticky="w")
    window.protocol("WM_DELETE_WINDOW", close)
    if initial is not None:
        window.after(0, run, initial)
    window.mainloop()
    return editor([str(result)]) if result is not None else 0
