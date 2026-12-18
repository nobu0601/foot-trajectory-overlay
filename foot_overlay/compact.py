"""Paths shared by the compact analysis output and the session editor."""

from pathlib import Path


def compact_state(directory: Path) -> Path:
    return directory / ".analysis" / "session"


def session_state(directory: Path) -> Path:
    state = compact_state(directory)
    return state if (state / "meta.json").is_file() else directory
