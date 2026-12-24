"""Repo-relative locations, so every script runs from any clone on any drive.

Values are strings with forward slashes: they are used with glob, open() and string
concatenation throughout the older scripts.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.as_posix()
