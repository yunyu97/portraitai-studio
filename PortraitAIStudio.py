"""Launcher for the packaged app (PyInstaller entry point). Same as: python -m portrait_ai.app"""
import multiprocessing
import sys

from portrait_ai.app.main_window import main

if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
