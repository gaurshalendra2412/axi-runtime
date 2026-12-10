"""Kept next to axi_easy_demo.py so that `python3 axi_swap_demo.py` (from the python folder of a copy of the repo) works. The code is axi/swap_demo.py.

    GEMINI_API_KEY=... python3 axi_swap_demo.py --models gemini:<model id>,gemini:<another model id>
    python3 axi_swap_demo.py --models gemini:<model id>,openai:<model id>,anthropic:<model id> --steps 30      # one key per provider
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from axi.swap_demo import build_chat, main, run_swap   # noqa: E402,F401

if __name__ == "__main__":
    sys.exit(main())
