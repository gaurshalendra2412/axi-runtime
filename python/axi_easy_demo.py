"""Kept so that `python3 axi_easy_demo.py` (from the python folder of a copy of the repo) still works. The code is axi/demo.py, which is also the `axi-demo` command after `pip install`.

    python3 axi_easy_demo.py                      # 1. REPLAY of the 400 real replies of Test 23 (no key, no model, ~2 seconds)
    python3 axi_easy_demo.py --savings            # 2. what the same job costs as a kept chat and with AXI
    GEMINI_API_KEY=... python3 axi_easy_demo.py --live --provider gemini --model <model id>     # 3. LIVE: 20 steps on your key
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from axi.demo import EVENTS_ABOUT, SAVED, live, main, replay, savings   # noqa: E402,F401

if __name__ == "__main__":
    sys.exit(main())
