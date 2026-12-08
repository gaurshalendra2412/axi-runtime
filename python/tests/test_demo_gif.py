"""Checks of the terminal recording at the top of the front page (docs/img/axi-demo.gif, made by python/tools/demo_gif.py). No model is called.

  1. docs/img/axi-demo.txt is what the `axi-demo` command prints now (the one number that is a clock, the seconds the replay took, is not compared): when the command's output changes, this fails and the picture must be made again;
  2. the GIF carries the sha256 of that text, so a picture made from older output is noticed;
  3. the picture is a GIF that loops, runs about 20 seconds and is small (the sizes are read from the file; the durations need Pillow, where it is missing that part prints SKIP);
  4. every line of the text is in the picture: the lines the tool wraps lose nothing (the words, in order, are the line's words);
  5. a doctored text and a doctored picture are noticed.
"""
import os, re, struct, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import demo_gif as G

IMG = os.path.join(ROOT, "docs", "img")
CLOCK = re.compile(r"\(\d+\.\d s, no model called\)")


def read_text(): return open(os.path.join(IMG, "axi-demo.txt"), encoding="utf-8", newline="").read()
def read_gif(): return open(os.path.join(IMG, "axi-demo.gif"), "rb").read()
def same_output(committed, now): return CLOCK.sub("(T s, no model called)", committed) == CLOCK.sub("(T s, no model called)", now)
def comment_of(gif: bytes):
    m = re.search(rb"axi-demo transcript sha256 ([0-9a-f]{64})", gif); return m.group(1).decode() if m else None


def test_the_saved_text_is_what_axi_demo_prints_now():
    now = G.transcript()
    assert same_output(read_text(), now), "axi-demo prints something else now: run PYTHONPATH=python python3 python/tools/demo_gif.py docs/img and look at the picture"
    assert "400 of 400 steps" in now and "39 of 39 questions" in now


def test_the_picture_was_made_from_that_text():
    assert comment_of(read_gif()) == G.digest(read_text())


def test_the_picture_is_a_small_gif_that_loops_for_about_twenty_seconds():
    g = read_gif(); assert g[:6] == b"GIF89a"
    w, h = struct.unpack("<HH", g[6:10]); assert 800 <= w <= 1100 and 300 <= h <= 600, (w, h)
    assert len(g) < 200_000, len(g)
    try: from PIL import Image
    except ImportError: print("SKIP: Pillow is not installed (the durations are not read)"); return
    im = Image.open(os.path.join(IMG, "axi-demo.gif")); total = 0
    for i in range(im.n_frames): im.seek(i); total += im.info.get("duration", 0)
    assert im.info.get("loop") == 0 and im.n_frames >= 10 and 18_000 <= total <= 22_000, (im.info.get("loop"), im.n_frames, total)


def test_every_line_of_the_text_is_in_the_picture_and_a_wrapped_line_loses_nothing():
    text = read_text(); shown = [ln for _, b in G.blocks(text) for ln, _ in b]
    words_shown = " ".join(" ".join(shown).split()); words_text = " ".join(" ".join(l for l in text.split("\n") if l.strip()).split())
    assert words_shown == words_text and all(len(ln) <= G.COLS for ln in shown)
    assert any(len(l) > G.COLS for l in text.split("\n")), "no line needed wrapping any more: the test of wrapping has nothing to wrap"


def test_a_doctored_text_and_a_doctored_picture_are_noticed():
    text = read_text(); now = G.transcript()
    assert same_output(text, now) and not same_output(text.replace("400 of 400", "399 of 400", 1), now) and not same_output(text.replace("85 times", "86 times", 1), now)
    assert comment_of(read_gif()) != G.digest(text.replace("400 of 400", "399 of 400", 1)) and comment_of(b"GIF89a no comment") is None


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn): fn(); print("PASS", name); n += 1
    print(n, "tests passed")
