"""The terminal recording at the top of the front page (docs/img/axi-demo.gif), made from the REAL output of the `axi-demo` command with plain Python and Pillow.

Run from the repository root:   PYTHONPATH=python python3 python/tools/demo_gif.py docs/img
It writes
  axi-demo.txt   the output of `axi-demo`, character for character (the text a screen reader or a search engine gets in place of the picture);
  axi-demo.gif   about 20 seconds: the command is typed, then the output appears a block at a time, in the colours of the front page's pictures (AXI blue, the kept chat orange).
Nothing in the picture is drawn by hand: every line is a line of axi-demo.txt (the three lines longer than the picture is wide are wrapped at a space), and the sha256 of axi-demo.txt is
written into the GIF's comment, so tests/test_demo_gif.py can tell when the command's output has moved on and the picture has not. The command replays the saved real run in about a second;
the pauses are the recording's, so that a reader can read each block. Pillow and DejaVu Sans Mono are needed to REDRAW the picture (pass --font for another monospace TTF); reading it needs neither.
This file calls no model."""
import hashlib, os, re, subprocess, sys, textwrap

COLS, FONT_PX, LINE_PX, PAD, TITLE_PX = 116, 14, 22, 26, 38
BG, BAR, INK, INK2, MUTED = "#1a1a19", "#262624", "#f0efec", "#c3c2b7", "#898781"
AXI, CHAT, DOT = "#3987e5", "#d95926", ("#4a4a46",) * 3                                     # the front page's slots: AXI blue, the kept chat orange; the window's three dots are grey
FONTS = ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf", "/usr/share/fonts/dejavu/DejaVuSansMono.ttf", "/Library/Fonts/DejaVuSansMono.ttf", "C:/Windows/Fonts/consola.ttf")
BOLDS = ("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", "/usr/share/fonts/dejavu/DejaVuSansMono-Bold.ttf", "/Library/Fonts/DejaVuSansMono-Bold.ttf", "C:/Windows/Fonts/consolab.ttf")
COMMAND = "axi-demo"
HOLD = dict(first=1.7, header=1.5, row=1.3, rows_end=1.3, result=2.8, mean=3.0, source=1.6, prompt=2.0, idle=0.9, type=0.15, enter=0.5)   # seconds: the whole recording is about 20


def here() -> str: return os.path.dirname(os.path.abspath(__file__))
def python_dir() -> str: return os.path.join(here(), "..")


def transcript() -> str:
    """What `axi-demo` prints now (the command is the entry point axi.demo:main)."""
    env = dict(os.environ, PYTHONPATH=python_dir() + os.pathsep + os.environ.get("PYTHONPATH", ""), PYTHONIOENCODING="utf-8")
    return subprocess.run([sys.executable, "-m", "axi.demo"], capture_output=True, text=True, check=True, env=env, cwd=python_dir()).stdout


def digest(text: str) -> str: return hashlib.sha256(text.encode("utf-8")).hexdigest()


def wrapped(text: str):
    """The lines of the transcript as the picture shows them: a line longer than COLS is wrapped at a space, the rest indented by three."""
    out = []
    for ln in text.rstrip("\n").split("\n"):
        if len(ln) <= COLS: out.append(ln); continue
        lead = len(ln) - len(ln.lstrip(" "))
        out.extend(textwrap.wrap(ln, COLS, subsequent_indent=" " * (lead + 3), initial_indent="", break_long_words=False, drop_whitespace=True))
    return out


def colour_runs(line: str, kind: str):
    """[(text, colour, bold)] for one line; kind says which block the line belongs to."""
    if kind == "table_head":
        runs, cur = [], 0
        for i, m in enumerate(re.finditer(r"\S+(?: \S+)*", line)):                           # the header's four column names
            runs.append((" " * (m.start() - cur), INK2, False)); cur = m.end()
            runs.append((m.group(), (INK2, AXI, AXI, CHAT)[min(i, 3)], False))
        return runs
    if kind == "table_row":
        runs, cur = [], 0
        for i, m in enumerate(re.finditer(r"\S+(?: \S+)*", line)):
            runs.append((" " * (m.start() - cur), INK, False)); cur = m.end()
            runs.append((m.group(), (INK2, AXI, AXI, CHAT)[min(i, 3)], i in (1,)))
        return runs
    if kind == "result":
        return marked(line, [(r"\d+ of \d+ steps", AXI), (r"\d+ of \d+ questions", AXI)])
    if kind == "mean":
        return marked(line, [(r"[\d,]+ tokens a step with AXI", AXI), (r"[\d,]+ with the chat kept", CHAT), (r"\(\d+ times\)", INK)])
    return [(line, MUTED if kind == "source" else INK2, False)]


def marked(line: str, spans):
    marks = []
    for pat, col in spans:
        for m in re.finditer(pat, line): marks.append((m.start(), m.end(), col))
    marks.sort(); runs, cur = [], 0
    for a, b, col in marks:
        if a < cur: continue
        runs.append((line[cur:a], INK2, False)); runs.append((line[a:b], col, True)); cur = b
    runs.append((line[cur:], INK2, False))
    return [r for r in runs if r[0]]


def blocks(text: str):
    """The transcript cut into the blocks that appear one after the other: [(name, [(line, kind), ...])]."""
    raw = text.rstrip("\n").split("\n")
    i_head = next(i for i, ln in enumerate(raw) if ln.strip().startswith("steps "))
    i_res = next(i for i, ln in enumerate(raw) if ln.strip().startswith("held list exactly"))
    i_mean = next(i for i, ln in enumerate(raw) if ln.strip().startswith("mean prompt"))
    i_src = next(i for i, ln in enumerate(raw) if ln.strip().startswith("source:"))
    def tag(lns, kind): return [(w, kind) for ln in lns for w in wrapped(ln + "\n")] if lns else []
    out = [("first", tag(raw[:i_head - 1], "plain")), ("header", tag([raw[i_head]], "table_head"))]                  # the blank line before the table and before the result is drawn by the scene
    out += [("row", tag([ln], "table_row")) for ln in raw[i_head + 1:i_res - 1]]
    out += [("result", tag([raw[i_res]], "result")), ("mean", tag([raw[i_mean]], "mean")), ("source", tag(raw[i_src:], "source"))]
    return out


def fonts(path=None):
    from PIL import ImageFont
    reg = path or next(p for p in FONTS if os.path.isfile(p))
    bold = next((p for p in BOLDS if os.path.isfile(p)), reg) if not path else reg
    return ImageFont.truetype(reg, FONT_PX), ImageFont.truetype(bold, FONT_PX)


def render(text: str, font_path=None):
    """[(PIL image, milliseconds)] of the whole recording, consecutive identical frames merged."""
    from PIL import Image, ImageDraw
    reg, bold = fonts(font_path); adv = reg.getlength("M")
    shown = [(ln, k) for _, b in blocks(text) for ln, k in b]
    rows = len(shown) + 2 + sum(1 for name, _ in blocks(text) if name in ("header", "result")) + 1                # blank lines, the command line and the last prompt
    w = int(PAD * 2 + COLS * adv) + 2; h = TITLE_PX + PAD + rows * LINE_PX + PAD // 2

    def scene(typed, out_blocks, cursor, last_prompt):
        im = Image.new("RGB", (w, h), BG); d = ImageDraw.Draw(im)
        d.rectangle((0, 0, w - 1, TITLE_PX), fill=BAR)                                         # square corners: a GIF has no soft edge, and they show on a light page
        for i, c in enumerate(DOT): d.ellipse((16 + i * 22, 13, 28 + i * 22, 25), fill=c)
        title = "axi-demo"; d.text((w / 2 - len(title) * adv / 2, 11), title, font=reg, fill=MUTED)
        def put(col, y, s, colour, b=False):
            for j, ch in enumerate(s):
                if ch != " ": d.text((round(PAD + (col + j) * adv), y), ch, font=bold if b else reg, fill=colour)
        y = TITLE_PX + PAD // 2 + 4; end_col = 0
        put(0, y, "$", AXI, True); put(2, y, typed, INK); end_col = 2 + len(typed)
        if cursor and not out_blocks: d.rectangle((round(PAD + end_col * adv), y + 2, round(PAD + (end_col + 1) * adv) - 1, y + LINE_PX - 3), fill=INK)
        y += LINE_PX
        for bi, (name, lns) in enumerate(out_blocks):
            if name in ("header", "result"): y += LINE_PX                                    # the blank line before the table and before the result
            for ln, kind in lns:
                x = 0
                for t, colour, b in colour_runs(ln, kind): put(x, y, t, colour, b); x += len(t)
                y += LINE_PX
        if last_prompt:
            y += LINE_PX; put(0, y, "$", AXI, True)
            if cursor: d.rectangle((round(PAD + 2 * adv), y + 2, round(PAD + 3 * adv) - 1, y + LINE_PX - 3), fill=INK)
        return im

    bl = blocks(text); frames = []
    def add(img, sec):
        ms = int(round(sec * 1000))
        if frames and frames[-1][0].tobytes() == img.tobytes(): frames[-1] = (frames[-1][0], frames[-1][1] + ms)
        else: frames.append((img, ms))
    for _ in range(1):                                                                          # the empty prompt, the cursor blinking, then the command typed
        add(scene("", [], True, False), HOLD["idle"] / 2); add(scene("", [], False, False), HOLD["idle"] / 4); add(scene("", [], True, False), HOLD["idle"] / 4)
    for i in range(1, len(COMMAND) + 1): add(scene(COMMAND[:i], [], True, False), HOLD["type"])
    add(scene(COMMAND, [], True, False), HOLD["enter"])
    pauses = {"first": HOLD["first"], "header": HOLD["header"], "row": HOLD["row"], "result": HOLD["result"], "mean": HOLD["mean"], "source": HOLD["source"]}
    nrows = sum(1 for n, _ in bl if n == "row"); seen_rows = 0
    for k, (name, _) in enumerate(bl):
        sec = pauses[name]
        if name == "row":
            seen_rows += 1
            if seen_rows == nrows: sec = HOLD["rows_end"]
        add(scene(COMMAND, bl[:k + 1], False, False), sec)
    add(scene(COMMAND, bl, True, True), HOLD["prompt"] / 2); add(scene(COMMAND, bl, False, True), HOLD["prompt"] / 4); add(scene(COMMAND, bl, True, True), HOLD["prompt"] / 4)
    return frames


def write(outdir: str, font_path=None) -> dict:
    from PIL import Image
    text = transcript(); frames = render(text, font_path); imgs = [f for f, _ in frames]
    key = Image.new("RGB", (imgs[0].width, imgs[0].height * 2)); key.paste(imgs[-1], (0, 0)); key.paste(imgs[len(imgs) // 2], (0, imgs[0].height))
    pal = key.quantize(colors=40, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in imgs]
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "axi-demo.txt"), "w", encoding="utf-8", newline="\n") as fh: fh.write(text)
    gif = os.path.join(outdir, "axi-demo.gif")
    q[0].save(gif, save_all=True, append_images=q[1:], duration=[ms for _, ms in frames], loop=0, optimize=True, comment=("axi-demo transcript sha256 " + digest(text)).encode())
    return dict(gif=gif, frames=len(frames), seconds=sum(ms for _, ms in frames) / 1000, bytes=os.path.getsize(gif), size=imgs[0].size, sha256=digest(text))


if __name__ == "__main__":
    r = write(sys.argv[1] if len(sys.argv) > 1 else "docs/img")
    print(f"{r['gif']}: {r['size'][0]} x {r['size'][1]}, {r['frames']} frames, {r['seconds']:.1f} s, {r['bytes'] / 1024:.0f} KB, transcript sha256 {r['sha256'][:12]}")
