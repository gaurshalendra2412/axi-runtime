"""Implements python/tools/pypi_readme.py: the front page (README.md) as PyPI shows it, with every link and picture that names a file of this repository written as a full address.
On GitHub docs/AXI_COMPANY_BRIEF.md opens the page; on pypi.org/project/axi-runtime/ it opens "page not found", and docs/img/*.svg does not load. It checks that
  1. each kind of short path (a markdown link, href, src, srcset, a folder, a link with a #anchor, a picture linked from markdown) becomes the right full address, and that a full address, an #anchor, a mailto: and
     a link to another site are left exactly as they are;
  2. on the real README.md: no short path is left, the number rewritten is the number there was, putting the prefixes back gives the committed text character for character (so nothing but the addresses changed), and every
     address points at a file or folder that exists in this repository;
  3. running it again changes nothing, and the --check mode of the script says 1 for the committed README.md and 0 for the rewritten one;
  4. the check notices a doctored page: one short path added back to the rewritten text is found.
What it does NOT show: that GitHub serves those addresses today (they point at the main branch, so a file must be on main to open), or how PyPI draws the page. The release workflow looks at the wheel it built with the same --check."""
import os, re, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import pypi_readme as P

BLOB = f"https://github.com/{P.REPO}/blob/{P.REF}/"
TREE = f"https://github.com/{P.REPO}/tree/{P.REF}/"
RAW = f"https://raw.githubusercontent.com/{P.REPO}/{P.REF}/"


def read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as f:
        return f.read()


def test_each_kind_of_short_path_becomes_a_full_address_and_nothing_else_moves():
    cases = {
        "[brief](docs/AXI_COMPANY_BRIEF.md)": f"[brief]({BLOB}docs/AXI_COMPANY_BRIEF.md)",
        '<a href="docs/ARTICLES.md">x</a>': f'<a href="{BLOB}docs/ARTICLES.md">x</a>',
        "[code](python/axi/easy.py)": f"[code]({BLOB}python/axi/easy.py)",
        "[licence](LICENSE)": f"[licence]({BLOB}LICENSE)",
        "[folder](docs/)": f"[folder]({TREE}docs/)",
        "[part](docs/RFC-001.md#top)": f"[part]({BLOB}docs/RFC-001.md#top)",
        '<img alt="a" src="docs/img/a-light.svg">': f'<img alt="a" src="{RAW}docs/img/a-light.svg">',
        '<source media="(prefers-color-scheme: dark)" srcset="docs/img/a-dark.svg">': f'<source media="(prefers-color-scheme: dark)" srcset="{RAW}docs/img/a-dark.svg">',
        "![pic](docs/img/b.png)": f"![pic]({RAW}docs/img/b.png)",
        "[dot](./docs/X.md)": f"[dot]({BLOB}docs/X.md)",
    }
    for old, new in cases.items():
        out, n = P.rewrite(old)
        assert out == new and n == 1, (old, out)
    same = ["[a](https://example.org/x)", "[a](#section)", "[a](mailto:x@example.org)", '<a href="https://github.com/gaurshalendra2412/axi-runtime/actions">x</a>',
            '<img src="https://github.com/gaurshalendra2412/axi-runtime/actions/workflows/ci.yml/badge.svg">', "[a](//example.org/x)", "plain docs/AXI_COMPANY_BRIEF.md text, and `docs/x.md` in backticks"]
    for s in same:
        assert P.rewrite(s) == (s, 0), s


def back(text):
    """Puts the short paths back, to compare with the committed text."""
    for pre in (BLOB, TREE, RAW):
        text = text.replace(pre, "")
    return text


def test_the_real_front_page_loses_no_short_path_and_changes_nothing_else():
    old = read("README.md")
    before = P.short_paths(old)
    assert len(before) > 30, len(before)                       # the page does name many files of the repository
    new, n = P.rewrite(old)
    assert n == len(before) and P.short_paths(new) == []
    assert new != old and len(re.findall(r"\r", new)) == 0
    targets = [t for t in re.findall(r'(?:\]\(|(?:src|srcset|href)=")([^)"\s]+)', new) if t.startswith((BLOB, TREE, RAW))]
    assert len(targets) == n, (len(targets), n)
    for t in targets:
        rel = back(t).split("#")[0]
        assert os.path.exists(os.path.join(ROOT, rel)), ("no such file in the repository", rel)
    stripped = new                                              # outside the addresses the text is the committed text, character for character
    for t in targets:
        stripped = stripped.replace(t, back(t), 1)
    assert stripped == old, "something other than an address changed"


def test_running_it_again_changes_nothing_and_the_check_mode_reports_it():
    old = read("README.md")
    new, _ = P.rewrite(old)
    assert P.rewrite(new) == (new, 0)
    with tempfile.TemporaryDirectory() as d:
        a, b = os.path.join(d, "old.md"), os.path.join(d, "new.md")
        for p, t in ((a, old), (b, new)):
            with open(p, "w", encoding="utf-8", newline="") as f: f.write(t)
        assert P.main(["x", "--check", a]) == 1 and P.main(["x", "--check", b]) == 0
        assert P.main(["x", a]) == 0
        with open(a, encoding="utf-8") as f: assert f.read() == new


def test_the_check_notices_one_short_path_added_back():
    new, _ = P.rewrite(read("README.md"))
    for bad in (new + "\n[x](docs/NEW.md)\n", new + '\n<img src="docs/img/new.svg">\n', new + '\n<a href="python/axi/easy.py">x</a>\n'):
        assert len(P.short_paths(bad)) == 1, bad[-40:]
    assert P.short_paths(new + "\n[x](#a) [y](https://example.org)\n") == []


if __name__ == "__main__":
    n = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn): fn(); print("PASS", name); n += 1
    print(n, "tests passed")
