"""The front page (README.md) as PyPI shows it.

On GitHub a link such as docs/AXI_COMPANY_BRIEF.md or a picture such as docs/img/headline-numbers-light.svg points at a file of this repository. PyPI shows the same text on
pypi.org/project/axi-runtime/, where those paths lead nowhere, so the links open "page not found" and the pictures do not load. This script writes every such link and picture
as a full address inside this repository (links to github.com/.../blob/main/..., pictures to raw.githubusercontent.com/.../main/...). It touches nothing else in the text.

The release workflow (.github/workflows/release.yml) runs it on the copy of README.md in the workflow's own checkout, just before the package is built, so the committed README.md
keeps its short paths (they are what GitHub shows, and tests/test_readme.py checks that each one exists). The same file checks the built wheel afterwards.

Run from the repository root:
    python3 python/tools/pypi_readme.py README.md           rewrite that file in place
    python3 python/tools/pypi_readme.py --check FILE        list the links and pictures that still use a short path in FILE (the wheel's METADATA, say); exit 1 if there are any
This file reads and writes text only. It calls no model and imports nothing from the axi package."""
import re, sys

REPO = "gaurshalendra2412/axi-runtime"
REF = "main"
IMAGE_EXT = (".svg", ".png", ".jpg", ".jpeg", ".gif", ".webp")

MD_LINK = re.compile(r"(\]\()([^)\s]+)(\))")
ATTR = re.compile(r'\b(src|srcset|href)="([^"]+)"')


def is_short_path(target: str) -> bool:
    """True for a path inside the repository (docs/x.md, ../x, ./x): no scheme, not //host, not an in-page #anchor."""
    return bool(target) and not re.match(r"^([A-Za-z][A-Za-z0-9+.\-]*:|//|#)", target)


def full_address(target: str, picture: bool) -> str:
    path, _, frag = target.partition("#")
    path = re.sub(r"^(\./|\.\./)+", "", path)
    if picture or path.lower().endswith(IMAGE_EXT):
        return f"https://raw.githubusercontent.com/{REPO}/{REF}/{path}"
    kind = "tree" if path.endswith("/") else "blob"
    return f"https://github.com/{REPO}/{kind}/{REF}/{path}" + (f"#{frag}" if frag else "")


def rewrite(text: str) -> tuple:
    """Returns (new text, number of addresses written in full)."""
    count = 0

    def md(m):
        nonlocal count
        if not is_short_path(m.group(2)): return m.group(0)
        count += 1
        return m.group(1) + full_address(m.group(2), picture=False) + m.group(3)

    def attr(m):
        nonlocal count
        if not is_short_path(m.group(2)): return m.group(0)
        count += 1
        return f'{m.group(1)}="{full_address(m.group(2), picture=m.group(1) in ("src", "srcset"))}"'

    return ATTR.sub(attr, MD_LINK.sub(md, text)), count


def short_paths(text: str) -> list:
    """Every link and picture target in the text that is still a path inside the repository."""
    found = [m.group(2) for m in MD_LINK.finditer(text)] + [m.group(2) for m in ATTR.finditer(text)]
    return [t for t in found if is_short_path(t)]


def main(argv) -> int:
    if len(argv) == 3 and argv[1] == "--check":
        with open(argv[2], encoding="utf-8") as f: left = short_paths(f.read())
        for t in left: print("short path still in the text:", t)
        print(len(left), "short paths left")
        return 1 if left else 0
    if len(argv) == 2:
        with open(argv[1], encoding="utf-8") as f: text = f.read()
        new, count = rewrite(text)
        with open(argv[1], "w", encoding="utf-8", newline="") as f: f.write(new)
        print(f"{argv[1]}: {count} links and pictures written as full addresses")
        return 0
    print(__doc__.split("Run from")[1].split("This file reads")[0].strip()); return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
