from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "FULL_REPO_DUMP.md"

EXCLUDED_DIRS = {".git", ".venv", "venv", "__pycache__", "cpp/build"}
EXCLUDED_SUFFIXES = {".png", ".json", ".csv", ".qdrep", ".nsys-rep", ".ncu-rep"}


def should_skip(path: Path) -> bool:
    for part in path.parts:
        if part in EXCLUDED_DIRS:
            return True
    if path.suffix in EXCLUDED_SUFFIXES:
        return True
    return False


def main() -> None:
    lines: list[str] = ["# Full Repository Dump", ""]
    for path in sorted(ROOT.rglob("*")):
        if path.is_dir() or path == OUTPUT or should_skip(path):
            continue
        rel = path.relative_to(ROOT)
        lines.append(f"## {rel.as_posix()}")
        lines.append("")
        lines.append("```")
        lines.append(path.read_text(encoding="utf-8"))
        lines.append("```")
        lines.append("")
    OUTPUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
