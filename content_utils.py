from pathlib import Path


def get_teorie_dir(file: str | None = None) -> Path:
    try:
        base = Path(file).resolve().parent if file else Path.cwd()
    except Exception:
        base = Path.cwd()
    return base / "teorie"


def load_md(path: Path) -> str:
    return path.read_text(encoding="utf-8")
