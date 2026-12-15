"""Load configs/racoknn.yaml. The analysis scripts take their settings from this file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for cand in (here.parent, *here.parents):
        if (cand / "build_cohorts.py").is_file() and (cand / "paths.py").is_file():
            return cand
    raise RuntimeError("repository root not found")


def config_path() -> Path:
    return repo_root() / "configs" / "racoknn.yaml"


def _scalar(token: str):
    if token.startswith("[") and token.endswith("]"):
        inner = token[1:-1].strip()
        if not inner:
            return []
        return [_scalar(part.strip()) for part in inner.split(",")]
    if (token.startswith('"') and token.endswith('"')) or (token.startswith("'") and token.endswith("'")):
        return token[1:-1]
    try:
        if any(mark in token.lower() for mark in (".", "e")):
            return float(token)
        return int(token)
    except ValueError:
        return token


def parse_yaml(text: str) -> dict:
    root: dict = {}
    stack: list[tuple[int, dict]] = [(-1, root)]
    for raw in text.splitlines():
        stripped = raw.split("#", 1)[0].rstrip()
        if not stripped.strip():
            continue
        indent = len(stripped) - len(stripped.lstrip(" "))
        line = stripped.strip()
        if ":" not in line:
            raise ValueError(f"cannot parse {line!r} in {config_path()}")
        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip()
        while stack and indent <= stack[-1][0]:
            stack.pop()
        parent = stack[-1][1]
        if value == "":
            node: dict = {}
            parent[key] = node
            stack.append((indent, node))
        else:
            parent[key] = _scalar(value)
    return root


@lru_cache(maxsize=1)
def load_config() -> dict:
    path = config_path()
    if not path.is_file():
        raise FileNotFoundError(path)
    return parse_yaml(path.read_text(encoding="utf-8"))
