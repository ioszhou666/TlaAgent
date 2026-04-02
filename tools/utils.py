import re
from datetime import datetime


def utc_now() -> str:
    return datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")


def timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H%M%S")


def slugify(text: str, max_len: int = 40) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()
    if not cleaned:
        cleaned = "run"
    return cleaned[:max_len]
