"""Secret redaction. Tokens are never written to logs or errors."""

from __future__ import annotations

import os
import re
from pathlib import Path

_BEARER = re.compile(r"(?i)bearer\s+[A-Za-z0-9\-._~+/]+=*")
_ENV_NAMES = ("OANDA_API_TOKEN", "OANDA_TOKEN", "ATLAS_TOKEN")


def load_project_env(path: Path | None = None) -> None:
    """Load `.env` into the process. Existing environment variables win.

    The file is never printed. A missing file is ignored.
    """
    candidates: list[Path] = []
    if path is not None:
        candidates.append(Path(path))
    else:
        candidates.append(Path.cwd() / ".env")
        candidates.append(Path(__file__).resolve().parents[1] / ".env")
    seen: set[Path] = set()
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved in seen or not resolved.is_file():
            continue
        seen.add(resolved)
        for line in resolved.read_text(encoding="utf-8").splitlines():
            raw = line.strip()
            if not raw or raw.startswith("#") or "=" not in raw:
                continue
            key, value = raw.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


def known_secrets(extra: list[str] | None = None) -> list[str]:
    found: list[str] = []
    for name in _ENV_NAMES:
        value = os.environ.get(name, "")
        if value:
            found.append(value)
    if extra:
        found.extend(s for s in extra if s)
    return found


def redact(text: str, secrets: list[str] | None = None) -> str:
    if text is None:
        return ""
    cleaned = str(text)
    for secret in secrets if secrets is not None else known_secrets():
        if secret:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    cleaned = _BEARER.sub("Bearer [REDACTED]", cleaned)
    return cleaned


class SecretRedactionFilter:
    """logging.Filter that scrubs bearer tokens and known secrets."""

    def filter(self, record) -> bool:  # noqa: A003 - logging API
        if isinstance(record.msg, str):
            record.msg = redact(record.msg)
        if record.args:
            record.args = tuple(redact(str(a)) if not isinstance(a, (int, float)) else a for a in record.args)
        return True
