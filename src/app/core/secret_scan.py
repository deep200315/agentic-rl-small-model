"""Secret scan for `make check`: known secret values and common key shapes, never printed.

Two checks per file:
- the values of the owner's `.env.azure` (keys and endpoint URLs, so hosts too), when that file
  exists; deployment names are not secret and are skipped;
- shapes that look like credentials: private-key blocks, `sk-` keys, Bearer tokens and
  `api-key` headers with a value, and 32-hex or 84-character Azure-style keys.
A finding names the file and the kind, never the matched text.
"""

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from app.core.eval.azure_env import AzureEnv

PATTERNS = {
    "private key block": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "sk- key": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    "bearer token": re.compile(r"Bearer [A-Za-z0-9._~+/-]{20,}"),
    "api-key header value": re.compile(r"api-key[\"']?\s*[:=]\s*[\"']?[A-Za-z0-9]{20,}"),
    "azure-style key": re.compile(
        r"(?<![A-Za-z0-9])(?:[0-9a-f]{32}|[A-Za-z0-9]{84})(?![A-Za-z0-9])"
    ),
}
# Lock files are full of hashes; they are checked for known values only.
VALUES_ONLY = {"uv.lock", "package-lock.json"}


@dataclass(frozen=True)
class Finding:
    path: Path
    kind: str


def known_values(env_file: Path) -> list[str]:
    """Secret values from `.env.azure` (empty when the file is absent)."""
    if not env_file.is_file():
        return []
    env = AzureEnv(_env_file=env_file)
    values: list[str] = []
    for name, value in env:
        if value is None or name.endswith("_deployment"):
            continue
        text = value.get_secret_value() if hasattr(value, "get_secret_value") else str(value)
        values.append(text)
        if "://" in text:
            values.append(text.split("://", 1)[1].split("/", 1)[0])  # the host on its own
    return [v for v in values if len(v) >= 8]


def tracked_files(root: Path) -> list[Path]:
    out = subprocess.run(
        ["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True, text=True
    ).stdout
    return [root / name for name in out.split("\0") if name]


def scan(files: list[Path], values: list[str]) -> list[Finding]:
    findings: list[Finding] = []
    for path in files:
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, FileNotFoundError, IsADirectoryError):
            continue
        if any(v in text for v in values):
            findings.append(Finding(path, "value from .env.azure"))
        if path.name in VALUES_ONLY:
            continue
        findings += [Finding(path, kind) for kind, rx in PATTERNS.items() if rx.search(text)]
    return findings
