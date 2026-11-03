"""The secret scan finds planted secrets and never repeats them."""

from pathlib import Path

import pytest

from app.core.secret_scan import Finding, known_values, scan

KEY = "Zq8vN2kLm4Pr7sT1uW3xY5zA6bC9dE0f"  # planted: 32 mixed characters, not a real key


def write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def test_known_values_include_keys_urls_and_hosts_but_not_deployment_names(tmp_path: Path) -> None:
    env = write(
        tmp_path,
        ".env.azure",
        f"AZURE_GPT4O_API_KEY={KEY}\nAZURE_GPT4O_BASE_URL=https://acme-1.openai.azure.com/openai/v1\n"
        "AZURE_GPT4O_DEPLOYMENT=gpt-4o\n",
    )
    values = known_values(env)
    assert KEY in values and "acme-1.openai.azure.com" in values
    assert "gpt-4o" not in values
    assert known_values(tmp_path / "missing") == []


def test_a_planted_value_is_found_and_the_finding_does_not_repeat_it(tmp_path: Path) -> None:
    leaked = write(tmp_path, "run.log", f'{{"event": "call", "header": "{KEY}"}}\n')
    findings = scan([leaked], [KEY])
    assert Finding(leaked, "value from .env.azure") in findings
    assert all(KEY not in str(f) for f in findings)


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("-----BEGIN RSA PRIVATE KEY-----", "private key block"),
        ("token = sk-abcdefghijklmnopqrstuvwx", "sk- key"),
        ("Authorization: Bearer abcdefghijklmnopqrstuvwxyz", "bearer token"),
        ('"api-key": "abcdefghijklmnopqrstuvwxyz"', "api-key header value"),
        ("key 0123456789abcdef0123456789abcdef here", "azure-style key"),
    ],
)
def test_credential_shapes_are_found(tmp_path: Path, text: str, kind: str) -> None:
    path = write(tmp_path, "notes.md", text)
    assert Finding(path, kind) in scan([path], [])


def test_lock_files_are_checked_for_values_only(tmp_path: Path) -> None:
    lock = write(tmp_path, "uv.lock", "hash = 0123456789abcdef0123456789abcdef\n")
    assert scan([lock], []) == []
    assert scan([lock], ["0123456789abcdef"]) == [Finding(lock, "value from .env.azure")]
