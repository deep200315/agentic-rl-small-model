"""Reading a git working tree: its commit and its uncommitted changes (the eval gate's pin)."""

import subprocess
from pathlib import Path

from app.core.env.kaavali import git_checkout, kaavali_checkout


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, check=True, text=True
    ).stdout.strip()


def test_git_checkout_reads_the_commit_and_every_kind_of_change(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "checks.py").write_text("PASS = True\n")
    git(repo, "init", "-q")
    git(repo, "add", ".")
    git(repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-qm", "c")

    clean = git_checkout(repo / "src")
    assert clean is not None and clean.clean
    assert clean.commit == git(repo, "rev-parse", "HEAD") and clean.root == repo.resolve()

    (repo / "src" / "checks.py").write_text("PASS = False\n")
    (repo / "src" / "new.py").write_text("")
    dirty = git_checkout(repo)
    assert dirty is not None and not dirty.clean
    assert dirty.changed == [" M src/checks.py", "?? src/new.py"]


def test_git_checkout_is_none_outside_a_repository(tmp_path: Path) -> None:
    assert git_checkout(tmp_path) is None


def test_the_imported_kaavali_is_a_checkout() -> None:
    checkout = kaavali_checkout()
    assert checkout is not None and len(checkout.commit) == 40
    assert (checkout.root / "src" / "kaavali").is_dir()
