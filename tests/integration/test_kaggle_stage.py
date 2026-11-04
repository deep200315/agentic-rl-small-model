"""gpu/kaggle/stage.sh functions under bash, on fake inputs: the weight copy and the step caps.

- `local_copy`: loading straight from the /kaggle/input mount took 36 min for the 4B base in the
  first smoke, so the stages load from a local copy.
- `step_cap` and `bounded`: each step's timeout, which also enforces a stage's own deadline (the
  smoke's 25 min).

`arl session-left` and GNU `timeout` are stand-ins here: the stand-in records the cap it was
given and runs the command, and the real kill is GNU timeout's own job on Kaggle.
"""

import re
import subprocess
import time
from pathlib import Path

STAGE = Path(__file__).parents[2] / "gpu" / "kaggle" / "stage.sh"


def functions(*names: str) -> str:
    """The named shell functions, cut out of stage.sh."""
    script = STAGE.read_text()
    found = [
        re.search(rf"^{name}\(\) {{.*?^}}$", script, re.MULTILINE | re.DOTALL) for name in names
    ]
    assert all(found), names
    return "\n".join(match.group(0) for match in found if match)


def bash(
    tmp_path: Path, body: str, *, session_left: int = 3600, deadline: int | None = None
) -> subprocess.CompletedProcess[str]:
    """Run `body` after the stage's functions, with stand-ins for `arl` and `timeout`."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    arl = bin_dir / "arl"
    arl.write_text(f"#!/bin/sh\necho {session_left}\n")
    timeout = bin_dir / "timeout"  # skip options, record the duration, run the rest
    timeout.write_text(
        '#!/bin/sh\nwhile case "$1" in -*) true;; *) false;; esac; do shift; done\n'
        f'echo "$1" >> {tmp_path / "caps"}\nshift\nexec "$@"\n'
    )
    for tool in (arl, timeout):
        tool.chmod(0o755)
    script = f"""set -euo pipefail
PATH={bin_dir}:$PATH
ARL={arl}
INPUT={tmp_path / "input"}
LOCAL_WEIGHTS={tmp_path / "local"}
{f"STAGE_DEADLINE={deadline}" if deadline else ""}
{functions("die", "step_cap", "bounded", "local_copy")}
{body}
"""
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True)


def caps(tmp_path: Path) -> list[str]:
    return (tmp_path / "caps").read_text().split()


def test_a_model_under_input_is_copied_once_with_its_layout_and_timing(tmp_path: Path) -> None:
    model = tmp_path / "input" / "notebooks" / "me" / "weights" / "qwen3-4b"
    (model / "sub").mkdir(parents=True)
    (model / "config.json").write_text("{}")
    (model / "model-00001-of-00002.safetensors").write_bytes(b"\0" * 4096)
    (model / "sub" / "tokenizer.json").write_text("{}")

    first = bash(tmp_path, f"local_copy {model}")

    copy = tmp_path / "local" / "qwen3-4b"
    assert first.returncode == 0, first.stderr
    assert first.stdout.strip() == str(copy)
    assert (copy / "model-00001-of-00002.safetensors").read_bytes() == b"\0" * 4096
    assert (copy / "sub" / "tokenizer.json").is_file() and (copy / ".complete").is_file()
    assert re.search(r"copied \d+ MiB from .* in \d+ s \(about \d+ MiB/s\)", first.stderr)
    assert set(caps(tmp_path)) == {"3000"}  # every file copy is capped

    (model / "config.json").write_text('{"changed": true}')
    again = bash(tmp_path, f"local_copy {model}")
    assert again.stdout.strip() == str(copy) and again.stderr == ""  # done once per session
    assert (copy / "config.json").read_text() == "{}"


def test_anything_not_under_input_is_used_as_it_is(tmp_path: Path) -> None:
    (tmp_path / "input").mkdir()
    elsewhere = tmp_path / "merged"
    elsewhere.mkdir()
    for model in ("Qwen/Qwen3-4B-Instruct-2507", str(elsewhere)):
        assert bash(tmp_path, f"local_copy {model}").stdout.strip() == model
    assert not (tmp_path / "local").exists()


def test_a_half_finished_copy_is_redone(tmp_path: Path) -> None:
    model = tmp_path / "input" / "weights" / "m"
    model.mkdir(parents=True)
    (model / "w.safetensors").write_text("full")
    stale = tmp_path / "local" / "m"
    stale.mkdir(parents=True)
    (stale / "w.safetensors").write_text("part")  # no .complete marker: an interrupted copy

    assert bash(tmp_path, f"local_copy {model}").returncode == 0
    assert (stale / "w.safetensors").read_text() == "full"


def test_a_step_may_run_to_10_min_before_the_session_limit(tmp_path: Path) -> None:
    result = bash(tmp_path, "step_cap", session_left=3600)
    assert result.stdout.strip() == "3000"


def test_a_stage_deadline_caps_every_step_at_what_is_left_of_it(tmp_path: Path) -> None:
    deadline = int(time.time()) + 300
    result = bash(tmp_path, "bounded echo ran", session_left=3600, deadline=deadline)
    assert result.returncode == 0 and result.stdout.strip() == "ran"
    [cap] = caps(tmp_path)
    assert 290 <= int(cap.removesuffix("s")) <= 300


def test_no_step_starts_past_the_deadline_or_near_the_session_limit(tmp_path: Path) -> None:
    late = bash(tmp_path, "bounded echo ran", deadline=int(time.time()) + 30)
    assert late.returncode == 1 and "the stage's time limit is reached" in late.stderr
    assert "ran" not in late.stdout
    short = bash(tmp_path, "bounded echo ran", session_left=800)
    assert short.returncode == 1 and "less than 15 min left" in short.stderr


def test_a_step_stopped_at_its_cap_says_so_and_fails_the_stage(tmp_path: Path) -> None:
    result = bash(tmp_path, "bounded sh -c 'exit 124'\necho after")
    assert result.returncode == 124
    assert "stopped after 3000 s, the time limit: sh -c exit 124" in result.stderr
    assert "after" not in result.stdout


def test_the_art_check_writes_its_logs_inside_the_stages_output(tmp_path: Path) -> None:
    """`art_check` hands the CLI an --out inside the logs folder and no /tmp working folder,
    so ART's server log comes back with the pull (the fifth smoke's did not)."""
    train_arl = tmp_path / "train-arl"
    train_arl.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    train_arl.chmod(0o755)
    body = f"""TRAIN_ARL={train_arl}
PROFILE=(--profile kaggle-t4)
BASE_MODEL=/tmp/arl-weights/qwen3
{functions("art_check")}
art_check verifiable gpu/results-kaggle-smoke/logs
"""
    result = bash(tmp_path, body)
    args = result.stdout.split()
    assert result.returncode == 0, result.stderr
    assert args[:5] == ["art-runtime-check", "--profile", "kaggle-t4", "--reward", "verifiable"]
    assert args[args.index("--out") + 1] == "gpu/results-kaggle-smoke/logs/art-runtime-check.json"
    assert "--workdir" not in args and not any(a.startswith("/tmp/arl-art") for a in args)


def test_the_memory_summary_reports_a_gpu_that_stayed_at_zero(tmp_path: Path) -> None:
    """The sixth smoke stopped before any model loaded: both GPUs at 0 MiB all along."""
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "gpu-memory.csv").write_text("0, 0, 15360\n1, 0, 15360\n0, 3, 15360\n1, 0, 15360\n")
    result = subprocess.run(
        ["bash", "-c", f"{functions('peak_memory')}\npeak_memory {logs}"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.splitlines() == [
        "GPU 0 peak 3 MiB of 15360 MiB",
        "GPU 1 peak 0 MiB of 15360 MiB",
    ]
