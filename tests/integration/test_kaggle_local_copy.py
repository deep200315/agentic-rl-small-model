"""gpu/kaggle/stage.sh `local_copy`: model folders under /kaggle/input are copied to local disk.

Loading straight from the /kaggle/input mount took 36 min for the 4B base in the first smoke;
the stages now load from a local copy. The function runs here under bash on a fake input tree.
"""

import re
import subprocess
from pathlib import Path

STAGE = Path(__file__).parents[2] / "gpu" / "kaggle" / "stage.sh"


def functions(*names: str) -> str:
    """The named shell functions, cut out of stage.sh."""
    script = STAGE.read_text()
    return "\n".join(
        re.search(rf"^{name}\(\) {{.*?^}}$", script, re.MULTILINE | re.DOTALL).group(0)  # type: ignore[union-attr]
        for name in names
    )


def local_copy(tmp_path: Path, model: str) -> subprocess.CompletedProcess[str]:
    script = f"""set -euo pipefail
INPUT={tmp_path / "input"}
LOCAL_WEIGHTS={tmp_path / "local"}
{functions("die", "local_copy")}
local_copy {model}
"""
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True, check=True)


def test_a_model_under_input_is_copied_once_with_its_layout_and_timing(tmp_path: Path) -> None:
    model = tmp_path / "input" / "notebooks" / "me" / "weights" / "qwen3-4b"
    (model / "sub").mkdir(parents=True)
    (model / "config.json").write_text("{}")
    (model / "model-00001-of-00002.safetensors").write_bytes(b"\0" * 4096)
    (model / "sub" / "tokenizer.json").write_text("{}")

    first = local_copy(tmp_path, str(model))

    copy = tmp_path / "local" / "qwen3-4b"
    assert first.stdout.strip() == str(copy)
    assert (copy / "model-00001-of-00002.safetensors").read_bytes() == b"\0" * 4096
    assert (copy / "sub" / "tokenizer.json").is_file() and (copy / ".complete").is_file()
    assert re.search(r"copied \d+ MiB from .* in \d+ s \(about \d+ MiB/s\)", first.stderr)

    (model / "config.json").write_text('{"changed": true}')
    again = local_copy(tmp_path, str(model))
    assert again.stdout.strip() == str(copy) and again.stderr == ""  # done once per session
    assert (copy / "config.json").read_text() == "{}"


def test_anything_not_under_input_is_used_as_it_is(tmp_path: Path) -> None:
    (tmp_path / "input").mkdir()
    elsewhere = tmp_path / "merged"
    elsewhere.mkdir()
    for model in ("Qwen/Qwen3-4B-Instruct-2507", str(elsewhere)):
        result = local_copy(tmp_path, model)
        assert result.stdout.strip() == model
    assert not (tmp_path / "local").exists()


def test_a_half_finished_copy_is_redone(tmp_path: Path) -> None:
    model = tmp_path / "input" / "weights" / "m"
    model.mkdir(parents=True)
    (model / "w.safetensors").write_text("full")
    stale = tmp_path / "local" / "m"
    stale.mkdir(parents=True)
    (stale / "w.safetensors").write_text("part")  # no .complete marker: an interrupted copy

    local_copy(tmp_path, str(model))

    assert (stale / "w.safetensors").read_text() == "full"
