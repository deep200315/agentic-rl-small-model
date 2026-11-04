"""runlog's run.log takes scalars only: structured values go in as JSON text."""

import json

from app.core.runlog_io import log_fields


def test_scalars_pass_and_lists_and_dicts_become_json_text() -> None:
    fields = log_fields(
        {"n": 3, "x": 0.5, "ok": True, "s": "a", "none": None, "dirs": ["/a", "/b"], "m": {"k": 1}}
    )
    assert fields["n"] == 3 and fields["x"] == 0.5 and fields["ok"] is True
    assert fields["s"] == "a" and fields["none"] is None
    assert json.loads(str(fields["dirs"])) == ["/a", "/b"]
    assert json.loads(str(fields["m"])) == {"k": 1}
