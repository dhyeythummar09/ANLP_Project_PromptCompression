"""A file briefly held by another program must not kill a long run."""
import os

import pytest

from src.utils import artifacts


def test_replace_waits_out_a_locked_file(tmp_path, monkeypatch):
    real, calls = os.replace, []

    def locked_twice(a, b):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError
        real(a, b)

    monkeypatch.setattr(artifacts.os, "replace", locked_twice)
    monkeypatch.setattr(artifacts.time, "sleep", lambda s: None)
    artifacts.atomic_json(tmp_path / "x.json", {"a": 1})
    assert len(calls) == 3 and (tmp_path / "x.json").read_text().strip().startswith("{")
    monkeypatch.setattr(artifacts.os, "replace", lambda a, b: (_ for _ in ()).throw(PermissionError()))
    with pytest.raises(PermissionError):
        artifacts.replace_file("a", "b", tries=3)
