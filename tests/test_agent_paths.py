import os

import pytest

from smile_msi.agent import tools
from smile_msi.agent.core import Agent


class _Provider:
    name = "fake"

    def settings(self):
        return {"model": "scripted"}

    def start(self, system, tools_):
        pass


def test_show_file_treats_a_different_drive_as_outside(tmp_path, monkeypatch):
    target = tmp_path / "a.png"
    target.write_bytes(b"x")
    monkeypatch.setattr(tools, "share_roots", lambda: [str(tmp_path)])

    def other_drive(paths):
        raise ValueError("Paths don't have the same drive")

    monkeypatch.setattr(os.path, "commonpath", other_drive)
    agent = Agent(_Provider(), emit=lambda e: None, approve=lambda r: (True, ""))
    with pytest.raises(PermissionError):
        agent.toolbox.show_file(str(target))
