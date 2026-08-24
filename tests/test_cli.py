"""Unit tests for the CLI surface."""

from __future__ import annotations

from rag_kt import __version__
from rag_kt.cli import main


def test_version(capsys):
    assert main(["version"]) == 0
    assert f"rag-kt {__version__}" in capsys.readouterr().out


def test_info(capsys):
    assert main(["info"]) == 0
    out = capsys.readouterr().out
    assert "data dir" in out
    assert "knowledge base" in out


def test_unknown_command():
    try:
        main(["bogus"])
    except SystemExit as exc:
        assert exc.code == 2
