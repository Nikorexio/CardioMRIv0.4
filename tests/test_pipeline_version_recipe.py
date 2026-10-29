"""`pipeline_version.py train` runs a recipe that is one command or a chain of commands."""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import pipeline_version as pv  # noqa: E402


def _run(monkeypatch, recipe, reproduce=True):
    registry = {"main": "x", "versions": {"x": {"weights": "outputs/registered",
                                                "reproduce_recipe": recipe,
                                                "from_scratch_recipe": recipe}}}
    calls = []
    monkeypatch.setattr(pv, "load", lambda: registry)
    monkeypatch.setattr(pv.subprocess, "run", lambda command, **kw: calls.append(command[1:]))
    pv.command_train(SimpleNamespace(version="x", out="outputs/new", reproduce=reproduce))
    return calls


NEW = str(Path("outputs/new"))


def test_single_command_recipe(monkeypatch):
    calls = _run(monkeypatch, ["a.py", "--out", "{out}"])
    assert calls == [["a.py", "--out", NEW]]


def test_chain_recipe_runs_in_order_with_intermediate(monkeypatch):
    calls = _run(monkeypatch, [["a.py", "--out", "{out}_train"],
                               ["b.py", "--out", "{out}", "--reuse-models", "{out}_train"]])
    assert calls == [["a.py", "--out", NEW + "_train"],
                     ["b.py", "--out", NEW, "--reuse-models", NEW + "_train"]]
