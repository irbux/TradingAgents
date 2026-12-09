"""Regression test for fix round 6 of trada-0002 (owner decision 2026-12-09).

A checkpoint written by older code after a free-text manager answer, and
before the memory write, is resumed on the new code. The resume skips the
manager, so the rating rule must also hold for the completed state: the state
rating, the propagate() signal and the memory entry are REVIEW.
"""

from __future__ import annotations

import gc
import os
import shutil
import tempfile
from datetime import timedelta
from pathlib import Path

import pytest

from tests import decision_sample_run as sample
from tradingagents.agents.managers import portfolio_manager
from tradingagents.graph.trading_graph import TradingAgentsGraph

LATER = sample.CLOCK_START + timedelta(minutes=5)   # a resume runs later


@pytest.fixture
def fast_tmp(tmp_path):
    """A private temporary directory in /dev/shm when there is one (SQLite checkpoints)."""
    root = Path("/dev/shm")
    if not (root.is_dir() and os.access(root, os.W_OK)):
        yield tmp_path
        return
    path = Path(tempfile.mkdtemp(prefix="trada-0002-r6-", dir=root))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def old_manager(rating: str, fields: dict):
    """The Portfolio Manager of older code: the free-text rating as the state rating, no typed fields."""
    def decide(llm, structured_llm, prompt, state):
        return llm.invoke(prompt).content, rating, dict(fields)
    return decide


# Old state shapes: trada-main 2fa2a3a3 (no decision_fields) and caf22b24b (free-text fields).
OLD_SHAPES = {
    "trada-main": ("Overweight", {}),
    "caf22b24b": ("Buy", {"source": "free_text", "retried": False}),
}


@pytest.mark.unit
@pytest.mark.parametrize("shape", [*OLD_SHAPES, "current"])
def test_a_resumed_free_text_checkpoint_is_review(fast_tmp, monkeypatch, shape):
    # 1. Write the checkpoint: the manager answers, the state-log write fails, the checkpoint stays.
    first = sample.model_for(sample.SCENARIOS["free-text"])
    with monkeypatch.context() as patch:
        if shape in OLD_SHAPES:
            patch.setattr(portfolio_manager, "decide", old_manager(*OLD_SHAPES[shape]))
        patch.setattr(TradingAgentsGraph, "_log_state", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
        with pytest.raises(OSError, match="disk full"):
            sample.run(fast_tmp, "free-text", first, checkpoint_enabled=True)
    gc.collect()

    # 2. Resume on the new code: no model call.
    seen = []
    real = TradingAgentsGraph.propagate

    def propagate(self, *args, **kwargs):
        state, signal = real(self, *args, **kwargs)
        seen.append((self, signal))
        return state, signal

    monkeypatch.setattr(TradingAgentsGraph, "propagate", propagate)
    model = sample.model_for(sample.SCENARIOS["free-text"])
    state, record, _ = sample.run(fast_tmp, "free-text", model, clock_start=LATER, checkpoint_enabled=True)
    graph, signal = seen[0]

    assert model.calls == []
    assert state["final_rating"] == signal == record["rating"] == "REVIEW"
    assert [e["rating"] for e in graph.memory_log.load_entries()] == ["REVIEW"]
    assert record["diagnostics"]["text_rating"] == "Overweight"      # the text rating stays a diagnostic
