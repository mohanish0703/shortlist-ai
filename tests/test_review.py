"""Regression tests for the review boundary and catalog cache."""

from dataclasses import replace

import pytest
from conftest import J1, fake_services

from shortlist import graph


@pytest.mark.parametrize(
    "answer",
    [
        {"action": "approve", "add": ["R2"]},
        {"action": "reject", "remove": ["R1"]},
        {"action": "edit", "add": ["R2", "R2"]},
        {"action": "edit", "remove": ["R1", "R1"]},
        {"action": "edit", "add": ["R2"], "remove": ["R2"]},
        {"action": "edit", "remove": ["R2"]},
        {"action": "edit", "add": ["R1"]},
    ],
)
def test_invalid_changes(answer):
    state = {"proposed": ["R1"], "resumes": {"R1": "", "R2": ""}}
    decision, error = graph.check_decision(state, answer)
    assert decision is None and error


def test_review_never_uses_unverified_prose(tmp_path):
    def unexpected(*args):
        pytest.fail("review requested free-form explanations")

    services = replace(fake_services(tmp_path, []), explain=unexpected)
    flow = graph.build_graph(graph.sqlite_checkpointer(tmp_path / "review.sqlite"))
    result = flow.invoke(
        {"job": J1.model_dump(), "resumes": {"R1": "test"}},
        {"configurable": {"thread_id": "test"}},
        context=services,
    )
    reason = result["reasons"]["R1"]
    assert reason["source"] == "template"
    assert reason["cites"]


def test_changed_requirements_bypass_catalog_cache(monkeypatch, tmp_path):
    def live(job, wanted):
        return {"live": job.title}

    services = replace(fake_services(tmp_path, []), classify_titles=live)
    monkeypatch.setattr(graph, "live_services", lambda model: services)
    monkeypatch.setattr(graph, "RESULTS", tmp_path)
    directory = tmp_path / "titles" / "test" / graph.TITLE_PROMPT_ID
    directory.mkdir(parents=True)
    (directory / f"{J1.job_id}.json").write_text("{}")
    cached = graph.cached_services("test")
    assert cached.classify_titles(J1, []) == {}
    changed = J1.model_copy(update={"title": "Different role"})
    assert cached.classify_titles(changed, []) == {"live": "Different role"}
