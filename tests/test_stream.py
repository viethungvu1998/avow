import numpy as np
import pytest

import avow
from avow import Control, Question, Stream, Submission, Tolerance, Verdict, burned_area_scene


def _stream(scene, **kw):
    return Stream(scene.frame, lambda u: float(scene.reference[u]), 0.05, **kw)


def test_coarse_answer_is_refuted_and_corrected_answer_certified():
    scene = burned_area_scene(side=12, coarsening=0.6, seed=1)
    s = _stream(scene)
    first = s.submit(Submission(answer=float(scene.agent.sum()), value_stop=False))
    assert first.verdict == Verdict.REFUTED
    second = s.submit(Submission(answer=float(scene.reference.sum()), value_stop=False))
    assert second.verdict == Verdict.CERTIFIED
    assert second.reads >= first.reads           # the same stream, never restarted


def test_census_decides_exactly():
    scene = burned_area_scene(side=4, seed=2)
    s = _stream(scene, batch=16)
    d = s.submit(Submission(answer=float(scene.reference.sum()) * 1.105, value_stop=False))
    assert s.census or d.reason == "decided"
    if s.census:
        assert d.reason == "census"


def test_value_stop_returns_a_certified_value():
    scene = burned_area_scene(side=16, coarsening=0.3, seed=0)
    s = _stream(scene)
    d = s.submit(Submission(answer=float(scene.reference.sum()) * 1.105))
    assert d.verdict in (Verdict.VALUE, Verdict.CERTIFIED, Verdict.REFUTED)
    if d.verdict == Verdict.VALUE:
        assert abs(d.value - scene.reference.sum()) <= d.half_width


def test_box_violation_stops_the_stream():
    scene = burned_area_scene(side=6, seed=3)
    s = Stream(scene.frame, lambda u: 2.0, 0.05)
    d = s.submit(Submission(answer=0.3))
    assert d.verdict == Verdict.UNKNOWN and d.reason == "box violation" and s.stopped


def test_witness_points_to_a_disagreeing_tile():
    scene = burned_area_scene(side=12, coarsening=0.6, seed=1)
    s = _stream(scene)
    assert s.submit(Submission(answer=float(scene.agent.sum()), value_stop=False)).verdict == Verdict.REFUTED
    w = s.witness(lambda u: float(scene.agent[u]), scene.frame.hi)
    assert w is not None and scene.reference[w] > scene.agent[w]


def test_control_does_not_change_the_decision_rule():
    scene = burned_area_scene(side=12, coarsening=0.6, seed=4)
    s = _stream(scene)
    s.commit(Control.known(scene.overview, scene.frame.in_frame))
    assert s.submit(Submission(answer=float(scene.agent.sum()), value_stop=False)).verdict == Verdict.REFUTED


def test_question_registers_keys_with_decreasing_risk():
    scene = burned_area_scene(side=4, seed=0)
    q = Question(0.05)
    a = q.stream("k1", scene.frame, lambda u: float(scene.reference[u]))
    b = q.stream("k2", scene.frame, lambda u: float(scene.reference[u]))
    assert q.stream("k1", scene.frame, lambda u: 0.0) is a
    assert b.sequence.delta == pytest.approx(a.sequence.delta / 4)


def test_beacon_sampling_is_reproducible():
    scene = burned_area_scene(side=10, seed=5)
    runs = [_stream(scene, beacon=avow.Beacon("b")) for _ in range(2)]
    for s in runs:
        s.submit(Submission(answer=float(scene.agent.sum()), max_reads=24))
    assert runs[0].read_units == runs[1].read_units


def test_coverage_of_the_confidence_sequence():
    """At delta = 0.2, the true total leaves C_t at some look in at most about a fifth of seeded streams."""
    misses, n = 0, 40
    for seed in range(n):
        scene = burned_area_scene(side=8, coarsening=0.3, seed=seed)
        truth = float(scene.reference.sum())
        s = Stream(scene.frame, lambda u: float(scene.reference[u]), 0.2, beacon=avow.Beacon(f"s{seed}"))
        s.submit(Submission(answer=truth, tolerance=Tolerance(rel=0.0), value_stop=False, max_reads=0))
        missed = False
        while not s.census:
            s.read_batch()
            iv = s.interval()
            if iv is None or not iv.lo - 1e-12 <= truth <= iv.hi + 1e-12:
                missed = True
                break
        misses += missed
    assert misses <= 0.2 * n
