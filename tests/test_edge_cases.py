import numpy as np
import pytest

from avow import Control, Frame, Interval, Stream, Submission, Verdict, burned_area_scene
from avow.decide import ConfidenceSequence, DrawRecord
from avow.draw import Estimator


def test_budget_caps_a_partial_batch():
    scene = burned_area_scene(side=8, seed=0)
    s = Stream(scene.frame, lambda u: float(scene.reference[u]), 0.05, batch=8)
    d = s.submit(Submission(answer=float(scene.agent.sum()), value_stop=False, max_reads=3))
    assert s.reads <= 3 and d.reason in ("budget", "decided")


def test_value_outside_its_box_stops_exactly():
    frame = Frame(np.zeros(4), np.ones(4))
    s = Stream(frame, lambda u: 1.0 + 5e-10, 0.05)
    d = s.submit(Submission(answer=4.0, value_stop=False))
    assert d.reason == "box violation" and d.verdict == Verdict.UNKNOWN


def test_lazy_total_excludes_point_units():
    frame = Frame(np.array([5.0, 0.0, 0.0]), np.array([5.0, 1.0, 1.0]))
    q_values = np.array([5.0, 0.5, 0.5])
    est = Estimator(frame, 0.05)
    est.commit(Control.lazy(lambda u: float(q_values[u]), frame.lo, frame.hi, reported_total=6.0, margin=0.0), [], [])
    assert est.c_rem == pytest.approx(1.0)


def test_interval_is_empty_when_every_candidate_is_rejected():
    seq = ConfidenceSequence(0.05)
    rec = DrawRecord(z=1.0, z_lo=0.0, z_hi=1.0, lam=1.0, shift=0.0, grid_z=np.array([1.0, 1.0]),
                     grid_rate=np.array([0.5, 0.5]), grid_shift=np.zeros(2))
    for _ in range(200):
        seq.add(rec)
    assert seq.interval(Interval(0.0, 0.5)) is None


def test_read_batch_needs_a_submission():
    scene = burned_area_scene(side=4, seed=0)
    with pytest.raises(RuntimeError):
        Stream(scene.frame, lambda u: float(scene.reference[u]), 0.05).read_batch()


def test_stored_value_stop_needs_no_read():
    scene = burned_area_scene(side=16, coarsening=0.3, seed=0)
    s = Stream(scene.frame, lambda u: float(scene.reference[u]), 0.05)
    first = s.submit(Submission(answer=float(scene.reference.sum()) * 1.105))
    if first.verdict == Verdict.VALUE:
        again = s.submit(Submission(answer=float(scene.reference.sum()) * 1.105))
        assert again.verdict == Verdict.VALUE and again.reads == first.reads
        assert again.answer == pytest.approx(again.value)


def test_synthetic_scene_validates_its_size():
    with pytest.raises(ValueError):
        burned_area_scene(side=1)
