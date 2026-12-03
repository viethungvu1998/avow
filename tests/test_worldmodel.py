import numpy as np

from avow import Control, Stream, Submission, Verdict, WorldModel, burned_area_scene, plan_share
from avow.worldmodel import fit_ridge_cv


def test_ridge_cv_recovers_a_linear_signal():
    rng = np.random.default_rng(0)
    z = rng.standard_normal((200, 3))
    y = z @ np.array([1.0, -2.0, 0.5]) + 0.01 * rng.standard_normal(200)
    head = fit_ridge_cv(z, y, np.repeat(np.arange(10), 20))
    assert np.allclose(head.coef[:3], [1.0, -2.0, 0.5], atol=0.05)


def test_world_model_learns_a_correction_of_the_overview():
    mem_scene = burned_area_scene(side=16, seed=10)
    model = WorldModel(min_rows=50)
    for u in range(mem_scene.frame.size):
        model.memory.add(mem_scene.states[u], [1.0], mem_scene.overview[u], mem_scene.reference[u], f"g{u % 7}")
    assert model.fit()
    scene = burned_area_scene(side=16, seed=11)
    c = model.controls(scene.states, [1.0], scene.overview, scene.frame.lo, scene.frame.hi)
    err_first = np.abs(c.first - scene.reference).mean()
    err_overview = np.abs(scene.overview - scene.reference).mean()
    assert err_first <= err_overview + 1e-12


def test_nested_stream_stays_valid():
    scene = burned_area_scene(side=12, coarsening=0.6, seed=12)
    s = Stream(scene.frame, lambda u: float(scene.reference[u]), 0.05, nested=True)
    s.commit(Control.known(scene.overview, scene.frame.in_frame), second=np.clip(scene.overview * 2, 0, scene.frame.hi))
    assert s.submit(Submission(answer=float(scene.agent.sum()), value_stop=False)).verdict == Verdict.REFUTED


def test_planning_keeps_uniform_when_spreads_are_equal():
    n = 100
    lo, hi = np.zeros(n), np.full(n, 0.01)
    chi, bounds = plan_share(np.full(n, 0.001), lo, hi, lo, hi, distance=0.05, delta=0.05)
    assert chi == 0.0 and set(bounds) == {0.0, 0.25, 0.5}
