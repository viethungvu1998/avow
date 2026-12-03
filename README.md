# AVOW

Code for *World-Model-Assisted Auditing of Remote Sensing Agents with Anytime-Valid Guarantees*.

AVOW (Anytime-Valid Oversight with World models) audits a numerical answer that an agent reports from an Earth
observation workflow, such as a burned area, against a reference workflow the user confirms. It binds the answer to the
agent's checked code, and decides identical code without reading data. Otherwise it draws native tiles without
replacement, runs the reference on them and keeps one anytime-valid betting confidence sequence for the reference
total. Every submission on the same template is judged on that sequence, so resubmissions add no risk. A world model
learned from earlier audits supplies a control and a sampling law that cut reads; validity holds whatever it predicts.

## Scope

This release holds the method's statistical core and its interfaces:

- binding (graph check, template rules, answer flags and the zero-read verdict);
- the committed draw with a beacon, the uniform or defensive law, and known or lazily paired controls;
- the shared confidence sequence with its verdicts, value stop, read-on value and witness tile;
- the nested world model with its planning heuristic.

The caller supplies the program-to-stage-vector compiler, the unit reader that runs the reference program on a
tile, and the beacon values. The release does not include Earth Engine execution, an LLM proposer (`RuleParser` is
a deterministic stand-in), ratio and histogram-bracket templates, the stage-hybrid step of the witness, the
world model's gap head, or persistent registries. `Beacon("...")` with a fixed string gives reproducible draws for
simulation; in deployment each batch takes a value published after its commitment.

## Install

```bash
uv sync
uv run pytest -q
```

## Data

The package ships no data. It works on unit values: a reader function returns the reference program's value on one
unit (one storage tile), and each unit has a box `[lo, hi]` that holds its value before it is read, such as
`[0, w_u]` for the burned area share of a tile with area share `w_u`.

- **Synthetic data.** `avow.burned_area_scene(side=16, event_share=0.25, coarsening=0.3, seed=0)` generates a
  seeded burn scar on a grid of tiles, with the reference values, a coarsened agent's values, an overview control
  and per-tile states.
- **Public imagery.** To audit on real data, download Sentinel-2 Level-2A surface reflectance yourself, for example
  from the Copernicus Data Space Ecosystem (https://dataspace.copernicus.eu) or the AWS Open Data registry of
  Sentinel-2 Cloud-Optimized GeoTIFFs (https://registry.opendata.aws/sentinel-2-l2a-cogs/). Copernicus Sentinel data
  are free and open under the Legal Notice on the use of Copernicus Sentinel Data; cite Drusch et al., *Sentinel-2:
  ESA's Optical High-Resolution Mission for GMES Operational Services*, Remote Sensing of Environment 120 (2012).
  Put the scenes under `data/sentinel2/<MGRS tile>/<date>/` and write a reader that runs your reference program on
  one storage tile and returns its value.

## Use

```python
import avow

scene = avow.burned_area_scene(coarsening=0.6, seed=0)
stream = avow.Stream(scene.frame, lambda u: float(scene.reference[u]), delta=0.05, key="evros:nbr:10m")

# The agent's coarse answer, judged at a 10% tolerance.
decision = stream.submit(avow.Submission(answer=float(scene.agent.sum()), tolerance=avow.Tolerance(rel=0.10)))
print(decision.verdict, decision.reads, "of", scene.frame.size, "tiles")

# A corrected resubmission is judged on the same sequence, at no new risk.
print(stream.submit(avow.Submission(answer=float(scene.reference.sum()))).verdict)
```

A world model's nested control enters at a commitment:

```python
model = avow.WorldModel()          # fill model.memory from earlier audits, then model.fit()
controls = model.controls(scene.states, action=[1.0], overview=scene.overview, lo=scene.frame.lo, hi=scene.frame.hi)
stream = avow.Stream(scene.frame, lambda u: float(scene.reference[u]), delta=0.05, nested=True)
stream.commit(avow.Control.known(controls.first, scene.frame.in_frame), second=controls.second)
```

## Layout

```
avow/
  model/              domain types (Sec. 3)
    frame.py          units, boxes and the frame
    tolerance.py      acceptable set, execution margins, value-stop half-width, risk schedule delta_k
    verdict.py        verdicts and decisions
  bind/               Bind, component C1 (Sec. 4.1)
    graph.py          normalized expression graphs and the graph check (rule T0)
    binding.py        checked parse with retries, Regime-1 template canon(Q), answer flags, zero-read verdict
  decide/             Decide, component C3, and the witness, component C4 (Sec. 4.3, 4.6)
    capital.py        plug-in and fixed-grid betting capitals (eq. capital)
    sequence.py       the never-restarted confidence sequence and its interval (eq. cs)
    rules.py          certify, refute, census and the empty-sequence stop
    witness.py        witness of non-equivalence
  draw/               Draw, component C2 (Sec. 4.2)
    beacon.py         public randomness per committed batch (rule T3)
    law.py            defensive law and successive sampling without replacement
    control.py        known controls and lazy pairing
    estimate.py       the per-draw estimate of the total (eq. wor), its range and the bet inputs
  worldmodel/         the rewrite-conditioned world model (Sec. 4.8)
    ridge.py          features and ridge heads with grouped cross-validation
    model.py          episodic memory, nested overview control, spread head
    planning.py       predicted read bound and the defensive-share planning heuristic
  stream.py           the audit loop of Alg. 1 and the question's stream registry
  synthetic.py        seeded synthetic burned-area scene
tests/                unit tests and an end-to-end audit on a toy scene
```

## License

MIT. See [LICENSE](LICENSE).
