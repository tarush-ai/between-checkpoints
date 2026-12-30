# Between Checkpoints

[Tarush Gupta](https://www.tarush.ai/) · [Article](https://www.tarush.ai/between-checkpoints/) · [Reproduction guide](repro/README.md) · [MIT license](LICENSE)

What can we learn about a language model by observing every optimizer update? At updates 40 and 60, the same input elicited the largest absolute response of neuron B14U639. At update 46, that input ranked 218th. The [observed winners](experiments/after_run/organization/dc17/figure-data/winner.csv) alone cannot tell us where an input ranked once it stopped winning.

This repository accompanies the 60M study. It includes the training and replay code, observers, interventions, numerical controls and selected measurements. **The approximately 2 TB experimental archive is not distributed here.** The [guide](repro/README.md) identifies the inputs and scope of each command.

## Experiment

I reconstructed the DataDecide Dolma 1.7 60M training recipe and trained a deterministic trajectory called **Reference**. Reference and the historical Ai2 model agree at initialization. Their subsequent histories differ. The comparisons ask separately whether a function recurs and whether it recurs at the same address.

The model has 16 blocks, residual width 384, 12 heads per block and 1,536 SwiGLU neurons per block. Each of 29,052 updates consumes 96 sequences of 2,048 tokens. At initialization and after each update, a fixed panel measures 240 sites per neuron. A separate record covers the changing training batch and optimizer transition. The study saved weights every 20 updates, full state every 240, and the final state.

`Wk` denotes the weights **after** update `k`. Its training-batch forward and backward fields belong to `W(k−1)`. Its fixed-panel measurements belong to `Wk`. Addresses are zero-based. For example, B14U639 means unit 639 of block 14. Discovery analyses use 23,521 eligible units and 25,265 states in 101 contiguous spans. Gaps are censored.

## Getting started

### Follow one neuron through 20 updates

From the repository root, run the opening experiment with Bash and Python 3. The [included measurements](data/b14u639.f32) contain all 240 signed responses of B14U639 at each of 21 states. No model download is needed.

```bash
./repro/between-checkpoints.sh
```

| Update | Site 29 activation | Absolute rank | Winning site |
|---:|---:|---:|---:|
| 40 | −0.00977 | 1 | 29 |
| 46 | −0.00092 | 218 | 211 |
| 47 | +0.00455 | 33 | 223 |
| 60 | +0.07419 | 1 | 29 |

The two checkpoints show a sign reversal. The full table shows how far site 29 fell before changing sign. Add `--svg ../opening.svg` to plot both trajectories. The script uses CUDA when available through PyTorch and otherwise needs only the Python standard library. The CUDA path was tested.

### Recompute three summaries

Use Linux, Bash, one visible NVIDIA GPU and CPython 3.11 with `venv` and `ensurepip`. Start from the repository root and choose a new output directory. Installing CUDA PyTorch requires a multi-gigabyte download.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0
./repro/setup.sh analysis
./repro/reduce-measurements.sh . ../bc-summaries
```

The three JSON files reproduce the following results from included decisions, visit histories and timings. They do not rerun the underlying assays or benchmarks.

* [§9](experiments/after_run/organization/dc32/tables/endpoints.csv) · 18 of 27 mechanisms recurred. Six of the 22 assessments with a component test passed at a previously identified address.
* [§14](experiments/after_run/organization/dc32/tables/calendar.csv) · Thinning changed the first passing date in 126 of 309 series and the visibility of a loss and return in 24. In the full histories, 75 passed earlier and failed at the last visit.
* [§25](experiments/after_run/organization/dc32/tables/systems.csv) · Local default, strict Reference and optimized Reference retained 71.90%, 72.02% and 67.61% of throughput, respectively.

### Run a public-model intervention

[Download the pinned Ai2 endpoint and run the §13 deletion experiment](repro/README.md#public-dolma-deletions). Use the quickstart environment for agreement at article precision or PyTorch 2.3.1 for the exact comparison described in the guide. This performs fresh forward passes and interventions at three fixed addresses on two sets of 256 list pairs.

### Other experiments

For §7, use a separate Python 3.11 environment. The explicit `--fetch` option permits downloading the pinned public models and WikiText. Omit it to use a populated cache offline.

```bash
./repro/setup.sh scout
mkdir -p ../bc-hf
./repro/model-selection.sh ../bc-hf ../bc-scout --fetch
```

Strict training, replay and native instrumentation target a single **H100 NVL** with local NVMe, CPython 3.10.14, PyTorch 2.3.1, CUDA 12.1 and FlashAttention 2.5.9.post1. See [setup, commands and input formats](repro/README.md) before staging a run. No launcher provisions compute.

## From the article to the code

The [after-run studies](experiments/after_run/) include the original analysis scripts and numerical controls. The directories under [organization](experiments/after_run/organization/) preserve the study boundaries. In the table, `dc17/under17` means `experiments/after_run/organization/dc17/site/under17.py`. Identical shared modules use relative links. Numbered filenames also occur in imports, case definitions and saved intermediate names.

| Article | Measurement | Implementation |
|---|---|---|
| I · §§1–6 | Winner displacement, thresholds, activation versus use | [Opening example](scripts/between_checkpoints.py), [Winner histories](experiments/after_run/organization/dc17/site/observe17.py), [ranks](experiments/after_run/organization/dc17/site/under17.py), [onset](experiments/after_run/organization/dc17/site/lifetime17.py), [readouts](experiments/after_run/organization/dc26/site/score26.py) |
| II · §7 | Model comparison, matched search and known-site controls | [Endpoint scout](scripts/endpoint_scout.py), [estimates](scripts/analyze_scout.py), [bounded searches](experiments/selection/) |
| §8 | Mechanistic diagnostics on public Dolma checkpoints | [56 assessments](experiments/dolma/assessments.csv), [decoder and batches 1–6](experiments/dolma/), [source papers](experiments/dolma/sources.csv) |
| §9 | Numerical determinism and cross-history recurrence | [Backward isolation](experiments/pretraining/parity/isolate.py), [trainer](experiments/pretraining/strict/train_strict.py), [transfer assays](artifacts/dolma-transfer/), [independent reductions](experiments/after_run/organization/dc32/site/audit32.py) |
| §10 | Fixed examples, training activations, gradients and state | [Panel](experiments/pretraining/program/production/instrument.py), [training taps](experiments/pretraining/program/production/native.py), [record layout](experiments/pretraining/program/production/v3.py), [replay](experiments/pretraining/program/02-replay/) |
| III · §11 | Census, sign reversals and intervening winners | [dc17](experiments/after_run/organization/dc17/site/) · observe, lifetime, alias, mirror, under |
| §12 | Signed screens, episodes, endpoint survival and schedule phase | [Episode selection](experiments/after_run/census/episodes.py), [calendar and eligibility](experiments/after_run/organization/dc25/site/census25.py), [independent checks](experiments/after_run/development/verify.py) |
| §13 | Deletion, downstream receivers, copying and transfer | [Public deletions](repro/public-deletions.sh), [B7U439](experiments/after_run/organization/dc17/site/census17.py), [receivers](experiments/after_run/organization/receivers/science/), [population and controls](experiments/after_run/organization/dc25/site/), [development](experiments/after_run/organization/dc26/retrospective/), [transfer](experiments/after_run/organization/dc32/site/replicate32.py) |
| §14 | Diagnostic histories, transient carriers and readout dependence | [56 assessments](experiments/after_run/assessment56/), [task margins](experiments/after_run/organization/dc28/site/text28.py), [alternate readout](experiments/after_run/organization/dc28/site/alternate28.py) |
| IV · §§15–16 | Massive coordinates and opposed writers B5U1319 and B15U1367 | [Geometry](experiments/after_run/organization/measures.py), [weights, clean forwards and comparisons](experiments/after_run/organization/ab01/) |
| §§17–18 | RMS-matched edits, sign changes, reader orientation and capacity | [Matched interventions](experiments/after_run/organization/d01/), [transition](experiments/after_run/organization/waves/science/movie.py), [population](experiments/after_run/organization/population/p1/), [panel](experiments/after_run/organization/dc28/site/panel28.py), [two-record edits and capacity](experiments/after_run/organization/dc29/site/) |
| V · §19 | Local updates, state-matched branches and artificial associations | [Update decomposition](experiments/after_run/organization/population/p3/), [joint control](experiments/after_run/organization/population/repairs/joint.py), [moments and implants](experiments/after_run/organization/dc31/site/) |
| §20 | Gram calculation, attention derivatives and finite deletion costs | [Direct comparison](experiments/after_run/organization/dc10/site/population10.py), [pathways and model controls](experiments/after_run/organization/dc14_16/site/), [Gram checks](experiments/after_run/organization/dc30/site/focus30.py), [cost versus change](experiments/after_run/organization/dc30/site/bridge30.py) |
| VI · §21 | Activation versus readout credit, path order and RMS gain | [Calendar decomposition](experiments/after_run/organization/credit/calendar.py), [path witness](experiments/after_run/organization/dc27/site/uses27.py) |
| §22 | Writer velocity, ordered sums, compression and ambiguity | [Six intervals](experiments/after_run/organization/dc20/site/), [twelve intervals and codecs](experiments/after_run/organization/dc27/site/), [indistinguishable chains](experiments/after_run/organization/dc11_13/site/flex11.py), [numerical controls](experiments/after_run/organization/dc_v1/records/tests/) |
| VII · §23 | Roster and episode preservation | [Quantization and projection](experiments/after_run/development/mcells.py), [precision and events](experiments/after_run/development/precision.py) |
| §§24–25 | Observation overhead, numerical fidelity, trainer variants, read service and interpretability instruments | [Observer kernels](experiments/after_run/organization/dc_v1/capture/), [optimizer and rotary kernels](experiments/after_run/organization/dc22/site/), [queues and overlap](experiments/after_run/organization/dc23/site/), [paired service](experiments/after_run/organization/dc24/site/), [instrument comparison](experiments/after_run/organization/dc26/site/instruments26.py) |
| VIII | Discussion | Synthesis of the preceding experiments |

## Data availability

* **Included measurements** support the opening example and the three reductions above. The [scout estimates](data/scout-results.json) and study-level tables also expose selected effects, controls and negative results.
* **Public inputs** were used to rerun the three fixed-address deletions on Ai2 Dolma 60M. The three-model scout and the public Dolma decoder and measurement series have separate commands. The extended searches and six diagnostic batches have additional input requirements.
* **Regeneration** requires the exact upstream source, token shards and numerical environment. The repository contains checksums, configuration and learning rates. It does not include training text or weights.
* **Archive-dependent findings** include the dense census, functional edits, optimizer counterfactuals and original timing trials. Matching the training trajectory alone does not recover the original panels, eligibility splits, activation history or timing conditions. Some campaigns are available as source and aggregate results only.

**Verification scope.** The opening example, three reductions and public deletion experiment were run from clean checkouts on an H100 NVL. The remaining implementations are available for inspection and further reproduction. They were not independently executed for this release.

## Citation

```bibtex
@misc{gupta2026between,
  author = {Gupta, Tarush},
  title = {Between Checkpoints},
  year = {2026},
  url = {https://www.tarush.ai/between-checkpoints/},
  note = {Code: https://github.com/tarush-ai/between-checkpoints}
}
```

Original code is released under the [MIT License](LICENSE). See [third-party notices](THIRD_PARTY.md) for external sources and attribution.
