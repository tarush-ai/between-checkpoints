# Reproducing the measurements

Run each command in a fresh process. Input paths are local and relative to your current directory. Use a new output directory outside the checkout. Native checkpoints, tensor files and run directories must come from trusted sources. Outputs can include example text, intermediate tensors and absolute paths. Keep them separate from the published code.

## Opening example

```bash
./repro/between-checkpoints.sh
./repro/between-checkpoints.sh --svg ../opening.svg
```

[The data](../data/b14u639.f32) are the original signed FP32 post-gating SwiGLU products for B14U639 on the discovery panel. The file contains 21 rows in W40–W60 order, each with 240 little-endian floats in zero-based site order. The [panel definition](../experiments/after_run/organization/dc17/site/observe17.py) concatenates 64 natural-language positions, 64 lexical substitutions, 32 binding decisions, 32 binding keys, 16 intermediate evidence positions and 32 copying positions. Only one neuron is included. The script checks the 20,160-byte length and SHA-256 `7706c08c53734729b1ec5fcc32680ad92bf455dd0a9b4201980e68d20538d6cd` before decoding.

Following [the original calculation](../experiments/after_run/organization/dc17/site/under17.py), rank is one plus the number of strictly larger absolute responses. Ties share a rank and the lowest index wins. A sign change requires a strictly negative product between consecutive values. All 21 ranks, site-29 activations, winning indices and winning values were checked. The [winner table](../experiments/after_run/organization/dc17/figure-data/winner.csv) is a separate cross-check. The example reads only the FP32 file. It measures recorded responses and does not rerun the model.

## Without the training archive

### Included decisions and timings

Follow the [quick start](../README.md#getting-started). The command `./repro/reduce-measurements.sh . OUT [recurrence|calendar|systems|all]` calls the original [reducers](../experiments/after_run/organization/dc32/site/audit32.py). On a fresh Linux checkout with CPython 3.11.13, PyTorch 2.6.0+cu124 and one H100 NVL, the three outputs agreed with all rows of the linked tables.

* **§9, `recurrence.json` · [endpoint table](../experiments/after_run/organization/dc32/tables/endpoints.csv).** `counts` gives 18 recurrences and six at the same address. The denominators are `n` (27) and `carrier_tested` (22). Blank component fields in [coverage.csv](../artifacts/dolma-transfer/strict-followup/coverage.csv) indicate unavailable tests. The paired decisions cover W29042 and W29052. The separate `raw` intersection cannot recover assessments requiring supplemental tests.
* **§14, `calendar.json` · [calendar table](../experiments/after_run/organization/dc32/tables/calendar.csv).** Keep visits 0, 2, 4, … and the last visit of each overlapping series. A missing date is −1. Of 309 series, 126 changed first passing date, 24 changed loss-and-return status and 75 passed earlier but failed at the last visit (`earlier_only`). In the 96-to-49 visit example, B9H0 still first passed at W500. Thinning missed both B8H5 passes, W8820 and W11200. B6H11 never passed.
* **§25, `systems.json` · [timing table](../experiments/after_run/organization/dc32/tables/systems.csv).** At W5520 and W24960 each arm used one warmup and three measured updates of 196,608 token positions each. `rates` pools tokens per second across ages. `point` is the geometric mean of observed-to-bare throughput ratios within ages. `added` is the mean extra time in milliseconds per update. The intervals describe two ages. These 12 blocks are distinct from the §24 timing trials.

### Public Dolma deletions

The [fixed-address calculation](../experiments/after_run/organization/dc32/site/replicate32.py) in §13 needs one public checkpoint and no private data. From a new checkout with CPython 3.11, Bash, curl and one CUDA GPU, run the following for the historical PyTorch version.

```bash
python3.11 -m venv .venv-deletions
source .venv-deletions/bin/activate
python -m pip install torch==2.3.1
./repro/setup.sh analysis
mkdir -p ../dolma
curl -fL https://huggingface.co/allenai/DataDecide-dolma1_7-60M/resolve/8210cd43e0674b86a27511ea7729f68761e28c1d/model.safetensors -o ../dolma/model.safetensors
./repro/public-deletions.sh ../dolma ../bc-deletions
```

The loader verifies the [checkpoint digest](../experiments/after_run/organization/dc32/site/pins.csv). With each address fixed, the experiment deletes its product at the final position and recomputes downstream layers. It subtracts broken-key deletion cost from intact-key cost on two banks of 256 pairs. Compare `effects.csv` with the Ai2 rows in [retrospective.csv](../experiments/after_run/organization/dc32/tables/retrospective.csv). The primary measure is target log-probability loss in nats. The margin control uses logits. The last column of the reference table comes from a separate implementation.

On the H100 NVL with PyTorch 2.3.1+cu121 all 48 values for intact, broken, interaction and standard error matched exactly. The quickstart's 2.6.0+cu124 environment also reproduced the article rounding, with maximum absolute difference below 7 × 10⁻¹⁷ across those fields. B9U105 and B11U1399 were within 0.00072 nat of zero on both banks. B13U576 gave +0.0227 and +0.0168 nats. This tests the public half only. Repeating the nomination procedure or comparing with Reference requires additional inputs.

### Other public resources

The remaining commands below were not independently run for this release.

**Three endpoints, §7.** Use the scout environment in the README with a 24 GB CUDA GPU. [Model revisions](../data/eval-plan.json), [WikiText revision](../data/wikitext.json) and [protocol](../data/scout-protocol.json) fix the comparison. The DataDecide repository carries a 90M label and has 124,507,152 parameter entries. The scout uses 64 discovery and 64 evaluation articles. Run `model-selection.sh --analyze SCOUT_OUTPUT NEW_OUTPUT` to recompute estimates from saved arrays. [Bounded searches](../experiments/selection/) include the oracle interventions, random controls and matched candidate allocation. That separate study needs its frozen banks, discovery outputs and verifier inputs. Its end-to-end driver is unavailable.

**Public checkpoint diagnostics, §8.** In a separate Python 3.11 environment, install `./repro/setup.sh diagnostics`. Put [Ai2 checkpoint files](https://huggingface.co/allenai/DataDecide-dolma1_7-60M) in `INPUT/<revision>/` using the [commit table](../experiments/dolma/checkpoints.csv). Include model.safetensors, config.json, generation_config.json, tokenizer.json, tokenizer_config.json and special_tokens_map.json. Put the [pinned C4 validation shard](https://huggingface.co/datasets/allenai/c4/blob/1588ec454efa1a09f29cd18ddd04fe05fc8653a2/en/c4-validation.00000-of-00008.json.gz) at `INPUT/c4.gz`.

```bash
./repro/dolma-diagnostics.sh INPUT OUT endpoints
./repro/dolma-diagnostics.sh INPUT SERIES_OUT series
```

The endpoint command checks the main export and W29042, reconstructs the 800-document panel and measures residual geometry and attention sinks. The series command uses every default-seed checkpoint and adds spectra, context, bypass and sink controls. The six extended batches include assay-specific controls and follow-ups. These require additional panels, earlier batch outputs and local lexical resources. The two commands cover the shared measurements only.

**Cross-history assays, §9.** Run `./repro/history-comparison.sh INPUT OUT spike` or substitute `output` for the entropy and token-class assay. Use the diagnostics environment and `patch`. These compare the two endpoint pairs using the original follow-up worker. The [numerical changes](../artifacts/dolma-transfer/strict-followup/numerics.patch) apply only to the staged copy. They preserve the historical median and entropy reductions and the check on the year vocabulary. The two assays are a subset of the recurrence study.

Supply the original batch 1 fresh.npy, a cache/ with panel.npy, holdout.npy, vocab.json and the public models in the manifest's local folders, and reference/ with verified.json, archive/manifest.json and archive/out/Reference/step<k>-unsharded/model.pt. The full manifest and verification records are required even for a subset of dates. Passing `0,8750` as the final argument also compares against the original baseline/{spike,output}<k>.json for the selected assay. [The output control](../artifacts/dolma-transfer/strict-followup/tie_bridge.py) checks the W0 near-tie separately. These inputs are withheld.

## Regenerating Reference, §§9–10

Use a fresh **CPython 3.10.14** environment on Linux x86-64. The recorded H100 NVL has 132 SMs, 95,830 MiB, MIG disabled and a 400 W limit. Use CUDA 12.1, cuDNN 8.9.2, NCCL 2.20.5, PyTorch 2.3.1, Triton 2.3.1 and FlashAttention 2.5.9.post1. Allow NVMe space for the packed stream, all native saves and the replay outputs. [Recorded versions](../experiments/pretraining/reproducibility/evidence/versions.txt) describe the original environment. Package availability and hardware differences can affect bit equality.

Check out [OLMo at 7094aab](https://github.com/allenai/OLMo/tree/7094aab0448096f4994cae881edbd629d6c2f3de) at `INPUT/olmo`. Setup installs from this checkout and package indexes. The stage command checks all 683 source hashes and assembles a run without launching the trainer.

```bash
export CUDA_VISIBLE_DEVICES=0
./repro/setup.sh reference INPUT/olmo
./repro/pretraining.sh INPUT STAGING_CHECK stage
./repro/pretraining.sh INPUT PARITY_RUN parity
./repro/pretraining.sh INPUT RUN Reference
./repro/deterministic-replay.sh RUN SHORT_REPLAY
./repro/pretraining.sh RUN Replay
./repro/pretraining.sh RUN Warm
./repro/pretraining.sh RUN Middle
./repro/pretraining.sh RUN Tail
./repro/pretraining.sh RUN Plain
```

* Supply `INPUT/tokens.bin` as packed little-endian uint16 and `INPUT/order.npy` as 2,788,992 little-endian uint32 sequence indices. To build them from the original shards, substitute `./repro/pretraining.sh INPUT RUN pack` for the Reference command. This requires `INPUT/data/<path>` for every entry of the [ordered manifest](../experiments/pretraining/reproducibility/evidence/manifest.json). Preserve repeated paths. The parity probe reads the first packed batch. Availability of the exact preprocessed shards is not guaranteed.
* The [configuration](../experiments/pretraining/reproducibility/evidence/reference.yaml) uses seed 6198, AdamW and two 48-row microbatches per update. Preserve the 29,032 scheduler horizon and 29,052 executed steps. The full run computes its learning rates. The short replay uses the recorded float64 table. Checks cover the row mask, loss, weights, moments, parameter groups, RNG, cursor and token count. See the [row and boundary checks](../experiments/pretraining/reproducibility/reference_check.py).
* Look for `RUN/out/Reference/complete`, `records.jsonl` and `step<W>-unsharded/`. Full Replay adds summary hooks. Warm, Middle and Tail check ten updates from W285, W15000 and W29042 against Replay. Plain omits the per-step comparison. These runs do not generate the dense production archive.
* **Short qualification** uses the [original staged sources](../experiments/pretraining/program/02-replay/qualification.sha256). `qualify3.sh` stages `bare3.py` as `replay02.py`. After both bare ledgers complete, `observed3.sh` stages `dense3.py` as `observe3.py` without adding a hook. Supply W285, W295, W2500 and the full record log. W2502 is checked against the log. Check altered-input rejection, the final ledger entries and 11 and 3 fixed responses including the anchors. The additional short-replay argument may point to a separate native-save directory.
* **Fixed panel at one save** uses `./repro/fixed-panel.sh INPUT OUT P5`. This needs `checkpoint/{model.pt,config.yaml}`, tokens.bin, inputs.json, design.json, public.json, range-proof.json, the source ranges and tokenizer files in `input/`, and the [verified panel package](../experiments/pretraining/program/production/instrument.py) in `recovered/`. It audits padding, no-op and isolated edits. P3 is a smaller control. These panel inputs are withheld.

## Analyses requiring original inputs

All examples below use paths relative to the repository root. Each input directory is specific to one analysis. Install the analysis environment for the next four commands. A single H100 is recommended. Use trusted PyTorch dictionaries with the original dtypes and indexing.

| Command | Inputs and outputs |
|---|---|
| `./repro/writer-geometry.sh INPUT OUT` | §§15–16. `writers.pt` holds step, boolean eligible [16,1536], FP32 writers [23521,384] in eligible address order and, from W2880 onward, focal2880 [2,384] in B5U1319, B15U1367 order. Optional rng restores the generator at census entry. Without it the random low-cosine sample starts at the initial seed. Exact pair ranks are exhaustive. |
| `./repro/checkpoint-attribution.sh INPUT OUT` | §21. `calendar.pt` holds the paired residuals h and target-minus-foil heads u [dates,120,384], final RMS gain [dates,384], ascending saved dates and a boolean visible vector [29053]. Use the full observed calendar. The grid files compare endpoint and path allocations, including permuted increments, relocated gain and four thresholds. |
| `./repro/compression.sh INPUT OUT state` | §23. `panel.pt` holds boolean eligible [16,1536] and FP32 D [64,23521] and C [32,23521] in eligible order. D contains the lexical rows only. Include basis [48,8] from W0 for the integer, smoothed and projected controls. The state command measures rank preservation. |
| `./repro/compression.sh INPUT OUT series` | For episode preservation, supply eligible.pt, ordered dates.json, one W<k>.pt with D and C per visible state and tile-runs0 through tile-runs4 as described below. Rows of coding.pt follow FP32, 8-bit, 12-bit, smoothed and rank-eight order. |

### Saved study stages

Use the Reference environment and set `CUDA_VISIBLE_DEVICES` to one H100 NVL. The syntax is `./repro/NAME.sh STUDY CASE INPUT OUT`. Each command runs **one stage**, without fetching upstream products. For studies 20–32, choose a key in the relevant `cases.json`. The original case parameters fix the model dates, controls, parent and windows. Earlier stages use descriptive names. Inspect the corresponding `site/` module for exact input fields.

| Sections | Example invocation after `./repro/` | Purpose |
|---|---|---|
| 1–3, 11 | `checkpoint-subsampling.sh dc17 alias INPUT OUT` | Count reversals without crossing gaps. Use mirror and under to inspect intervening ranks. |
| 10–12 | `activation-census.sh dc17 lifetime INPUT OUT` | Apply the first-200-state guard to the original observation chunks. |
| 12 | `activation-census.sh dc25 census-r1/0 INPUT OUT` | Compare phase, save and restart grids on signed episodes. |
| 13 | `functional-interventions.sh dc17 census INPUT OUT` | Fixed-address deletion census, including B7U439. |
| 13 | `functional-interventions.sh dc25 population-r2/0 INPUT OUT` | Population copying test. The matched confirmation stage is verify-r1/0. |
| 13 | `functional-interventions.sh dc32 science-r1/1 INPUT OUT` | Test transfer with three nomination rules. This set of copying positives differs from the 27 mechanism assessments in §9. |
| 4, 13 | `neuron-development.sh dc26 retro-r1/0 INPUT OUT` | Compare first and sustained success across readouts. |
| 14, 18 | `residual-geometry.sh dc28 confirmation-r1/2 INPUT OUT` | Compare layer orientation on the token panel. Use dc28 links-r1/2 for the task contrasts. |
| 18 | `residual-geometry.sh dc29 relax-r1/1 INPUT OUT` | Two-position edits. The repeated measurement is verify-r1/1. |
| 19 | `optimizer-history.sh dc31 early-r1/0 INPUT OUT` | Restore the parent and manipulate optimizer moments. Use lessons-r1/0 for the association experiment. |
| 20 | `gradient-transmission.sh dc10 D001 INPUT OUT` | Direct and Gram estimates. Set age to the zero-based row in forecast.csv. |
| 20 | `gradient-transmission.sh dc14_16 neighbor19680 INPUT OUT` | Attention branches. Fit, split, natural and public-model cases use the dates in policy.py. |
| 20 | `gradient-transmission.sh dc30 explain-r1/0 INPUT OUT` | Compare contemporaneous deletion costs with their changes. |
| 22 | `writer-attribution.sh dc20 velocity-r1/0 INPUT OUT` | Six-interval velocity estimates. Use dc27 fresh-r1/1 for ordered contributions and dc11_13 flex for path ambiguity. |
| 24–25 | `systems-benchmarks.sh dc24 service-r1/0 INPUT OUT` | One bare service arm. The case file also gives paired observer runs. Earlier dc21–23 cases isolate training kernels, scheduling and observer overhead. |
| 25 | `instrument-comparisons.sh dc26 active-r1/0 INPUT OUT` | Replay one group of windows. The full comparison needs all active and quiet windows and prior fits. |

`INPUT/inputs.json` maps the original input names to local files. An example of the file format follows. Replace the placeholders with actual SHA-256 values and include every file required by the stage.

```json
{
  "inputs": {
    "dataset": {"file": "mask.json", "sha256": "<64 hex digits>"},
    "prioradmit": {"file": "admit.pt", "sha256": "<64 hex digits>"}
  }
}
```

* `dataset` contains `availability`, a block-major boolean mask of shape [16,1536]. `priorX` is a tensor product of stage X. `reportX` and `receiptX` are its JSON measurements. The runner checks file digests before dispatch. It writes result.json, run.log and, where applicable, private.pt. The latter is an intermediate for the next stage. The local grant.json records process-specific file descriptors and cannot be reused.
* **Winners.** Supply prioradmit with legal save dates excluding W0 and priorobserve0 through priorobserve25 with dates, site and signed peak [states,23521]. Lifetime also consumes subset. The observe stage needs ordered dates, obs<k> packets, the wire schema, train_ok and reportadmit. Under needs reportmirror, priormirror and the corresponding original packets.
* **Episodes.** For dc25 use prioradmit with visible and restarts, plus runs0 through runs4 in lexical-then-copy order. Each run has six little-endian int32 fields giving flat address, inclusive start and end, sign, omission and censor indicators. Retain short fragments and sort by unit then time. The compression series uses the same layout.
* **Weights.** Use weights<k> for contiguous FP32 bytes and layout<k> for ordered JSON rows of name, dtype, shape and byte count. Preserve all 50,304 physical vocabulary rows. The dc32 comparison uses W2480, W6220, W12460, W21240 and W29052 and the public files named by the literal digest keys in [pins.csv](../experiments/after_run/organization/dc32/site/pins.csv). Supply SHA-256 even when the key is a Git blob ID. Some historical .csv files, including this one, are JSON lines.
* **Native replay.** Add top-level run (path to the staged run), dates (ordered, starting at the parent) and meta (native_sha256, labels digest and any binding and obs digests). Supply the W5000 bootstrap, records keyed by step including 5000, snap<k> bytes and state<k> metadata with layout, tier and optimizer state. Where required, add wire and observation for the first transition, earlier tensors and the panel products. The [restorer](../experiments/after_run/organization/dc26/site/historical.py) verifies the starting state. Direct I/O cases need Linux O_DIRECT support. Scoring cases tied to specific receipt hashes require the original receipts.

### Scope of the source release

The earlier analysis code in `wave`, `census`, `development`, `neurons` and parts of `organization` was assembled from functions sharing a worker namespace. These files document the calculations and are not all standalone imports. For the 56-assessment code the original import order uses `assessment56`, `bench56` and `pretraining/program/production/panel`. Historical job dispatch, remote persistence, held-out examples and intermediate archives are excluded. The study commands do not recreate those dependencies. The dense collection campaign, several early analyses including the full matched-swap and local-update studies, and the original storage service cannot be rerun end to end from this checkout.

The historical trajectory identifier in contract.py, observe01.py and state04.py and the panel identifiers in joint03.py and rq52_s4.py are serialized comparison keys. Changing them would invalidate the original checks. Keep the matching versions of the replay scripts together.
