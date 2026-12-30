# Check the numbers offline

Run `./envdraft report` from the repository root. It uses the Python
standard library and the CSVs here. You can check the arithmetic on any machine.
To generate new measurements on a Mac, use the [live benchmark](../bench/README.md).

## Live Pi tasks

[live.csv](live.csv) contains nine attempts at the [three live tasks](../bench/README.md#three-live-tasks) using EnvDraft. Each row is
one task. The three rounds restart the server and rotate the task order.
`rep` and `order` count from zero. The report numbers rounds from one.

```text
net tokens = sum(tokens) - sum(requests)
decode tok/s = 1000 * net tokens / sum(decode_ms)
```

Prefill produces the first token of every assistant reply. We subtract one
per request and pool the remaining tokens and decode time. Prefill, tool
execution and waiting are outside that interval. A cycle is one verification
step. `verify_rows` counts rows processed and `switched` counts steps where
the router selected an extra candidate source.

Six of nine runs passed the functional tests. Including all runs gives
37,050 tokens in 105.244997 seconds, or **352.04 tok/s**. The three failed
`single` runs account for 76.5% of the tokens. Pooling just the six passes
gives **268.92 tok/s**.

[rebuild.csv](rebuild.csv) records a later rebuild with the same weights.
Round one reached 358.84 tok/s. The other two rounds timed out on `single`.
Timeouts have blank timings and invalidate the round. The report gives
no pooled score for an incomplete run.

## Cold replays

[replay.csv](replay.csv) pairs stock Splash with EnvDraft v131 on four
recorded Pi requests. The two configurations ran in reverse order on the
second repetition. The original schedule also tested two other builds, so
the retained slots are 0 and 3. Replays never executed the generated calls.

`same_as_stock` compares the tool names, streamed text and arguments, output
length and stop reason within a repetition. The report compares throughput
only if both pairs match. `matches_recorded` separately compares each replay
with the historical call. For `extract-2` the two builds agreed with each
other and both differed from the historical call. Neither flag measures
functional correctness. The CSVs omit prompts, completions and hashes, so
the output comparisons rely on the flags recorded during the experiment.

For each arm, divide total `net_n` by total decode seconds. Each step
contributes one target token, so `net_n = accepted + cycles`. The report
shows seconds and steps per run, with accepted and proposed tokens summed
over both runs.

## Verification width and step timings

In [width.csv](width.csv), each row pairs two ways of checking the same
draft at a fixed prefix. `position` is the first deliberately wrong guess,
with 0 for an unmodified draft. We measure the first 16 rows and the single
32-row pass across all 16 pairs. Only six pairs ran a second block. For
those, subtract the first block's time from the split total to estimate
the extra cost. The break-even probability is
`(39.11 - 24.86) / 25.19 ≈ 56.6%`. The experiment controlled where errors
occurred, so it cannot estimate that probability in live traffic.

[turn19.csv](turn19.csv) covers reply 19 of `single` in an earlier v105
development run. Steps 5–17 committed 416 of the reply's 518 tokens.
Step 18 also verified 32 rows but committed just two. Step timings exclude
the gaps between steps. The report uses them only for the local rates.

## Pre-release integration checks

The full experimental patch and the smaller release patch each ran for
one round. Both used the v131 settings on the same 128 GB M3 Max
with Pi 1.11.0 and Node 24.24.0. Colima ran each task in a container
limited to one CPU and 2 GiB. Builds and dependency installation were
running concurrently. These checks test the setup under load. They cannot
isolate the effect of changing patches.

- [full.csv](full.csv) includes the timeout on `single`.
- [slim.csv](slim.csv) uses the patch with unrelated experimental paths
  removed. The three tasks completed at 288.32 tok/s. Two passed the tests.

Both runs reproduced the original token counts and verification step
counts on `extract` and `exit`. Neither contributes to the headline rate.

## Three-round retest of the release patch

[release.csv](release.csv) records a fresh run of the [three live
tasks](../bench/README.md#three-live-tasks) with the smaller patch on
the same M3 Max. Six of nine attempts passed. The first and third rounds
reached 292.19 and 276.51 tok/s. In both, Pi finished `single` but failed
its tests. In the second round `single` timed out. The run has no pooled
score and fell short of the original three-round result.

Pi took different paths across the two complete rounds. For example,
`single` produced 15,598 net tokens in round one and 8,604 in round three.
Use the paired replays above to compare identical edits.

## Fresh clone of v1.0.0

The [paired edit](../bench/REPLAY.md#fresh-clone-of-v100) checks the two
engines on one identical request. A separate run of `./envdraft benchmark`
allowed the coding agent to choose its own actions. The first round reached
294.93 tok/s. The single-configuration task timed out in rounds two and three.
Six of nine attempts passed. [These nine records](reader.csv) are separate
from the historical CSVs distributed with the tagged release. No three-round
rate can be computed for this run.
