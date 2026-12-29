# How to reproduce Beyond pairs

Run from this directory in the full lab checkout. Python 3.12, NumPy 2.4.2, PyTorch 2.12.0.dev20260408+cu128 on an NVIDIA GeForce RTX 5070 Ti Laptop GPU. Float64 simulation, independent seeded CPU noise tapes shared by arms. CUDA handles dynamics, forecasts, controls, spatial reductions and scoring, not just rendering. Host code aggregates summaries and fits empirical quantiles. No remote accelerator or flight telemetry.

```sh
python scale.py --device cuda --check
python groups.py --device cuda --check
python transfer.py --device cuda --check
python reductions.py
python commands.py
python clips.py
```

The first three commands compare against retained NPZs to absolute and relative tolerance 1e-7. Omit --check to regenerate those archives, CSVs and settings in order. Timing metadata can vary. The last three commands regenerate the grouping witnesses, controlled-language fixtures and close-ups. Run with assertions enabled. The optional CPU backend for the first three sweeps is not the reported accelerator run. [Pair configuration](settings.json) · [Groups](groups.json) · [Transfer](transfer.json)

## Shared dynamics

This extends [swarm.py](../swarm_rta/swarm.py), **intact inputs and alternating links only**. N slots at pitch 2 m on a ring of circumference 2N m. Relative tangential displacement x and velocity v obey

```
v' = 0.96 v + 0.1 (applied + disturbance)
x' = x + 0.1 v'
flux_i = k_i (x_(i+1) - x_i),  k_even = 3.5, k_odd = 0.3
nominal_i = clip(flux_i - flux_(i-1) - 1.8 x_i - 1.6 v_i, -6, 6)
```

All neighbors are periodic. Initial x and v are Gaussian at scales .05 and .08. Noise is .30 times standard normal plus an opposite-sign gust on two slots, moving one slot per two ticks from tick 25 through 56. Its amplitude is 2.5 plus the sigmoid of the initial standard normal for slot zero. The forcing multiplier scales the entire disturbance, not the initial conditions. A fixed local gust acts on a shrinking fraction of the fleet as N grows. Comparisons across N are not estimates of a pure fleet-size effect.

Each run lasts 112 ticks of 0.1 s. The current-state alarm evaluates the nominal proposal from measured x,v. The queue alarm first advances through the lag pending commands, with no future wind. Each predicts one candidate step and then adds 0.5 s of velocity to predicted displacement. All arms use the same backup law, clip(-6 x_tail - 4 v_tail, -6, 6), from the queue endpoint. An alarm latches backup for ten submissions including this one, refreshed on every alarm. The backup cannot skip the FIFO. Backup time is the fraction of fleet decisions **submitting** backup, not flight delay or throughput.

Blocks carry the predicted tail state rather than replaying all pending commands in the alarm. If F is the unforced state matrix, G the input map, z the old forecast, e the observed minus predicted one-step state, u the new submission and d the lag, the updated endpoint is

```
z_next = F z + G u + F^d e
```

This follows by composing the linear steps with the already fixed inputs. It uses the innovation only after execution. It is not a general nonlinear-model identity. The plant still executes the FIFO. The full and compressed arms are evolved separately. Maximum absolute discrepancies in predicted x, predicted v, actual x, submitted control, and alarm score are recorded in that order. Scale first compares six metrics for two arms, four delays and 256 seeds each with the retained 24-drone parent results.

## Decisions and scoring

Two sweeps share the same 768 scenarios: N = 256, 2048, 16384; forcing 1, 2; delays 0, 2, 4, 8 ticks; seeds 92001 through 92032. Between-arm comparisons use identical inputs. Repeating seeds and observing adjacent ticks do **not** create independent samples. The settings and limits are illustrative, not registered safety requirements.

- For projected displacements y, check signed pitch 2 + (y_(i+r-1) - y_i)/(r-1) at each starting slot. Alarm below 1.25 m for r=2; in the second sweep also below 1.70 m for r=3,4,8. This fixed-slot rule can warn on predicted order reversal. A block sends its minimum pitch minus the applicable threshold, minimized over starts and sizes. The fleet takes the minimum again. Block width 32; one successor across a border for the pair guard and seven for the group guard. In the ablations, omit across-border tuples, or in the first sweep use each block's mean pitch instead of its minimum.
- Independently sort **actual** arc positions modulo circumference including the seam, even if agents pass. Score a pair breach for minimum chord below 1 m or crowding if some r = 3,4,8 drones span strictly less than 1.60(r-1) m of arc. The shortest containing arc for any r-subset can be chosen to start at a drone and end at its (r-1)th successor: taking the first r points from that start never lengthens the arc. Thus a circular sliding window suffices. We checked exhaustive subsets on 18 small configurations, plus explicit block-boundary and wraparound cases. No all-tuples or all-pairs distance array is needed at scale.
- Run flags include the initial state; tick counts use the 112 post-step observations. An overlapping group event counts once per tick. No claim about intersample minima. Group-only means crowding in a run with **no** pair breach. The CSV extra_alarms column refers to alarms not explained by the pair criterion alone on that arm's forecast. For transfer policies it can also include missing-data fallback.
- The controller uses O(N) work for a fixed set of sizes plus one local overlap per block. The independent evaluator sorts the positions, then scans fixed-size windows. The original lab already sorted for pair scoring. The savings are localized feedback instead of dense matrix products, a constant-size predictor per slot and 512 logical reports instead of 16,384 slot minima. These counts exclude boundary exchange, broadcast, local storage, genuine FIFO storage and transport overhead. Not a network benchmark. A tuple names a group; a linked list alone cannot remove combinatorial search. The circular order is what makes this reduction possible.

NPZ per-seed axes are size, forcing, delay, arm, seed. Error arrays omit arm and append the five discrepancies. Pair-only results are cross-checked against the group sweep's pair-only control. Movie close-ups use the first nominal pair rescue (92003) and first double-forcing group-only violation for blocks (92002), both at lag four. The renderer slows and pauses simulation time. The upper/lower replay charts show global minima, not just the highlighted slots. The local coordinate follows nominal slot order, verified for these two clips. The ring overview depicts per-block minimum actual slot gaps, not an altitude plot.

## Regrouping and transfer

[reductions.py](reductions.py) enumerates adjacent application paths for [Vishnikin and Okhotin, Example 3](https://arxiv.org/pdf/2505.14559#page=5). Separately, replay the 16,384-drone block controller with both forcing levels, lag four. Split the ordered 512 block margins into 128 disjoint quartets. Fold each left or right with the minimum or repeated binary average, then take the fleet minimum over quartets. A flip is a difference in the sign test below zero; never feed that alternative action back. With binary averages the weights are (1,1,2,4)/8 versus (4,2,1,1)/8. A sum and count fixes weighting but a correct mean still need not preserve an extreme. The first sweep's block-average controller is a different, closed-loop ablation.

[transfer.py](transfer.py) uses 256 slots and source seeds 94001-94032. For each age 1 through 8, pool each block's margin at time t minus its margin at t + age across times, blocks, both forcing levels, delays 2/4/8 and seeds. Fit separate tables to pair-only and mixed group-guard runs. Take the empirical 99th percentile, floor at zero, then take the running maximum over ages. These fitted deductions have no guaranteed coverage under shift. This is small-table statistical transfer, not neural retraining.

On 16,384 slots with unseen seeds 96001-96032 and the same six forcing-delay combinations, block zero's summary is withheld at zero-based ticks 26-33 and 46-53, inclusive. Neighbor overlap and local execution still work. This is a report outage targeting a gust region, not a process crash, permanent loss, or deletion of an agent. The intact arms have no outage. Other arms ignore the missing value, reuse it, subtract the frozen pair or group deduction from the last observed value, or always alarm. Each then takes the minimum with visible reports. The hidden report is used only for auditing the alarm after the policy chooses. Missed and extra alarms compare against full information on that policy's own trajectory; alarm_diff and backup_diff compare with the independently evolved intact queue trajectory. The outage NPZ axes are forcing, delay, arm, seed; -1 in missed/unneeded means not applicable. Results include unsuccessful trials.

## Film

Use the [lab's renderer dependencies and local Kokoro assets](../coding_agent_claims/README.md#rebuild-the-video) including Segoe UI and Consolas. The script imports existing sibling helpers; no coding-agent simulation is changed. CPU speech synthesis and FFmpeg encoding are distinct from GPU simulation.

```sh
python movie.py --voice PATH_TO_KOKORO_ASSETS
python movie.py --preview
python movie.py --render
ffmpeg -v error -xerror -i beyond-pairs.mp4 -f null -
```

Final render and mux: 52.52 s locally excluding speech generation and simulation. H.264 1920 x 1080 at 24 fps, 5,215 frames, English AAC narration and 30 caption cues.
