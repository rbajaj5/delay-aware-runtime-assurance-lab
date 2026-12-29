# Beyond pairs: 16,384 simulated drones

**Can a swarm compress its reports without changing its decisions?** On a ring, yes for the two monitors tested here. A minimum from each block of 32 preserved every alarm. That includes alarms from a controller that still missed crowding. A separate experiment let reports go missing, not aircraft: an apparently successful transfer rule turned out to behave exactly like always calling for backup during an outage.

[![Beyond pairs: 16,384 simulated drones. Play the narrated film.](beyond-pairs.png)](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/case_studies/swarm_scale/beyond-pairs.mp4)

[Watch or save the narrated MP4 (3:37)](https://raw.githubusercontent.com/rbajaj5/delay-aware-runtime-assurance-lab/main/case_studies/swarm_scale/beyond-pairs.mp4) | [Captions](beyond-pairs.srt) | [Method and reproduction](METHODS.md) | [Earlier 24-drone study](../swarm_rta/README.md)

**00:28** Matched drones in motion · **01:03** Groups across boundaries · **01:24** Two grammatical reductions · **01:47** GPU regrouping audit · **02:17** Crowding replay · **02:45** Report outages and transfer

## What did knowing the queue buy?

One correction waits behind four others. A current-state monitor asks what the correction would do now. The queue monitor forecasts what it will do after those four commands. Both use the same delayed backup mechanism. Below: 16,384 point masses, 0.4 s command delay, nominal forcing, pair guard only.

| Monitor | Runs below 1 m / 32 | Time issuing backup |
|---|---:|---:|
| Current-state alarm | 15 | 49.3% |
| Queue replay | 0 | 73.4% |
| Queue endpoint + block minimum | 0 | 73.4% |
| Queue endpoint + block average | 32 | 0.0% |

In the film, slots 15126 and 15127 finish 0.859 m apart in the upper replay and 1.854 m apart below. The lower monitor first requested backup six ticks earlier. The graph measures the closest pair **anywhere**, not necessarily those two. This is the first matched rescue in seed order, not a random draw. [All pair results](summary.csv) · [Per-run data](episodes.npz)

## A group is not just a pair

We added a second guard that checks groups of **3, 4 and 8** as well as pairs. On the ring, if any short arc contains eight drones it must contain eight consecutive drones in circular order. So we need not list every eight-element subset. Each block reads seven positions across the boundary and sends its worst margin. The fleet still models every drone.

Across **86,016 decisions in each sweep**, block minima and full queue replay agreed on every alarm and backup decision. Omitting the seven-position overlap in the group test changed 183 alarms and 282 backup decisions. Matching a monitor is not the same as preventing every failure:

| Group guard, 16,384 drones, 2x forcing | Pair breach / 32 | Crowding / 32 | Crowding with no pair breach / 32 |
|---|---:|---:|---:|
| Queue-aware blocks, 0.4 s | 0 | 19 | 19 |
| Queue-aware blocks, 0.8 s | 23 | 32 | 9 |

At 3.1 s on seed 92002, three drones fit in **3.154 m**, under the illustrative 3.2 m threshold. The closest pair was still 1.289 m apart. Adding the group guard did **not** reduce the 19 crowded runs relative to queue-aware pair control at this setting. [Group results](groups.csv) · [Per-run data](groups.npz) · [Close-ups](clips.npz)

## Why the order of reduction matters

Maxim Vishnikin and Alexander Okhotin's [*Categorial grammars with unique category assignment*, Example 3](https://arxiv.org/pdf/2505.14559#page=5) inspired an engineering test. Kanazawa's bound *k* is on the number of categories per symbol, not the number of participants in a group. Even with one category per symbol, different sequences of legal reductions can produce different categories. The film computes both derivations. The paper's broader result concerns **encoding** context-free languages, not swarm safety.

We then held the drone states, queue and report order fixed and changed only the parentheses. For successive two-input averages, block margins +0.061, +0.103, +0.135 and -0.153 m produced **-0.022 m** from the left (alarm) versus **+0.054 m** from the right (no alarm). The last input gets half the weight. This is not a count-weighted mean. Minimum preserves the same warning either way.

| Replay, 0.4 s | Fleet ticks | Alarm flips: repeated two-input average | Alarm flips: minimum |
|---|---:|---:|---:|
| Nominal forcing | 3,584 | 10 | 0 |
| Double forcing | 3,584 | 656 | 0 |

These are **alternative decisions on the same frames**, not 666 new flights or crashes. The grammar inspired the question; associativity explains the result for minima. [Tuple reductions and audit](reductions.py) · [Unrounded witnesses](reductions.json)

## Companion test: a valid sentence can still be the wrong command

Using the [Neural Hanzi landing scenario](https://github.com/rbajaj5/neural-hanzi/tree/afa59772cd851772002bedffd99f5c9b4a0d2948/examples/drone_fleet), we wrote [15 controlled strings](commands.csv) in Mandarin, Japanese and Korean. The pending tuple is **(D01, reserve, P1)**. Switch the verb to release, D01 to D03, or pad P1 to P3. All nine substitutions still parse but fail the tuple check. Three exact matches pass. Three omitted actors request clarification rather than guessing the owner.

[The tiny parser](commands.py) uses the paper's adjacent application rules with hand-assigned categories, not an LLM. Spaces mark test tokens. The Korean noun includes an explanatory Hanja gloss. These are unit tests by construction, not a fluency, name-reading, politeness, translation or speech benchmark. An implicit actor can be natural in conversation but is insufficient for this protocol. This companion test is separate from the film and does not drive the physics.

## When one worker goes silent

We learned a table of margin losses by report age on 256-drone rings and froze it. On new 16,384-drone runs one block stopped sending its summary for two eight-tick windows near the gust. Its drones kept moving and stayed in the score. We measured decisions against the complete alarm on **each policy's own state**. A missed alarm is not necessarily a physical breach.

| Policy for the missing report | Missed alarms | Extra alarms | Backup ticks, whole run set |
|---|---:|---:|---:|
| Ignore it | 2,003 | 0 | 15,801 |
| Use last value | 1,073 | 168 | 15,790 |
| Transfer from pair margins | 0 | 1,147 | 16,648 |
| Transfer from group margins | 15 | 1,088 | 16,612 |
| Always call for backup during silence | 0 | 1,147 | 16,648 |

Per policy: 3,072 missing ticks in 21,504 total ticks, across 192 matched scenarios. **The pair-trained rule raised an alarm on every missing tick.** It did not beat a simple fallback. The group-trained rule traded 59 fewer extra alarms for 15 misses. All five policies and the intact queue monitor had the **same** 29 pair-breach and 54 crowding scenarios, including overlaps. The 10-tick backup latch can outlast an entire outage. [Transfer results](transfer.csv) · [Per-run data](transfer.npz) · [Fitted values](transfer.json)

**Scope:** synthetic one-dimensional ring, sampled conditions, intact local sensing and ordered commands. No claim of 3D flight validation, measured network savings, a real-time deadline, or transfer to arbitrary swarms. Parallel CUDA batches are not physical agents running on different computers. The next useful test is longer and spatially varied outages with independent local fallbacks.
