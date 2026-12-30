# Queue feedback pilot: design before the fresh run

Exploratory follow-up, not a preregistration. Freeze the two existing fitted
tables. Use 61001-61512 only to check reproduction. Evaluate seeds
71001-72024 (1,024), paired across arms within each condition. Do not
select a winner or retune the gate on these results.

- Primary: completed jobs per 48 ticks during usual and reversed outages.
  Compare the online CP/AMP switch with fixed CP, fixed AMP and oldest
  first. Equal-weight usual/reversed is a scenario summary, not a claim
  about how often reversals occur. Report conditions separately.
- Stress: duration independent of type; change after the third FIFO job
  at each workspace (both directions); missing probes and perfect reports.
  Fixed order keeps each job's actual duration identical across policies.
- The online selector starts with CP. Compare both models' squared errors
  on each previously held owner's next observed busy/free label, from
  routine reports or one chosen live check. Compute forecasts before
  seeing those labels. Use outcomes only from earlier ticks. Discount
  old totals by 0.8 per tick. At effective count >= 2, switch if the
  challenger has a mean error advantage > 0.02. Otherwise retain selection.
  Include a control that routes to oldest-first instead of AMP on that
  same warning. The selector never releases a reservation.
- Mechanism: compare the models' choices off-policy on identical queues
  visited by oldest first. Separately perturb CP by shrinking only the
  type contrast to 25%, removing it, or compressing all scores monotonically.
  Compare with uncorrected AMP. Audit check success, wait, violations,
  switching frequency and whether the hypotheses survive reversals.
- Paired schedule bootstrap, 4,000 draws. Fixed training runs and mask,
  no adjustment for multiple comparisons. Safety endpoint: conflicting
  grants, also check occupied workspace-ticks with multiple writers.
