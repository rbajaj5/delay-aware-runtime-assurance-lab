# Exploratory extension, after inspecting the primary tables

The 32-hit feature looked unexpectedly helpful relative to the exact hit
feature on the held-out XOR mixture. Check a new batch of 64 width-2 seeds
per task, with two fresh development batches (60000, 61000) and three fresh
test batches (70000, 71000, 72000). Keep the development tasks, ridge,
schedules and architecture unchanged. Each range starts at the stated seed.
Test:
1. no hit feature (motion only);
2. exact angle probability;
3. deterministic 32-hit variance penalty on the probe fit;
4. independent 32-hit binomial frequencies;
5. explicit 32 ratios of normals and count positive hits;
6. no-change forecast.

The deterministic penalty adds the conditional input variances to the
unstandardized ridge Gram, plus their contribution to feature scaling. It
does not reproduce a particular noisy fit or add noise to the scoring rows.
Refit each forecast on new development data. Report paired whole-seed MAE
differences on new tests without selecting a winner or revising the primary
test. The mixture distribution itself is now known. No causal interpretation.
