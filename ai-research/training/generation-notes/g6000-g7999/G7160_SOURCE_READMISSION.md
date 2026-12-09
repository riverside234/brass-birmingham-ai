# Re-admitting source-generation-006890 to the history pool (g7160)

The user's request of 2026-12-01, with the run at committed g7160: put `source-generation-006890` back in the history
pool when training continues, with the pool still capped at 16. The g7119 restart had removed it, because the learner
restarted from its weights (`ai-research/training/generation-notes/g6000-g7999/G7119_RESTART.md`). By g7160 the learner has trained 41 iterations away from it.

On the lab its weights are the g4970 run's population file
`artifacts/step5/joint7-v11-2-g4970-rail025-soft8-beta0.02/population/weights-d6e42ff4…-aux-04bdc0fddc288914.pt`.
That is also the file in its rating record (`ratings.agents['source-generation-006890'].checkpoint`, sha256
`2dff7fc6…`), and the member is built from that record.

## What changes

The call is `scripts/continue-rust-g6190.py --expected-generation 7160 --readmit-g6890`. It runs once, before the
trainer starts, in `brass_ai.recovery.pool_readmission.prepare`:

1. **Probe probabilities** (`store_values`). The source's probabilities on the committed distinctness probe are
   computed with one checkpoint load and one forward pass (GPU when available). They are stored beside the members'.
   Chunks still stored from its membership before g7119 are kept, so only the newer chunks are computed.
2. **Admission** (`pool_distinctness.readmit`, contract `self-play-pool-readmission/1.0.0`).
   - The source joins with no health, distinctness or strength gate, since this is the user's choice.
   - It starts at the PFSP prior (S 5, C 10).
   - It is built the way the strength route builds a member: the import record is kept, so its pool generation is −80,
     as before g7119.
   - The pool is full at 16, so the unchanged eviction rule first removes one member. The PL top 3 and the two newest
     members are protected. Among the shortlist (rates within .05 of the highest eligible rate), the member nearest
     another on the probe leaves.
   - Unchanged: the pool config, every other member's rate, the health window, the admission threshold and its clock.
     The event is `kind: readmission`, `route: user`.
3. **State.**
   - `state.json` gets the new pool and a record in `pool_readmissions`: the receipt, the committed checkpoint and the
     backup.
   - The weights are copied into this run's population (`retention.update_population`), as at any admission's commit.
   - The old state is kept as `state-before-readmission-g7160.json`.

## Resume binding

The committed g7160 checkpoint still binds the old pool's digest (`training.quality_pool_digest`). Until the next
commit binds the new pool, `resume.prepare_opponent_pool` checks the pool through `pool_readmission.replayed`:

- the record on the committed checkpoint must turn the bound digest into the state's;
- the readmission is replayed from the backup, the stored probe values and the same PL report;
- the replay must reproduce the receipt and the digest.

After the g7161 commit the record is history only.

## Expected outcome at g7160 (from the g7160 export)

- In the latest PL fit (slot g7150) the source is 4th of 64, at 224.9 points, just outside the top-3 protection.
  The protected members are g6530 (own), source g6630 and g6930 (own). The newest members are g7145 and g7155.
- The eviction shortlist is g5780, g7005, g6070, g7115, g7075, g6625, g7125 and g7135, with rates .519 to .563. The
  probe values decide which one leaves; they live only on the lab, so the console line names the member.
- Being the newest member, the source cannot be evicted until two later admissions and 20 iterations have passed, and
  its decayed comparisons reach 15.

## Cost

- Preparation: one checkpoint load and a forward pass over about 2,000 probe positions (seconds on the GPU), one
  hash and one copy of the weights file into this run's population, and a second copy of `state.json` (about 11 MB).
- Training: nothing per iteration. The pool still holds 16 members, so the number of history seats is unchanged. Only
  the PFSP shares change: the source starts at the prior, and one shortlisted member leaves.

## Tests

`tests/Recovery/test_g7160_readmission.py` covers:

- admission at the prior, with the rule keeping the capacity and the protections holding;
- probabilities computed once;
- refusals;
- the import record (generation −80);
- a single preparation, and the resume replay with tampered and missing records.
