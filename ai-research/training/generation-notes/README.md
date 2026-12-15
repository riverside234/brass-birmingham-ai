# Training notes by generation

Find continuation commands, changes, and run reviews by the generation named in
each note. For plans that cover several generations, see the [training index](../README.md).

- [g12000 to g13999](#g12000-to-g13999)
- [g8000 to g9999](#g8000-to-g9999)
- [g6000 to g7999](#g6000-to-g7999)
- [g3000 to g5999](#g3000-to-g5999)
- [g0000 to g2999](#g0000-to-g2999)

## g12000 to g13999

| Generation | Note |
| --- | --- |
| g12002 | [The pool refresh and the cleanup stop growing with the run](g12000-g13999/G12002_BOUNDED_HISTORY.md) |
| g12002 | [The teacher's turn checks overlap its search](g12000-g13999/G12002_TEACHER_TURN_OVERLAP.md) |
| g12457 | [Ordinary games skip the trainer's second pass, and the teacher keeps pace](g12000-g13999/G12457_COLLECTION_PACE.md) |

## g8000 to g9999

| Generation | Note |
| --- | --- |
| g9966, g10336 | [The adaptive teacher beta steps .05 per iteration, then rho .95](g8000-g9999/G9966_TEACHER_BETA_ETA.md) |
| g9680 | [The PL rating keeps 80 checkpoints and plays 192 games per slot](g8000-g9999/G9680_PL_CHECKPOINTS_80.md) |
| g9403 | [PPO entropy weight .0005 and soft head weight 4.5](g8000-g9999/G9403_ENTROPY_AND_SOFT_WEIGHT.md) |
| g9385 | [Root-distinct leaf waves in the CPU teacher](g8000-g9999/G9385_TEACHER_WAVES.md) |
| g9114 | [The nanobind "leaked" message at the trainer's exit](g8000-g9999/G9114_EXIT_THAW.md) |
| g8994 | [Top-3 readmission, PPO entropy weight .00064, and a GPU memory cap](g8000-g9999/G8994_POOL_READMIT_ENTROPY_GPU_CAP.md) |
| g8564 | [PPG clip 3.0 and PPO entropy weight .0008](g8000-g9999/G8564_PPG_CLIP_AND_ENTROPY.md) |
| g8136 | [Restart from generation-007570 again](g8000-g9999/G8136_RESTART.md) |
| g8031 | [Restart from generation-007570](g8000-g9999/G8031_RESTART.md) |

## g6000 to g7999

| Generation | Note |
| --- | --- |
| g7979 | [PPG beta floor .1875](g6000-g7999/G7979_PPG_FLOOR_THREE_SIXTEENTHS.md) |
| g7972 | [G7765 confirmed; the rows' release off the critical path and a quieter full pass](g6000-g7999/G7972_DEFERRED_RELEASE_AND_QUIET_GC.md) |
| g7770 | [PPG beta floor .125 and PPG clip 2.4](g6000-g7999/G7770_PPG_FLOOR_AND_CLIP.md) |
| g7765 | [The PPO dataset cycle, teacher tables on the wrong node, and a census that could see neither](g6000-g7999/G7765_GC_CYCLE_AND_TEACHER_NODES.md) |
| g7536 | [The real GC cycle, a run-local cleanup, the publisher's per-game work, and process-age drift](g6000-g7999/G7536_CLEANUP_PUBLICATION_AND_AGE.md) |
| g7272 | [No teacher cotton tables](g6000-g7999/G7272_TEACHER_COTTON_OFF.md) |
| g7258 | [Cycle-free sealed games, the full GC pass, and teacher label sealing](g6000-g7999/G7258_GC_CYCLES_AND_TEACHER_SEAL.md) |
| g7160 | [Re-admitting source-generation-006890 to the history pool (g7160)](g6000-g7999/G7160_SOURCE_READMISSION.md) |
| g7119 | [Restart from source-generation-006890](g6000-g7999/G7119_RESTART.md) |
| g7010 | [PPG beta floor back to .25](g6000-g7999/G7010_PPG_FLOOR_QUARTER.md) |
| g6969 | [GPU memory rollback and pinned row staging](g6000-g7999/G6969_MEMORY_ROLLBACK_AND_PINNED_STAGING.md) |
| g6806 | [PPG beta floor back to .125](g6000-g7999/G6806_PPG_FLOOR_EIGHTH.md) |
| g6690 | [History-pool cap back to 24](g6000-g7999/G6690_POOL_CAP_24.md) |
| g6670 | [Search head cut, PL window, PPG floor .25, PPG clip 3.0](g6000-g7999/G6670_SEARCH_HEAD_CUT_AND_PL_WINDOW.md) |
| g6547 | [G6547 soft weight 4 and soft held-out before PPO](g6000-g7999/G6547_SOFT_WEIGHT_AND_HELDOUT.md) |
| g6547 | [Value-phase steps, GPU memory, trainer exit and publication decode](g6000-g7999/G6547_VALUE_MEMORY_AND_EXIT.md) |
| g6430 | [History-pool review, v4 out, 18 members, PL top-3 protection](g6000-g7999/G6430_POOL_TRIM.md) |
| g6370 | [G6370 history-pool admission: self-play distinctness, PL strength, no IL member](g6000-g7999/G6370_POOL_DISTINCTNESS.md) |
| g6230 | [G6230 soft-head revision](g6000-g7999/G6230_SOFT_HEAD_REVISION.md) |
| g6190 | [G6190 restart](g6000-g7999/G6190_RESTART.md) |
| g6120 | [Search step, PPO, PPG buffer and data hashing speed](g6000-g7999/G6120_STEP_AND_PPO_SPEED.md) |

## g3000 to g5999

| Generation | Note |
| --- | --- |
| g5781 | [Leaf decision building and value-phase speed](g3000-g5999/G5781_LEAF_AND_VALUE_SPEED.md) |
| g5685 | [G5685 clip revision](g3000-g5999/G5685_CLIP_REVISION.md) |
| g5685 | [IL replay dataset unlinked](g3000-g5999/G5685_IL_REPLAY_UNLINKED.md) |
| g5466 | [G5466 auxiliary revision and iteration speed](g3000-g5999/G5466_AUXILIARY_REVISION.md) |
| g5402 | [G5402 optimizer revision](g3000-g5999/G5402_OPTIMIZER_REVISION.md) |
| g4770 | [Rail-end heads back (PPG only), actual PPO-game targets, search pool sampled from 8 iterations](g3000-g5999/G4770_ERA_HEAD_REVISION.md) |
| g4551 | [Standard PPO self-play tables, 54 teacher tables, 176 teacher rows, no search head at w = 0](g3000-g5999/G4551_TABLE_REVISION.md) |
| g4475 | [Search-value head paused, 160 teacher rows per PPO step, after-PPO soft check, faster local AI](g3000-g5999/G4475_TEACHER_TRAINING.md) |
| g4288 | [Teacher tables share one worker process and one copy of the network](g3000-g5999/G4288_TEACHER_GROUP.md) |
| g4138 | [G4138 teacher search revision: 48 tables, short search 128 at C_scale .6](g3000-g5999/G4138_TEACHER_SEARCH.md) |
| g3658 | [Iteration speed (replay load and sampling, the unmeasured commit, the value phase)](g3000-g5999/G3658_ITERATION_SPEED.md) |
| g3528 | [Cotton retiming, Rail-end heads removed, soft policy weight 12](g3000-g5999/G3528_CONTINUATION.md) |
| g3471 | [Expanded search rows, era-head λ targets, soft weight 6, cotton timing, self-play VP by table type](g3000-g5999/G3471_SEARCH_ROWS.md) |
| g3423 | [G3423 search auxiliary: search-teacher tables train the ownership and local-VP heads](g3000-g5999/G3423_SEARCH_AUXILIARY.md) |
| g3423 | [G3423 soft policy S1: a soft head trained on the long-search labels](g3000-g5999/G3423_SOFT_POLICY_S1.md) |
| g3318 | [G3318 ownership stop: a held-out CE early stop for the era heads](g3000-g5999/G3318_OWNERSHIP_CE_STOP.md) |
| g3270 | [Teacher build steps 2 and 3, and a 32-game search-value hold-out](g3000-g5999/G3270_TEACHER_STEPS_2_3.md) |
| g3170 | [Publisher decode, pre-issued shared leases, PL rating every 20 iterations](g3000-g5999/G3170_PUBLISHER_LEASES_RATING.md) |
| g3140 | [G3140 value-phase revision: build steps 1, 5, 6, 7 and 8](g3000-g5999/G3140_VALUE_REVISION.md) |

## g0000 to g2999

| Generation | Note |
| --- | --- |
| g1491 | [Long+short teacher labels, 48 tables, one PPO epoch, visit-count exploration](g0000-g2999/G1491_TEACHER_REVISION.md) |
| g1490 | [G1490 restart: long-search labels, 32 tables, one-iteration beta](g0000-g2999/G1490_RESTART.md) |
| g1330 | [G1327–g1330 DOMiNO review](g0000-g2999/SELFPLAY_G1330_REVIEW.md) |
| g1324 | [G1324 fork-action mixture revision](g0000-g2999/TRAINING_G1324_REVISION.md) |
| g1322 | [G1322 reward and exploration revision](g0000-g2999/TRAINING_G1322_REVISION.md) |
| g1320 | [G1320 insolvency reduction and PPG cache refresh](g0000-g2999/TRAINING_G1320_REVISION.md) |
| g1307 | [Teacher bonus-state crash, collection waits, PPO LR floor](g0000-g2999/G1307_TEACHER_BONUS_FIX_AND_LR_FLOOR.md) |
| g1294 | [G1294 review and training revision](g0000-g2999/G1294_REVIEW_AND_TRAINING_REVISION.md) |
| g1290 | [Restart from g1290 in a new run folder](g0000-g2999/G1290_BRANCH_RESTART.md) |
| g1290 | [Fresh neutral self-play from g1290](g0000-g2999/NEUTRAL_SELFPLAY_G1290_RESTART.md) |
| g1190 | [Second g1190 restart: insolvency charge kept, 256 teacher rows](g0000-g2999/G1190_RESTART_2.md) |
| g1190 | [G1190 restart: placement 0.1, a fresh search head, Stage A/B 50](g0000-g2999/G1190_RESTART.md) |
| g1120 | [G1120 openings and PPG continuation](g0000-g2999/TRAINING_G1120_REVISION.md) |
| g1050 | [G1050 PPG continuation](g0000-g2999/TRAINING_G1050_REVISION.md) |
| g950 | [G950 review and PPG continuation](g0000-g2999/TRAINING_G950_REVIEW.md) |
| g850 | [Training revision from g850](g0000-g2999/TRAINING_G850_REVISION.md) |
| g540 | [Self-play debug: g540 continuation](g0000-g2999/SELFPLAY_G540_DEBUG.md) |
| g503 | [G503 follow-up: decoupled opening PPO and PPG re-enable](g0000-g2999/SELFPLAY_G503_OPENING_PPO.md) |
| g503 | [G503 self-play review and continuation — 22 October 2026](g0000-g2999/SELFPLAY_G503_REVIEW.md) |
| g470 | [Bounded throughput review and controller continuation](g0000-g2999/SELFPLAY_G470_THROUGHPUT.md) |
| g412 | [G412 PPO input-cost regression](g0000-g2999/SELFPLAY_G412_PPO_REVIEW.md) |
| g410 | [Self-play g410 review and group entropy hotfix](g0000-g2999/SELFPLAY_G410_REVIEW.md) |
| g320 | [G320 review and fixed entropy floors](g0000-g2999/SELFPLAY_G320_REVIEW.md) |
| g270 | [Generation 270 review and panel/PFSP revision](g0000-g2999/SELFPLAY_G270_REVIEW.md) |
| g210 | [Self-play g210 review and queued branch continuations](g0000-g2999/SELFPLAY_G210_REVIEW.md) |
| g185 | [Joint7 generation 185 review](g0000-g2999/SELFPLAY_G185_REVIEW.md) |
| g110 | [Joint7 generation 110 review and continuation repair](g0000-g2999/SELFPLAY_G110_REVIEW.md) |
| g85 | [Self-play generation 85: review and fixes](g0000-g2999/SELFPLAY_G85_REVIEW.md) |
| g55 | [Self-play generation 55: review and fixes](g0000-g2999/SELFPLAY_G55_REVIEW.md) |

