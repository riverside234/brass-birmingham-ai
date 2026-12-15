# Known test failures: the 111 on unmodified HEAD (2026-11-14)

This is the record of the 111 failures that were seen both before and after the CPU-preparation performance work. They fail identically on unmodified HEAD with the same messages, so none of them is caused by a change under review. **Do not analyse them again.** They are all gone from the tree now.

## Status

- **Found:** 2026-11-14, running 23 test modules that touch the teacher, PPG and resume code (266 tests: 4 failures, 107 errors, 1 skipped). The full 748-test run showed the same modules and nothing else.
- **Deleted:** 2026-11-15, at the user's request. 47 methods and 7 emptied classes were removed from 21 modules, and `test_selfplay_major_resume.py` and `test_training_revision_g1307.py` were deleted whole. A check on 2026-11-17 found none of the 111 test names still in `tests/`. 76 of the 111 entries (all of `test_selfplay_major_resume` and `test_training_revision_g1307`) went with their deleted files; the other 35 were removed method by method.
- **Do not restore** the deleted tests, even when rolling code back (user, 2026-11-15 and g2682). Restoring a test file that goes with restored code is fine, as long as these methods stay deleted.
- **A failure today is new.** If a test fails now, check it before calling it pre-existing. The exception is a failure that matches one of the causes below and names a module listed here, which would mean a deleted test came back.

## Causes

| Cause | Failures | What it means |
|---|---|---|
| Old source transition not reviewed | 83 | A test replays an old source-to-source transition (`ValueError: This self-play source transition has not been reviewed`). The reviewed-source list does not cover the old exports' sources. |
| Missing old results export | 15 | The test reads an old `results/joint7-v11-2-g…` export (g1307, g1340, g320 era) that is not in the results repository. |
| Old backend rollback manifest | 2 | `Backend rollback manifest changed`: the manifest the test checks no longer matches current source. |
| Old key, attribute or module | 7 | The test expects a key, attribute or helper module that no longer exists (`provenance`, `contract`, `teacher_phase`, `target_cache_misses`, `TeacherPhase.config`, `test_native_transfer`). |
| Assertion on an old contract or message | 4 | The assertion names an old message or old values (for example "teacher on-mode remains gated", `reference_games`). |
| **Total** | **111** | |

## The failures

Format: `module.Class.test` (number of errors when a test failed more than once). The message is the last error line from the baseline log.

### Old source transition not reviewed

- `test_b025.Resume.test_exact_adoption_and_reviewed_self_toggle` — `ValueError: This self-play source transition has not been reviewed`
- `test_b025.Resume.test_helper_is_readonly_idempotent_generation_hash_and_adoption_bound` — `ValueError: This self-play source transition has not been reviewed`
- `test_gae_floor.Floor.test_exported_signature_review_rejects_unrelated_changes_and_retry` — `ValueError: This self-play source transition has not been reviewed`
- `test_gae_floor.Floor.test_helper_retry_stale_generation_and_missing_checkpoint` — `ValueError: This self-play source transition has not been reviewed`
- `test_local_scoring_resume.Adoption.test_diagnostics_fix_resumes_already_adopted_source_without_config_reset` — `ValueError: This self-play source transition has not been reviewed`
- `test_local_scoring_resume.Adoption.test_g560_review_route_helper_and_mode_only_changes` — `ValueError: This self-play source transition has not been reviewed`
- `test_local_scoring_resume.Adoption.test_source_commit_after_completed_adoption_and_publication_crash_is_restart_safe` — `ValueError: This self-play source transition has not been reviewed`
- `test_ppg_disabled.DisabledEight.test_config_helper_is_locked_idempotent_and_never_edits_run` — `ValueError: This self-play source transition has not been reviewed`
- `test_ppg_throughput.Throughput.test_g580_reviewed_config_helper_is_narrow_and_leaves_run_untouched` — `ValueError: This self-play source transition has not been reviewed`
- `test_selfplay_major_resume.SelfplayMajorResumeTests.test_all_active_presets_require_exact_settings_and_reviewed_source` ×71 — `ValueError: This self-play source transition has not been reviewed`
- `test_selfplay_major_resume.SelfplayMajorResumeTests.test_committed_weights_optimizer_rng_population_and_progress_survive` — `ValueError: This self-play source transition has not been reviewed`
- `test_throughput_g470.Throughput.test_reviewed_g470_helper_preserves_state_and_rejects_other_edits` — `ValueError: This self-play source transition has not been reviewed`
- `test_selfplay_major_resume.SelfplayMajorResumeTests.test_prior_partial_iteration_and_teacher_labels_cannot_be_reused` — `AssertionError: "Uncommitted iteration" does not match "This self-play source transition has not been reviewed"`

### Missing old results export

- `test_diagnostics_cleanup.CurrentContinuation.test_actual_g1340_export_accepts_same_helper_without_rewriting_run` — `FileNotFoundError: [Errno 2] No such file or directory: 'C:\\Program Files (x86)\\Steam\\steamapps\\common\\Brass Birmingham\\results\\joint`
- `test_diagnostics_cleanup.CurrentContinuation.test_direct_performance_only_review_preserves_calibration_and_exact_config` — `FileNotFoundError: [Errno 2] No such file or directory: 'C:\\Program Files (x86)\\Steam\\steamapps\\common\\Brass Birmingham\\results\\joint`
- `test_entropy95_revision.Entropy95.test_g320_floors_and_long_term_freeze_without_rebaselining` — `FileNotFoundError: [Errno 2] No such file or directory: 'C:\\Program Files (x86)\\Steam\\steamapps\\common\\Brass Birmingham\\results\\joint`
- `test_entropy95_revision.Entropy95.test_policy_and_collection_identity_change_and_old_temperatures_rejected` — `FileNotFoundError: [Errno 2] No such file or directory: 'C:\\Program Files (x86)\\Steam\\steamapps\\common\\Brass Birmingham\\results\\joint`
- `test_entropy95_revision.Entropy95.test_restart_controller_decision_is_identical_and_health_still_blocks` — `FileNotFoundError: [Errno 2] No such file or directory: 'C:\\Program Files (x86)\\Steam\\steamapps\\common\\Brass Birmingham\\results\\joint`
- `test_entropy95_revision.Entropy95.test_reviewed_resume_needs_explicit_approval_and_no_other_recipe_edits` — `FileNotFoundError: [Errno 2] No such file or directory: 'C:\\Program Files (x86)\\Steam\\steamapps\\common\\Brass Birmingham\\results\\joint`
- `test_entropy95_revision.Entropy95.test_signed_legacy_recipe_and_only_three_blocks_change` — `FileNotFoundError: [Errno 2] No such file or directory: 'C:\\Program Files (x86)\\Steam\\steamapps\\common\\Brass Birmingham\\results\\joint`
- `test_entropy95_revision.HotfixHelper.test_isolated_apply_preview_idempotence_and_state_preservation` — `FileNotFoundError: [Errno 2] No such file or directory: 'C:\\Program Files (x86)\\Steam\\steamapps\\common\\Brass Birmingham\\results\\joint`
- `test_ppg_dense_eight.DenseEight.test_exact_config_schedule_and_fixed_beta` — `FileNotFoundError: [Errno 2] No such file or directory: 'C:\\Program Files (x86)\\Steam\\steamapps\\common\\Brass Birmingham\\results\\joint`
- `test_ppg_dense_eight.DenseEight.test_g650_review_and_idempotent_config_helper_no_run_mutation` — `FileNotFoundError: [Errno 2] No such file or directory: 'C:\\Program Files (x86)\\Steam\\steamapps\\common\\Brass Birmingham\\results\\joint`
- `test_ppg_eight.Replay.test_real_g418_transition_review_and_unrelated_config_rejection` — `FileNotFoundError: [Errno 2] No such file or directory: 'C:\\Program Files (x86)\\Steam\\steamapps\\common\\Brass Birmingham\\results\\joint`
- `test_ppg_sixteen.Schedule.test_g620_source_config_helper_and_unrelated_change_rejection` — `FileNotFoundError: [Errno 2] No such file or directory: 'C:\\Program Files (x86)\\Steam\\steamapps\\common\\Brass Birmingham\\results\\joint`
- `test_training_revision_g1307.Controller.test_a_multiplier_below_the_new_floor_is_refused_at_resume` — `FileNotFoundError: [Errno 2] No such file or directory: 'C:\\Program Files (x86)\\Steam\\steamapps\\common\\Brass Birmingham\\results\\joint`
- `test_training_revision_g1307.Controller.test_the_current_rate_is_kept_and_cuts_stop_at_the_floor` — `FileNotFoundError: [Errno 2] No such file or directory: 'C:\\Program Files (x86)\\Steam\\steamapps\\common\\Brass Birmingham\\results\\joint`
- `test_training_revision_g1307.Recipe.setUpClass` — `FileNotFoundError: [Errno 2] No such file or directory: 'C:\\Program Files (x86)\\Steam\\steamapps\\common\\Brass Birmingham\\results\\joint`

### Old backend rollback manifest

- `test_b07_shadow_resume.PendingResume.test_transition_commit_and_crash_retry_keep_old_checkpoint_and_pending_bindings` — `ValueError: Backend rollback manifest changed`
- `test_teacher_on_stage_a.Activation.test_real_loader_activation_commit_and_restart_keep_full_state_and_pending` — `ValueError: Backend rollback manifest changed`

### Old key, attribute or module

- `test_b07_shadow_runtime.Cache.test_32_table_post_accounting_charges_each_table_and_its_own_split` — `AttributeError: 'TeacherPhase' object has no attribute 'config'`
- `test_entropy95_revision.BranchOpenings.test_counts_restart_for_all_seats_only_for_new_contract` — `KeyError: 'provenance'`
- `test_g1490_restart.Cotton.test_long_only_labels_allow_short_search_spending_between_them` — `KeyError: 'contract'`
- `test_nn_work_budget.NNWorkTests.test_execution_starts_watchdog_after_cpu_admission_and_shares_both_actions` — `KeyError: 'provenance'`
- `test_post_transfer_reward.Rewards.test_export_queues_new_config_but_restores_original_checkpoint_and_state_bytes` — `ModuleNotFoundError: No module named 'test_native_transfer'`
- `test_ppg_throughput.Throughput.test_auxiliary_stats_deferred_without_changing_gradients` — `KeyError: 'target_cache_misses'`
- `test_shadow_verification.FailureLogs.test_main_exports_child_log_and_bounded_error_tail` — `KeyError: 'teacher_phase'`

### Assertion on an old contract or message

- `test_b045_failures.CollectionFailures.test_value_sealing_charges_each_table_and_still_rejects_an_overrun` — `ERROR: test_value_sealing_charges_each_table_and_still_rejects_an_overrun (test_b045_failures.CollectionFailures.test_value_sealing_charges_`
- `test_b025.Lifecycle.test_live_enablement_fails_before_any_collection_or_state_write` — `AssertionError: "teacher on-mode remains gated" does not match "Teacher on-mode requires the reviewed qualified 32-table recipe"`
- `test_diagnostics_cleanup.AuxiliarySchedule.test_default_512_rows_reduced_metrics_eligibility_and_modes` — `AssertionError: Items in the first set but not the second:`
- `test_ppg_disabled.DisabledEight.test_defaults_and_exact_g460_config_review` — `+  'reference_games': 320}`

## How this was established

The same 266 tests ran on unmodified HEAD (`baseline.log`) and on the working tree (`after2.log`). Both reported `FAILED (failures=4, errors=107, skipped=1)` and the per-test, per-message comparison had no difference in either direction. The modules were: test_b025, test_b045_failures, test_b07_shadow_resume, test_b07_shadow_runtime, test_diagnostics_cleanup, test_entropy95_revision, test_g1190_restart, test_g1490_restart, test_gae_floor, test_local_scoring_resume, test_nn_work_budget, test_post_transfer_reward, test_ppg_dense_eight, test_ppg_disabled, test_ppg_eight, test_ppg_sixteen, test_ppg_throughput, test_selfplay_major_resume, test_shadow_verification, test_teacher_on_stage_a, test_throughput_g470, test_training_revision_g1307.

To run focused tests: `PYTHONPATH="src;scripts;tests/Recovery;tests/RustBackendLab;tests/FeatureEngineering;tests/R2"` with `artifacts/p6e/Scripts/python.exe -m unittest <module>`.

## Also failing on unmodified HEAD (found 2026-11-17, still in the tree)

Found while testing the g3140 value revision. Each fails the same way with HEAD `1bab411b` and all g3140 edits stashed. They are not among the 111 above and have not been deleted.

| Test | Message | Cause |
|---|---|---|
| `test_ppg_g210.Restored.test_exact_g210_options_with_requested_beta_and_rate_changes` | `FileNotFoundError: …grouped-lr-critic-g0660-…\state.json` | Missing old results export |
| `test_ppg_g210.Restored.test_g660_helper_is_idempotent_narrow_and_preserves_run` | same g0660 export | Missing old results export |
| `test_dcpg.Delayed.test_config_narrow_strict_defaults_and_fixed_dynamic_rate` | `FileNotFoundError: …grouped-lr-critic-g0590-…\state.json` | Missing old results export |
| `test_dcpg.Delayed.test_g590_cadence_preserves_origin_phase_counts_and_restart` | `FileNotFoundError: …g0590-…\iteration-0589\report.json` | Missing old results export |
| `test_dcpg.Delayed.test_g590_config_helper_narrow_review_and_no_run_writes` | same g0590 export | Missing old results export |
| `test_dcpg.Delayed.test_ppo_has_no_fresh_fitting_uses_frozen_GAE_and_actual_lr` | `AssertionError: 2 != 8` (`len(v['gradients'])` against `optimizer_steps`) | Assertion on old behaviour; not analysed further |
| `test_value_work_optimization.Targets.test_flat_target_copy_matches_old_recurrence_and_isolates_numeric_and_nested_mutation` | `AssertionError: 999 != 0.0` | Assertion on old behaviour; not analysed further |

## Collection-suite failures not caused by step 9 (found 2026-11-17, still in the tree)

Found while testing build step 9 (ordinary autoplay, [STEP9_ORDINARY_AUTOPLAY.md](../../ai-research/training/performance/STEP9_ORDINARY_AUTOPLAY.md)). `test_b02`, `test_b06` and `test_b07` give the same 10 failures with `BRASS_ORDINARY_AUTOPLAY=0`, which restores the old code path exactly. None of their tracebacks passes through a file changed since HEAD `1bab411b`. A HEAD worktree fails more of these tests because it lacks the ignored fixture files, so it is not a clean comparison. They have not been deleted.

| Test | Message |
|---|---|
| `test_b02.Contract.test_current_search_v1_b01_receipt_is_accepted_without_lab_work` | `FileNotFoundError: …distribution\rust-lab-b01\b01-search-v1-inputs.zip` |
| `test_b02.Contract.test_reference_route_never_silently_substitutes_unsupported_seat` | `AssertionError: 'rust' != 'reference'` |
| `test_b02.Publication.test_child_can_finish_first_and_join_exactly_once` | `KeyError: 'branch'` |
| `test_b02.Publication.test_one_lane_schedules_child_without_waiting_parent_and_reuses_complete_family` | `KeyError: 'branch'` |
| `test_b06.B06.test_exact_g1250_source_route_preserves_config_restrictions` | `ValueError: This self-play source transition has not been reviewed` |
| `test_b06.B06.test_native_branch_lane_installs_continuation_window_before_sampling` | `AttributeError: … lab_collection … does not have the attribute 'Collector'` (the test patches a name the module no longer imports) |
| `test_b07.B07.test_attested_reads_equal_full_validation_including_branches_and_reference_fallback` (4 subtests) | `TypeError: Admitted actor inputs are immutable` |

## Rating-suite errors with no local export (found 2026-11-17, still in the tree)

Found while testing the g3170 publisher and rating-cadence work ([G3170_PUBLISHER_LEASES_RATING.md](../../ai-research/training/generation-notes/g3000-g5999/G3170_PUBLISHER_LEASES_RATING.md)). `test_panel_gates` gives the same 6 errors on the tree without these edits. Each reads `results/joint7-v11-2-grouped-lr-critic-g0270-20261020T233304700657Z`, which is not on this laptop. They have not been deleted. The 10 collection-suite failures above are also unchanged by this work.

| Test | Message |
|---|---|
| `test_panel_gates.PanelGates.test_config_upgrade_exact_blocks_and_temperature_default` | `FileNotFoundError: …grouped-lr-critic-g0270…` |
| `test_panel_gates.PanelGates.test_generation270_reviewed_transition_preserves_counters_and_pool` | same |
| `test_panel_gates.PanelGates.test_schedule_partial_retry_restart_and_main_only_next_slot` | same |
| `test_panel_gates.PanelGates.test_v4_share_90_boundary_and_threshold_migration_rechecks_latest` | same |
| `test_panel_gates.RecoveryTolerance.test_g270_evidence_and_compact_fields` | same |
| `test_panel_gates.ScoredIL.test_real_g270_planner_quotas_probabilities_and_checkpoint_plan_restart` | same |

## Review-suite failures on unmodified HEAD (found 2026-11-17, still in the tree)

Found while testing the g3180 post-commit save fix ([G3170_PUBLISHER_LEASES_RATING.md](../../ai-research/training/generation-notes/g3000-g5999/G3170_PUBLISHER_LEASES_RATING.md), section "g3180 fix"). Each fails the same way with HEAD `ec3ee71f` and the fix stashed. They have not been deleted.

| Test | Message | Cause |
|---|---|---|
| `test_reviewed_resume.ReviewedResumeTests` (setUpClass) | `FileNotFoundError: …results\selfplay-v2\state.json` | Missing old results export |
| `test_source_reviews.CompactResumeTests.test_committed_weights_optimizer_rng_population_and_progress_survive` | `ValueError: This self-play source transition has not been reviewed` | Not analysed further |
| `test_source_reviews.CompactResumeTests.test_review_does_not_admit_changed_config_contracts_or_unknown_source` | same | Not analysed further |
| `test_source_reviews.SourceReviewTests.test_repository_registry_is_canonical_and_keeps_pinned_history` | `AssertionError` (the compacted registry differs from the stored one) | Not analysed further |
| `test_lab_review.LabReviewTests.test_bc_eligibility_needs_no_per_row_device_scalar_reads` | `ValueError: V11 link topology differs: CanalBelperDerby` | Not analysed further |
| `test_lab_review.LabReviewTests.test_neural_rows_never_enter_a_heuristic_audit_manifest` | same | Not analysed further |

## Planning-suite failures on unmodified HEAD (found 2026-11-22, still in the tree)

Found while testing the g4551 table revision ([G4551_TABLE_REVISION.md](../../ai-research/training/generation-notes/g3000-g5999/G4551_TABLE_REVISION.md)). Each fails the same way with HEAD `c828dc26` and every g4551 edit stashed (`git stash -u`); the four modules gave `FAILED (failures=2, errors=4)` both ways. They have not been deleted.

| Test | Message | Cause |
|---|---|---|
| `test_training_g1041.Revision.test_real_checkpoint_and_preparation_are_retry_safe` | `ValueError: This self-play source transition has not been reviewed` (raised in `scripts/training/migrations/configure-training-g1041.py` through `resume.check_signature`) | Old source transition not reviewed |
| `test_fresh_neutral_selfplay.FreshNeutral.test_exact_recipe_defaults_legacy_unchanged_and_cutoff_inventory` | `FileNotFoundError: …results\joint7-v11-2-grouped-lr-critic-g1360-20261101T011723464975Z\state.json` | Missing old results export |
| `test_fresh_neutral_selfplay.FreshNeutral.test_no_rehearsal_is_scoped_and_signed_before_preparation` | same g1360 export | Missing old results export |
| `test_fresh_neutral_selfplay.FreshNeutral.test_seed_bundle_fresh_start_resume_retention_and_source_unchanged` | same g1360 export | Missing old results export |
| `test_quality_pool.Quality.test_defaults_and_legacy_config_validation_are_versioned` | `AssertionError` (`latest_model_config` returns a config that differs from the test's defaults, for example 0.02 against 0.05) | Assertion on old behaviour; not analysed further |
| `test_pfsp_pool.PFSP.test_only_history_pairs_and_original_probabilities_can_update` | `AssertionError: "separate snapshot seats" does not match "PFSP requires two learner and two separate opponent seats"` | Assertion on an old message |

## Teacher-phase and GAE value-phase failures on unmodified HEAD (found 2026-11-18, still in the tree)

The three `DistinctUsageTests` failures were found while testing the g3423 soft policy head ([G3423_SOFT_POLICY_S1.md](../../ai-research/training/generation-notes/g3000-g5999/G3423_SOFT_POLICY_S1.md)). The three `test_gae_value_phase` failures were found while testing the g3471 search rows ([G3471_SEARCH_ROWS.md](../../ai-research/training/generation-notes/g3000-g5999/G3471_SEARCH_ROWS.md)) and failed the same way with those edits stashed (`git stash -u`). All six were re-run on 2026-11-22 with the same messages. They have not been deleted.

| Test | Message | Cause |
|---|---|---|
| `test_teacher_phase_revision.DistinctUsageTests.test_five_games_use_all_80_positions_before_reuse` | `ValueError: V11 link topology differs: CanalBelperDerby` (in `distill_update`'s board-topology check) | Old board-topology fixture |
| `test_teacher_phase_revision.DistinctUsageTests.test_retention_keeps_per_collection_usage_coverage_and_drift` | same | Old board-topology fixture |
| `test_teacher_phase_revision.DistinctUsageTests.test_unused_rows_and_partial_batches_are_reported` | same | Old board-topology fixture |
| `test_gae_value_phase.Gates.test_runtime_warmup_and_ppo_stop_block_switch_and_clone_beta_caps` | `AttributeError: 'TrainingPhases' object has no attribute 'gae_floor_migration'` | Old attribute |
| `test_gae_value_phase.Advantages.test_strict_config_old_recipe_and_new_generator` | `AssertionError: 0.05 != 0.0` (exploration) | Assertion on old behaviour; not analysed further |
| `test_gae_value_phase.ValuePhase.test_split_is_deterministic_all_seats_and_calibration_excludes_it` | `AssertionError: [] is not true` (an empty `seen` list) | Assertion on old behaviour; not analysed further |

## DOMiNO config failure on unmodified HEAD (found 2026-11-22, still in the tree)

Found while testing the g4770 era-head revision ([G4770_ERA_HEAD_REVISION.md](../../ai-research/training/generation-notes/g3000-g5999/G4770_ERA_HEAD_REVISION.md)). It fails the same way with HEAD `72dba6f8` and every g4770 edit stashed (`git stash -u`). It has not been deleted.

| Test | Message | Cause |
|---|---|---|
| `test_domino.Training.test_new_config_only_diversity_and_off_no_mutation` | `AssertionError` (the configured recipe also gains a `context_evaluation` block, which the test's expected config lacks) | Assertion on old behaviour; not analysed further |

## LR-recipe, IL-admission and VP-chart failures on unmodified HEAD (found 2026-11-24, still in the tree)

Found while testing the g5402 optimizer revision ([G5402_OPTIMIZER_REVISION.md](../../ai-research/training/generation-notes/g3000-g5999/G5402_OPTIMIZER_REVISION.md)). Each fails the same way with HEAD `fc640bd7` and every g5402 edit stashed (`git stash -u`). The six tests run together gave `FAILED (failures=3, errors=3)` both ways. That run also included the two `test_ppg_g210.Restored` g660 tests already listed above, which still lack their export. They have not been deleted.

| Test | Message | Cause |
|---|---|---|
| `test_ppo_lr_controller.FixedRecipe.test_defaults_generator_and_archived_recipe_validation` | `AssertionError` (`latest_model_config` returns a config that differs from the test's, for example 0.05 against 0.02) | Assertion on old behaviour; not analysed further |
| `test_v11_learning_rate.V11LearningRateTests.test_new_config_scales_once_and_preserves_other_recipe_fields` | same `latest_model_config` difference | Assertion on old behaviour; not analysed further |
| `test_ppo_lr_controller.FixedRecipe.test_completed_reviewed_v11_2_il_is_admitted_without_file_changes` | `ValueError: 16 bootstrap workers require at least 16 available reader/CPU slots` (`throughput_config.configure`) | Needs more CPU slots than the laptop has |
| `test_table_revision_g4551.SelfPlay.test_the_vp_report_and_chart_take_a_split_with_no_cotton_tables` | `AssertionError: 'vp-recent-standard-line' not found` in the VP chart SVG | The VP chart changed after the test was written (plot commits c7d53b80, fc640bd7) |

## Policy-anchor configuration failures on unmodified HEAD (found 2026-11-25, still in the tree)

Found while testing the g5466 auxiliary revision ([G5466_AUXILIARY_REVISION.md](../../ai-research/training/generation-notes/g3000-g5999/G5466_AUXILIARY_REVISION.md)). Both fail the same way with HEAD `c9611800` and every g5466 edit stashed (`git stash -u`): `FAILED (failures=1, errors=1)` both ways. They have not been deleted.

| Test | Message | Cause |
|---|---|---|
| `test_policy_anchor.Configuration.test_g270_reviewed_continuation_preserves_progress_and_rejects_other_recipe_edits` | `FileNotFoundError` for `results/joint7-v11-2-grouped-lr-critic-g0270-20261020T233304700657Z/state.json` | The g270 export is not in the local results repository |
| `test_policy_anchor.Configuration.test_only_explicit_blocks_change_and_epsilon_behavior_identity` | `AssertionError: 0.05 != 0.02` (`latest_model_config(...)['exploration']`) | The same `latest_model_config` difference as the LR-recipe tests above; not analysed further |

## Old IL, resume and recipe tests failing on unmodified HEAD (found 2026-11-25, still in the tree)

Found while unlinking the IL replay dataset ([G5685_IL_REPLAY_UNLINKED.md](../../ai-research/training/generation-notes/g3000-g5999/G5685_IL_REPLAY_UNLINKED.md)). 27 related modules gave 271 tests with the change (14 failures, 45 errors). The 53 failing tests were then run alone with HEAD `fa0857c8` and every edit stashed (`git stash -u`), and each one fails the same way there. The one exception is a `test_rehearsal_window` reader-reuse test that failed once with the change and passes when run alone (timing). The 46 below were not yet listed; the rest are in the sections above. They have not been deleted.

- Assertion on old behaviour or an old attribute; not analysed further: 15
- Old source transition not reviewed: 11
- Missing old results export: 8
- Old IL fixture (source or map topology): 7
- Needs more CPU slots than the laptop has: 5

| Test | Message | Cause |
|---|---|---|
| `test_auto_il_kl.Rules.test_archived_vp_check_reaches_11520_only_with_stated_baseline_assumption` | `FileNotFoundError for results/selfplay-v2-70...` | Missing old results export |
| `test_auto_il_kl.Rules.test_defaults_signature_and_legacy_config_are_explicit` | `AssertionError: a config differs from the test's (Diff is 35697 characters long)` | Assertion on old behaviour or an old attribute; not analysed further |
| `test_b03.Qualification.test_sealed_family_smoke_reuses_all_three_tables_and_branch` | `ValueError: Four frozen opponents required` | Assertion on old behaviour or an old attribute; not analysed further |
| `test_b07_completion.Completion.test_shipped_source_review_and_resume_command_keep_exact_saved_recipe` | `ValueError: Completion source review changed` | Assertion on old behaviour or an old attribute; not analysed further |
| `test_branch_restart.Pause.test_counts_pause_through_the_first_eight_iterations` | `AttributeError: 'SearchValuePhase' object has no attribute 'rebuild'` | Assertion on old behaviour or an old attribute; not analysed further |
| `test_factored_scorer_resume.FactoredScorerResumeTests.test_checkpoint_optimizer_rng_progress_population` | `ValueError: This self-play source transition has not been reviewed` | Old source transition not reviewed |
| `test_factored_scorer_resume.FactoredScorerResumeTests.test_completed_preceding_il_handoff_retains_checkpoint_and_origin` | `ValueError: Imitation must be fresh training from the current or reviewed compatible source` | Old IL fixture (source or map topology) |
| `test_factored_scorer_resume.FactoredScorerResumeTests.test_guard_unrelated_changes` | `ValueError: This self-play source transition has not been reviewed` | Old source transition not reviewed |
| `test_factored_scorer_resume.FactoredScorerResumeTests.test_pending_old_collections_rejected` | `AssertionError: "Uncommitted iteration" does not match "This self-play source transition has not been reviewed"` | Old source transition not reviewed |
| `test_imitation.ImitationTests.test_completed_bc_handoff_rejects_unfinished_or_changed_candidate` | `ValueError: V11 link topology differs: CanalBelperDerby` | Old IL fixture (source or map topology) |
| `test_imitation.ImitationTests.test_new_dataset_continuation_keeps_parent_and_resets_optimizer` | `ValueError: V11 link topology differs: CanalBelperDerby` | Old IL fixture (source or map topology) |
| `test_imitation.ImitationTests.test_parallel_compact_load_preserves_targets_features_and_split` | `ValueError: V11 link topology differs: CanalBelperDerby` | Old IL fixture (source or map topology) |
| `test_imitation.ImitationTests.test_progress_milestones_and_prefetch_order` | `ValueError: V11 link topology differs: CanalBelperDerby` | Old IL fixture (source or map topology) |
| `test_imitation_extension.ExactExtensionTests.test_real_update_matches_uninterrupted_after_committed_interruption` | `TypeError: 'NoneType' object is not subscriptable` | Assertion on old behaviour or an old attribute; not analysed further |
| `test_imitation_extension.ExactExtensionTests.test_reviewed_old_prepared_files_are_reused_but_still_check_raw_hashes` | `AssertionError: [] is not true` | Assertion on old behaviour or an old attribute; not analysed further |
| `test_imitation_extension.ExtensionAdmissionTests.test_completed_extension_uses_handoff_review_and_replay_effective_limit` | `ValueError: 16 bootstrap workers require at least 16 available reader/CPU slots` | Needs more CPU slots than the laptop has |
| `test_imitation_extension.ExtensionAdmissionTests.test_exact_review_and_cache_aliases_require_current_source` | `AssertionError: unexpectedly None` | Assertion on old behaviour or an old attribute; not analysed further |
| `test_latest_model_recipe.LearningTests.test_initialization_is_pinned_il_with_empty_adam_zero_progress_and_no_gate` | `ValueError: 16 bootstrap workers require at least 16 available reader/CPU slots` | Needs more CPU slots than the laptop has |
| `test_latest_model_recipe.LearningTests.test_missing_or_wrong_il_is_rejected_without_creating_a_checkpoint` | `ValueError: 16 bootstrap workers require at least 16 available reader/CPU slots` | Needs more CPU slots than the laptop has |
| `test_latest_model_recipe.RecipeTests.test_conflicting_gate_curriculum_and_wall_limit_fail_closed` | `KeyError: 'legacy_boost'` | Assertion on old behaviour or an old attribute; not analysed further |
| `test_latest_model_recipe.RecipeTests.test_defaults_generation_and_migration_are_idempotent` | `AssertionError: a config differs from the test's (Diff is 35697 characters long)` | Assertion on old behaviour or an old attribute; not analysed further |
| `test_latest_model_recipe.RecipeTests.test_existing_ppo_run_cannot_switch_recipe_even_with_review` | `FileNotFoundError for results/v4-selfplay-joint-g0179-20261014T200020968013Z...` | Missing old results export |
| `test_latest_model_recipe.RecipeTests.test_joint7_pin_agrees_with_completed_exported_lineage` | `FileNotFoundError for results/v4-selfplay-joint-g0150-20261013T173011108713Z...` | Missing old results export |
| `test_latest_model_recipe.RecipeTests.test_ordinary_counts_boundaries_and_resume_window` | `KeyError: 'legacy_boost'` | Assertion on old behaviour or an old attribute; not analysed further |
| `test_latest_model_recipe.RecipeTests.test_planner_latest_snapshot_seats_rotation_and_exact_final_counts` | `KeyError: 'iteration'` | Assertion on old behaviour or an old attribute; not analysed further |
| `test_rehearsal_window.RehearsalWindowTests.test_config_is_strict_and_generator_preserves_unrelated_recipe` | `AssertionError: a config differs from the test's (Diff is 1838 characters long)` | Assertion on old behaviour or an old attribute; not analysed further |
| `test_six_group_rollback.FeatureLabConfigTests.test_configure_binds_fresh_imitation_rehearsal_and_preserves_recipe` | `AssertionError: a config differs from the test's (insolvency block)` | Assertion on old behaviour or an old attribute; not analysed further |
| `test_teacher_value_resume.TeacherValueResumeTests.test_completed_il_from_pre_default_source_starts_enabled_without_retraining` | `ValueError: Imitation must be fresh training from the current or reviewed compatible source` | Old IL fixture (source or map topology) |
| `test_teacher_value_resume.TeacherValueResumeTests.test_completed_previous_il_admission_and_old_review_prefix_unchanged` | `AssertionError: False is not true` | Assertion on old behaviour or an old attribute; not analysed further |
| `test_teacher_value_resume.TeacherValueResumeTests.test_guards_unrelated_config_sources_and_contracts` | `ValueError: This self-play source transition has not been reviewed` | Old source transition not reviewed |
| `test_teacher_value_resume.TeacherValueResumeTests.test_pending_work_still_blocks` | `AssertionError: "Uncommitted iteration" does not match "This self-play source transition has not been reviewed"` | Old source transition not reviewed |
| `test_teacher_value_resume.TeacherValueResumeTests.test_preserves_checkpoint_adam_rng_progress_population` | `ValueError: This self-play source transition has not been reviewed` | Old source transition not reviewed |
| `test_teacher_value_resume.TeacherValueResumeTests.test_same_source_opt_in_out_and_diagnostic_changes_require_review` | `ValueError: This self-play source transition has not been reviewed` | Old source transition not reviewed |
| `test_trained_startup.Startup.test_explicit_settings_immediate_branching_and_preserved_recipe` | `FileNotFoundError for results/joint7-v11-2-grouped-lr-critic-g1360-20261101T011723464975Z...` | Missing old results export |
| `test_trained_startup.Startup.test_gae_98_fresh_evidence_twenty_observations_and_guards` | `FileNotFoundError for results/joint7-v11-2-grouped-lr-critic-g1360-20261101T011723464975Z...` | Missing old results export |
| `test_trained_startup.Startup.test_isolated_ppo_ppg_smoke_with_startup_gae_and_fresh_heads` | `FileNotFoundError for results/joint7-v11-2-grouped-lr-critic-g1360-20261101T011723464975Z...` | Missing old results export |
| `test_trained_startup.Startup.test_new_run_exact_main_weights_fresh_heads_restart_and_manual_planning` | `FileNotFoundError for results/joint7-v11-2-grouped-lr-critic-g1360-20261101T011723464975Z...` | Missing old results export |
| `test_trained_startup.Startup.test_optimizer_step_warmup_restarts_exactly_and_never_imports_Adam` | `FileNotFoundError for results/joint7-v11-2-grouped-lr-critic-g1360-20261101T011723464975Z...` | Missing old results export |
| `test_training_performance_resume.TrainingPerformanceResumeTests.test_completed_v7_il_source_handoff_is_accepted_without_rewriting_weights` | `ValueError: Imitation must be fresh training from the current or reviewed compatible source` | Old IL fixture (source or map topology) |
| `test_training_performance_resume.TrainingPerformanceResumeTests.test_existing_approval_prefixes_and_definitions_are_unchanged` | `AssertionError: an approval-prefix hash differs (1ae769e2...)` | Assertion on old behaviour or an old attribute; not analysed further |
| `test_training_performance_resume.TrainingPerformanceResumeTests.test_review_flag_settings_unknown_sources_and_old_contracts_are_rejected` | `ValueError: This self-play source transition has not been reviewed` | Old source transition not reviewed |
| `test_training_performance_resume.TrainingPerformanceResumeTests.test_reviewed_commit_preserves_weights_adam_rng_population_and_counters` | `ValueError: This self-play source transition has not been reviewed` | Old source transition not reviewed |
| `test_training_performance_resume.TrainingPerformanceResumeTests.test_source_review_does_not_admit_an_old_checkpoint_architecture` | `AssertionError: "fresh version-11" does not match "This self-play source transition has not been reviewed"` | Old source transition not reviewed |
| `test_training_performance_resume.TrainingPerformanceResumeTests.test_uncommitted_collection_and_checkpoint_are_not_reused_or_modified` | `AssertionError: "Uncommitted iteration" does not match "This self-play source transition has not been reviewed"` | Old source transition not reviewed |
| `test_v11_selector_resume.V11SelectorResumeTests.test_completed_current_il_retains_weights_origin_and_source_files` | `ValueError: 16 bootstrap workers require at least 16 available reader/CPU slots` | Needs more CPU slots than the laptop has |
| `test_v11_selector_resume.V11SelectorResumeTests.test_completed_previous_source_not_admitted_as_v11_1` | `ValueError: 16 bootstrap workers require at least 16 available reader/CPU slots` | Needs more CPU slots than the laptop has |

## Interrupted-iteration resume failure on unmodified HEAD (found 2026-11-29, still in the tree)

Found while testing the g6370 pool revision; it fails the same way in a clean worktree of HEAD (42850771).

| Test | Message | Cause |
|---|---|---|
| `test_interrupted_iteration.InterruptedIterationTests.test_reviewed_upgrade_can_resume_after_archive_with_exact_optimizer_and_rng` | `AssertionError: "Uncommitted iteration" does not match "This self-play source transition has not been reviewed"` | Old source transition not reviewed (as the `test_training_performance_resume` rows above) |

## Old-bundle v4 and g1041 reviews failing on unmodified HEAD (found 2026-11-29, still in the tree)

Found while testing the g6430 pool trim; they fail the same way with the changes stashed (HEAD 14a24727).

| Test | Message | Cause |
|---|---|---|
| `test_training_g570.Revision.test_config_helper_is_read_only_idempotent_and_rejects_stale_or_changed_artifacts` | `ValueError: This self-play source transition has not been reviewed` | Old source transition not reviewed (the g570 bundle's implementation) |
| `test_training_g570.Revision.test_reviewed_pool_resume_before_first_commit_and_baseline_hash` | `ValueError: This self-play source transition has not been reviewed` | Old source transition not reviewed (the g570 bundle's implementation) |
| `test_training_g1041.Revision.test_real_checkpoint_and_preparation_are_retry_safe` | `ValueError: This self-play source transition has not been reviewed` | Old source transition not reviewed (the g1041 bundle's implementation) |

## Teacher-row prefetch, array-hash counter and mixed-scale window failures on unmodified HEAD (found 2026-12-02, still in the tree)

Found while testing the g7258 GC and teacher-seal changes; they fail the same way with those changes stashed (HEAD 134c8db2).

| Test | Message | Cause |
|---|---|---|
| `test_teacher_rows.Prefetch.test_only_the_previous_critic_files_are_read_ahead` | `KeyError: 'bytes'` (in `ppg_replay.py`) | Fixture receipt lacks a field the prefetch now reads; not analysed further |
| `test_collector_performance_tail.Bindings.test_known_arrays_skip_selector_walks_and_hash_once_per_dataset` | `KeyError: 'array_hashes_executed'` | Counts a per-row hash that g6120 removed (no SHA-256 on own data) |
| `test_collection_overlap.Window.test_mixed_scale_shards_survive_reopen_and_aging` | `ValueError: Incompatible or mixed-version encoded features; explicitly re-encode raw data` | Fixture features from an older feature version; not analysed further |

## Anchor-group probe fixture and rating-validation failures on unmodified HEAD (found 2026-12-02, still in the tree)

Found while testing the g7536 cleanup, publication and GC changes; they fail the same way with those changes stashed (HEAD 795eda47).

| Test | Message | Cause |
|---|---|---|
| `test_anchor_group_gate.ProbeGroups.test_empty_and_unmapped_rows_are_visible_and_not_relabelled` | `AttributeError: 'ProbeFixture' object has no attribute 'device'` (in `review_metrics.py`) | Fixture predates the probe's device field; not analysed further |
| `test_anchor_group_gate.ProbeGroups.test_weighted_means_masks_mixture_no_extra_forwards_or_rng` | `AttributeError: 'ProbeFixture' object has no attribute 'device'` (in `review_metrics.py`) | Fixture predates the probe's device field; not analysed further |
| `test_anchor_group_gate.ProbeGroups.test_ordinary_reader_compaction_preserves_rounds_for_the_real_probe` | `KeyError: 'revision'` (in `ingress._prepare_inner`) | Fixture rows lack `view.context.revision`, which the compact rows now keep |
| `test_collection_throughput.RatingValidation.test_parallel_completion_order_keeps_exact_serial_rows_and_checks_receipts` | `AssertionError: ValueError not raised` | Expects a receipt check that a later change removed; not analysed further |

## Review-bound self-play transition failure on unmodified HEAD (found 2026-12-03, still in the tree)

Found while testing the g7765 GC cycle, teacher node groups and census changes; it fails the same way with those changes stashed (HEAD 997323b1).

| Test | Message | Cause |
|---|---|---|
| `test_training_g1120.Revision.test_helper_is_generation_bound_narrow_and_read_only` | `ValueError: This self-play source transition has not been reviewed` | `check_signature(..., reviewed=True)` with today's `implementation_id()` against the g1120 export state; not analysed further |

## Missing g0600 export (found 2026-12-03, still in the tree)

Found while testing the g7770 PPG revision. The test reads an old results export at its first line (0.003 s), before any code the revision changed runs.

| Test | Message | Cause |
|---|---|---|
| `test_ppg_beta_feedback.Feedback.test_config_review_and_g600_helper_leave_checkpoint_unchanged` | `FileNotFoundError: …grouped-lr-critic-g0600-…\state.json` | Missing old results export |

## Compact-width test failures on unmodified HEAD (found 2026-12-03, still in the tree)

Found while testing the g7972 deferred release and GC cadence changes (the summary keys in `history.compact`); all three fail the same way with those changes stashed (HEAD 56babcbb). None of them reaches `history.compact`.

| Test | Message | Cause |
|---|---|---|
| `test_compact_widths.CompactWidthTests.test_feature_contract_and_all_input_indices_stay_identical` | `AssertionError: "fresh version-11" does not match "Architecture 11.2 required; explicitly upgrade completed v11.1 IL before fresh self-play"` | `ModelConfig.from_dict`'s refusal message changed with architecture 11.2 |
| `test_compact_widths.TeacherWidthTests.test_current_recipe_generator_clocks_and_cpu_validation` | `AssertionError` on `latest_model_config(config, ...)` (one dict has 0.05 where the other has 0.02, and different sizes) | The recipe generator moved on since the test's expected config; not analysed further |
| `test_compact_widths.TeacherWidthTests.test_five_teacher_actors_reserve_forty_search_channels_plus_five_coordinators` | `AttributeError: 'ActorPool' object has no attribute 'closed'` | `ActorPool` no longer has a `closed` attribute; not analysed further |

## Search-head refresh fixtures (found 2026-12-03, still in the tree)

Found while testing the g7979 PPG floor revision. Each fails the same way on a clean HEAD `40952564` tree, with every g7979 change and new file stashed. The fixture's stored teacher rows carry an older feature encoding.

| Test | Message | Cause |
|---|---|---|
| `test_search_head_refresh.SearchRefresh.test_g2600_recipe_clears_both_buffers_and_keeps_ppg_state` | `ValueError: Incompatible or mixed-version encoded features; explicitly re-encode raw data` | Stale encoded fixture rows; not analysed further |
| `test_search_head_refresh.SearchRefresh.test_mixed_scale_retune_retires_both_buffers_and_refills_in_stage_c` | same | same |
| `test_search_head_refresh.SearchRefresh.test_retune_retires_only_teacher_data_and_resumes_a_after_refill` | same | same |

## Entropy-schedule review-bound transitions on unmodified HEAD (found 2026-12-04, still in the tree)

Found while testing the g8564 PPG clip and entropy revision. Each fails the same way on a clean HEAD `821639ac` tree, with every g8564 change and new file stashed (`git stash -u`). It is the same refusal as `test_training_g1120` above.

| Test | Message | Cause |
|---|---|---|
| `test_entropy_schedule.Anneal.test_signed_helper_transitions_and_precommit_retry` | `ValueError: This self-play source transition has not been reviewed` | `check_signature(..., reviewed=True)` with today's `implementation_id()` against the g0570 export state; not analysed further |
| `test_entropy_schedule.Anneal.test_generic_helper_read_only_due_check_and_pending_rejection` | same | same |
| `test_entropy_schedule.Anneal.test_real_checkpoint_reward_resume_preserves_weights_Adam_RNG_and_progress` | same (in `load_resume`) | same |

## Single-GPU performance fixtures on unmodified HEAD (found 2026-12-06, still in the tree)

Found while testing the g8994 revision and GPU memory cap. Each fails the same way on a clean HEAD `21dbfa31` tree, with every g8994 change and new file stashed (`git stash -u`).

| Test | Message | Cause |
|---|---|---|
| `test_single_gpu_performance.SingleGPUPerformanceTests.test_bound_but_unvalidated_game_still_runs_full_schema_checks` | `ValueError: V11 link topology differs: CanalBelperDerby` | The fixture game's board links differ from today's v11 topology (`board_topology.admit_topology`); not analysed further |
| `test_single_gpu_performance.SingleGPUPerformanceTests.test_changed_input_label_context_and_metadata_cannot_use_proof` | same | same |
| `test_single_gpu_performance.SingleGPUPerformanceTests.test_writer_reuses_checked_inputs_after_verifying_seals` | same (in `replay.check_game`) | same |
| `test_single_gpu_performance.SingleGPUPerformanceTests.test_previous_source_resumes_identical_weights_optimizer_and_counters` | `ValueError: This self-play source transition has not been reviewed` | The same refusal as the entropy-schedule entries above; not analysed further |
| `test_single_gpu_performance.SingleGPUPerformanceTests.test_retention_resolves_repeated_dependencies_once_but_refreshes_next_pass` | `KeyError: WindowsPath('.../artifacts/run/keep.pt')` | The retention fixture's dependency map; not analysed further |

## Local worker alpha protocol suite on unmodified HEAD (found 2026-12-07, still in the tree)

Found while testing the 1.4.64 local search speed work. Each test fails the same way with a worker built from a clean HEAD `9acf09c5` tree (`git archive HEAD native`, default features, `brass-ai-local`), so the 1.4.64 changes are not the cause. The suite starts the worker on the l13 alpha package (`artifacts/rust-backend/l13-dev/BrassNative/alpha-g890`), whose `policy.json` predates `k_by_allowance_ms`, so the worker refuses the package at startup and every test fails in `setUp` (or at startup, for the admission test).

| Test | Message | Cause |
|---|---|---|
| `test_local.LocalTests` (all 10 tests) | ``AssertionError: worker exited: local backend: invalid request: missing field `k_by_allowance_ms` at line 29 column 1`` | The l13 alpha package's policy is older than the worker's package schema; not analysed further |
| `test_local.AdmissionTests.test_unaccepted_model_and_fabricated_calibration_fail_startup` | same | same |

The same cancel, shutdown, EOF, delivery-reserve, short-remainder and idle-health checks pass on the beta-g1290 package with both the HEAD and the 1.4.64 workers (`tmp/local-perf/protocol_check.py`, scratch, not a test).

## Damaged value shard error type on unmodified HEAD (found 2026-12-13, still in the tree)

Found while testing the g12002 teacher turn overlap; it fails the same way with HEAD's `search_value_rows.py` (HEAD 1f2a0742).

| Test | Message | Cause |
|---|---|---|
| `test_b045.B045.test_root_oracle_and_reward_bound_heldout_buffer` | `gzip.BadGzipFile: Not a gzipped file (b'ba')` where the test expects `ValueError` | Since g6120 a damaged shard is caught by gzip's own check (an `OSError`), as `test_ppo_speed_g6120.ValueRows` expects; the older assertion was not updated |

## Own-data hash checks expected by older collector tests, on unmodified HEAD (found 2026-12-14, still in the tree)

Found while testing the g12457 ticket release and ordinary page handoff; each fails the same way with HEAD's copies of every edited file (HEAD 6f033695). Each expects a content hash of the trainer's own data to be checked; the trainer no longer re-verifies its own data (g6120, user 2026-11-26).

| Test | Message | Cause |
|---|---|---|
| `test_collector_performance.Performance.test_chunk_boundary_tamper_lease_identity_and_release` | `AssertionError: "changed" does not match "Extra data: line 1 column 69 (char 68)"` | Expects a hash check of a flipped shared-memory byte; the flip now shows up as the metadata's JSON error |
| `test_collector_performance.Performance.test_raw_seal_context_and_row_order_are_rejected` | `AssertionError: ValueError not raised` | Expects `decode` to check the export's `records_sha256` seal |
| `test_b07.B07.test_changed_parts_receipts_and_scope_fail_closed` | `AssertionError: (<class 'ValueError'>, <class 'FileNotFoundError'>) not raised` | Expects `publish` to refuse a part handle with a changed `sha256` |
