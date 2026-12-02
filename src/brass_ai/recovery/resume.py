"""Explicit same-run continuation across a pinned, reviewed source transition."""
import copy
from pathlib import Path

from brass_ai.bank import read, sha
from brass_ai.learning.checkpoint import load_checkpoint
from brass_ai.learning.contracts import CONFIG_DIR, digest, project_path, require
from brass_ai.learning.model import ModelConfig
from brass_ai.step5.league import write_json, implementation_id
from .retention import safe
from .source_reviews import expand_source_reviews


def apply_optimizer_config(optimizer, config, generation=None):
    """Apply the signature-validated settings AFTER Adam restores its groups.

    load_state_dict restores the old LR/decay as well as moments. Changing only
    the AdamW constructor therefore silently ignores a reviewed LR change.
    Keep every moment, step, parameter and other optimizer option intact.
    g5402: at its adoption generation the persisted warm-up base and controller
    multiplier are rebased to the cut rate first (training_revision_g5402.rebase_ppo).
    g5685: at its adoption generation the moments are rescaled to the 6.5 clip
    (training_revision_g5685.rescale_ppo).
    """
    require(len(optimizer.param_groups)==1,'Step 5 expects a single AdamW group')
    before=[dict(lr=g['lr'],weight_decay=g['weight_decay']) for g in optimizer.param_groups]
    from .training_revision_g5402 import rebase_ppo
    rebased=rebase_ppo(optimizer,config,generation)
    from .training_revision_g5685 import rescale_ppo
    rescaled=rescale_ppo(optimizer,config,generation)
    for group in optimizer.param_groups:
        group['lr']=config['learning_rate']
        group['weight_decay']=config['weight_decay']
    if 'learning_rate_warmup' in config:
        from .learning_rate import configure
        warmup=config['learning_rate_warmup']
        configure(optimizer,config['learning_rate'],warmup['selfplay_steps'],warmup['start_factor'],'selfplay')
    if 'ppo_lr_controller' in config:
        from .lr_controller import configure
        configure(optimizer,config['ppo_lr_controller'])
    return dict(before=before,after=[dict(lr=g['lr'],weight_decay=g['weight_decay']) for g in optimizer.param_groups],
                preserved='Adam moments, steps, other group options and RNG',
                **({'optimizer_revision':rebased} if rebased is not None else {}),
                **({'clip_revision':rescaled} if rescaled is not None else {}))


def check_signature(state, signature, reviewed=False):
    require(state['format'] == 'step5-recovery-league/2.2.0', 'Unsupported self-play resume format')
    previous = state['signature']
    # A new weights-seeded run has its own signed generation-zero manifest.
    # Same-run resume never imports another run's optimizer/progress/population
    # or switches to a champion-gate recipe.
    require(previous['config'].get('selfplay_recipe')==signature['config'].get('selfplay_recipe'),
            'Changing self-play recipe requires a fresh IL run')
    from .config import latest_model_recipe
    if latest_model_recipe(signature['config']):
        require(not any(k in state for k in ('champion','champion_gate','champion_mix')),
                'Latest-model run contains forbidden champion state')
        from .curriculum import boost_window
        boost_window(state,signature['config'])
    if previous == signature:
        return False
    require(reviewed, 'Run configuration/source changed. For the reviewed selfplay-v2 source only, '
            'repeat with --resume-reviewed-source; otherwise use a fresh directory')
    unchanged = lambda s: {k: v for k, v in s.items() if k not in ('implementation', 'config')}
    require(unchanged(previous) == unchanged(signature),
            'Reviewed resume requires unchanged config, data/IL, opponents and learning contracts')
    from brass_ai.rust_backend.lab_shadow_config import approved as shadow_approved
    if shadow_approved(state,signature):return True
    approvals = expand_source_reviews(read(CONFIG_DIR / 'selfplay-resume-sources.json'))
    transitions = [e for e in approvals['transitions'] if e['from_implementation'] == previous['implementation']
                and e['to_implementation'] == signature['implementation']
                and e['learning_compatibility'] == digest(signature['compatibility'])]
    require(transitions, 'This self-play source transition has not been reviewed')
    config_ok = previous['config'] == signature['config']
    for transition in transitions:
        # An exact unchanged configuration needs no historical upgrade path.
        if config_ok:break
        if transition.get('context_evaluation_changes'):
            from .context_evaluation_config import compatible
            config_ok=compatible(previous['config'],signature['config'])
            if config_ok:break
        if transition.get('teacher_phase_changes'):
            from .teacher_phase_config import toggle_compatible
            config_ok=toggle_compatible(previous['config'],signature['config'])
            if config_ok:break
        if transition.get('local_scoring_changes'):
            from .local_scoring_adoption import compatible
            config_ok=compatible(state,signature['config'])
            if config_ok:break
        if transition.get('teacher_value_changes'):
            # Only this separately versioned opt-in block may vary. Explicit
            # reviewed continuation still rejects pending old collections and
            # preserves every unrelated optimizer/curriculum/search setting.
            from .config import teacher_value_config
            teacher_value_config(previous['config'].get('teacher_value'))
            teacher_value_config(signature['config'].get('teacher_value'))
            without=lambda c:{k:v for k,v in c.items() if k!='teacher_value'}
            config_ok |= without(previous['config'])==without(signature['config'])
            if config_ok:break
        changes = transition.get('config_changes', {})
        if all(previous['config'].get(k) == v['from'] for k, v in changes.items()):
            expected = dict(previous['config'], **{k: v['to'] for k, v in changes.items()})
            migrations=transition.get('config_migrations',([transition['config_migration']] if 'config_migration' in transition else []))
            from .config import (TIME_CONFIG_MIGRATION,time_budget_config,
                                 CHAMPION_MIX_CONFIG_MIGRATION,champion_mix_config,
                                 ARCHIVED_EARLY_RAIL_TIME_CONFIG_MIGRATION,archived_early_rail_time_budget_config,
                                 ARCHIVED_PHASE_TIME_CONFIG_MIGRATION,archived_phase_time_budget_config,
                                 ARCHIVED_TIME_CONFIG_MIGRATION,archived_time_budget_config)
            handlers={TIME_CONFIG_MIGRATION:time_budget_config,
                      CHAMPION_MIX_CONFIG_MIGRATION:champion_mix_config,
                      ARCHIVED_EARLY_RAIL_TIME_CONFIG_MIGRATION:archived_early_rail_time_budget_config,
                      ARCHIVED_PHASE_TIME_CONFIG_MIGRATION:archived_phase_time_budget_config,
                      ARCHIVED_TIME_CONFIG_MIGRATION:archived_time_budget_config}
            from .gae import CONFIG_MIGRATION as EV_MIGRATION,evidence_config
            handlers[EV_MIGRATION]=evidence_config
            from .gae import FLOOR_MIGRATION as GAE_FLOOR_MIGRATION,floor_options
            handlers[GAE_FLOOR_MIGRATION]=floor_options
            from .training_revision_g370 import MIGRATION as G370_MIGRATION,configure as g370_config
            handlers[G370_MIGRATION]=g370_config
            from .training_revision_g570 import MIGRATION as G570_MIGRATION,configure as g570_config
            handlers[G570_MIGRATION]=g570_config
            from .training_revision_g611 import MIGRATION as G611_MIGRATION,configure as g611_config
            handlers[G611_MIGRATION]=g611_config
            from .entropy_schedule import MIGRATION as ANNEAL_MIGRATION,reviewed_config as anneal_config
            handlers[ANNEAL_MIGRATION]=lambda c:anneal_config(c,state,signature['config'])
            from .lr_controller import THRESHOLD_MIGRATION,threshold_config
            if THRESHOLD_MIGRATION in migrations:
                require(state['iteration']>=560,'LR threshold hotfix starts from committed generation 560 or later')
            handlers[THRESHOLD_MIGRATION]=threshold_config
            from .lr_controller import CUT_MIGRATION,cut_config
            handlers[CUT_MIGRATION]=cut_config
            from .ppo_kl_control import MIGRATION as EXACT_KL_MIGRATION,configure as exact_kl_config
            handlers[EXACT_KL_MIGRATION]=exact_kl_config
            from .ppo_kl_control import SPARSE_MIGRATION,configure_sparse
            handlers[SPARSE_MIGRATION]=configure_sparse
            from .throughput_config import MIGRATION as THROUGHPUT_MIGRATION,configure as throughput_config
            handlers[THROUGHPUT_MIGRATION]=throughput_config
            from .training_revision_g1041 import MIGRATION as G1041_MIGRATION,configure as g1041_config
            handlers[G1041_MIGRATION]=lambda c:g1041_config(c,state)
            from .quality_config import CONFIG_MIGRATION as PFSP_MIGRATION,sampling_config
            handlers[PFSP_MIGRATION]=sampling_config
            from .config import INSOLVENCY_EVENT_CONFIG_MIGRATION,insolvency_event_config
            handlers[INSOLVENCY_EVENT_CONFIG_MIGRATION]=insolvency_event_config
            from .config import INSOLVENCY_010_CONFIG_MIGRATION,insolvency_010_config
            handlers[INSOLVENCY_010_CONFIG_MIGRATION]=insolvency_010_config
            from .config import INSOLVENCY_020_CONFIG_MIGRATION,insolvency_020_config
            handlers[INSOLVENCY_020_CONFIG_MIGRATION]=insolvency_020_config
            from .config import INSOLVENCY_040_CONFIG_MIGRATION,insolvency_040_config
            handlers[INSOLVENCY_040_CONFIG_MIGRATION]=insolvency_040_config
            from .config import INSOLVENCY_040_CAP100_CONFIG_MIGRATION,insolvency_040_cap100_config
            handlers[INSOLVENCY_040_CAP100_CONFIG_MIGRATION]=insolvency_040_cap100_config
            from .config import VP_CAP_CONFIG_MIGRATION,vp_cap_config
            handlers[VP_CAP_CONFIG_MIGRATION]=vp_cap_config
            from .value_phase import CONFIG_MIGRATION as PPG_MIGRATION,refined_options
            handlers[PPG_MIGRATION]=refined_options
            from .value_phase import INTERVAL_MIGRATION,interval_options
            from .gae import HEALTH_MIGRATION,health_options
            handlers[INTERVAL_MIGRATION]=interval_options
            handlers[HEALTH_MIGRATION]=health_options
            from .value_phase import DISABLE_MIGRATION,disabled_options
            handlers[DISABLE_MIGRATION]=disabled_options
            from .config import PPO_MICROBATCH_CONFIG_MIGRATION,ppo_microbatch_config
            handlers[PPO_MICROBATCH_CONFIG_MIGRATION]=ppo_microbatch_config
            from .config import THROUGHPUT_CONFIG_MIGRATION,throughput_config
            handlers[THROUGHPUT_CONFIG_MIGRATION]=throughput_config
            from .critic_data import FLOOR_MIGRATION,floor_config
            handlers[FLOOR_MIGRATION]=floor_config
            from .critic_data import FIXED_MIGRATION,fixed_config
            handlers[FIXED_MIGRATION]=fixed_config
            from .ppg_config import MIGRATION as PPG_REPLAY_MIGRATION,configure as configure_ppg_replay
            handlers[PPG_REPLAY_MIGRATION]=configure_ppg_replay
            from .ppg_config import SHORT_MIGRATION,short_options
            handlers[SHORT_MIGRATION]=short_options
            from .ppg_config import COVERAGE_MIGRATION,coverage_options
            handlers[COVERAGE_MIGRATION]=coverage_options
            from .ppg_config import FIXED_MIGRATION,fixed_options
            handlers[FIXED_MIGRATION]=fixed_options
            from .ppg_phasic import MIGRATION as PHASIC_MIGRATION,configure as phasic_config
            handlers[PHASIC_MIGRATION]=phasic_config
            from .dcpg_config import MIGRATION as DCPG_MIGRATION,configure as dcpg_config
            handlers[DCPG_MIGRATION]=dcpg_config
            from .dcpg_config import BETA_MIGRATION,beta_options
            handlers[BETA_MIGRATION]=beta_options
            from .dcpg_config import SIXTEEN_MIGRATION,sixteen_options
            handlers[SIXTEEN_MIGRATION]=sixteen_options
            from .dcpg_config import FAST_MIGRATION,fast_options
            handlers[FAST_MIGRATION]=fast_options
            from .ppg_g210 import MIGRATION as G210_MIGRATION,options as g210_options
            handlers[G210_MIGRATION]=g210_options
            from .ppg_g210 import LINEAR_MIGRATION,linear_options
            handlers[LINEAR_MIGRATION]=linear_options
            from .ppg_g210 import TWO_ITER_MIGRATION,two_iteration_options
            handlers[TWO_ITER_MIGRATION]=two_iteration_options
            from .ppg_g210 import EVERY_ITER_MIGRATION,every_iteration_options
            handlers[EVERY_ITER_MIGRATION]=every_iteration_options
            from .ppg_g210 import SHORT_MIGRATION as LOSS8_MIGRATION,short_options as loss8_options
            handlers[LOSS8_MIGRATION]=loss8_options
            from .training_revision_g1120 import MIGRATION as G1120_MIGRATION,configure as g1120_config
            handlers[G1120_MIGRATION]=g1120_config
            from .training_revision_g1120 import KL32_MIGRATION as G1120_KL32_MIGRATION,configure_kl32 as g1120_kl32_config
            handlers[G1120_KL32_MIGRATION]=g1120_kl32_config
            from .training_revision_g1320 import MIGRATION as G1320_MIGRATION,configure as g1320_config
            handlers[G1320_MIGRATION]=g1320_config
            from .training_revision_g1322 import MIGRATION as G1322_MIGRATION,configure as g1322_config
            handlers[G1322_MIGRATION]=g1322_config
            from .training_revision_g1324 import MIGRATION as G1324_MIGRATION,configure as g1324_config
            handlers[G1324_MIGRATION]=g1324_config
            from .training_revision_g1340 import MIGRATION as G1340_MIGRATION,configure as g1340_config
            handlers[G1340_MIGRATION]=g1340_config
            from .domino_config import MIGRATION as DOMINO_MIGRATION,configure as configure_domino
            handlers[DOMINO_MIGRATION]=lambda c:configure_domino(c,state,signature['config']['diversity']['mode'])
            from .exploration import FIXED_010_MIGRATION,fixed_010_config
            handlers[FIXED_010_MIGRATION]=fixed_010_config
            from .teacher_phase_config import MIGRATION as TEACHER_PHASE_MIGRATION,adopt as adopt_teacher_phase
            handlers[TEACHER_PHASE_MIGRATION]=adopt_teacher_phase
            from .training_revision_g850 import MIGRATION as G850_MIGRATION,configure as g850_config
            handlers[G850_MIGRATION]=lambda c:g850_config(c,rating_workers=signature['config'].get('rating_compute',{}).get('workers'))
            from .opening_objective import (MIGRATION as OPENING_MIGRATION,configure as configure_opening,
                ZERO_EXPLORATION_MIGRATION,zero_exploration)
            handlers[OPENING_MIGRATION]=configure_opening
            handlers[ZERO_EXPLORATION_MIGRATION]=zero_exploration
            from .v4_share import (MIGRATION as V4_SHARE_MIGRATION,configure as configure_v4_share,
                LEGACY_MIGRATION as OLD_V4_SHARE_MIGRATION,configure_legacy as configure_old_v4_share)
            handlers[V4_SHARE_MIGRATION]=configure_v4_share
            handlers[OLD_V4_SHARE_MIGRATION]=configure_old_v4_share
            from .panel_gates import MIGRATION as PANEL_MIGRATION,configure as configure_panels
            handlers[PANEL_MIGRATION]=configure_panels
            from .policy_anchor import MIGRATION as ANCHOR_MIGRATION,configure as configure_anchor
            handlers[ANCHOR_MIGRATION]=configure_anchor
            from .policy_observations import MIGRATION as OBSERVATIONS_MIGRATION,configure as observations_config
            handlers[OBSERVATIONS_MIGRATION]=observations_config
            from .exploration import MIGRATION as EXPLORATION_MIGRATION,continuation_config
            handlers[EXPLORATION_MIGRATION]=continuation_config
            from .exploration import FROZEN_MIGRATION,frozen_config
            handlers[FROZEN_MIGRATION]=frozen_config
            from .exploration import GROUP_FLOOR_MIGRATION,group_floor_config
            handlers[GROUP_FLOOR_MIGRATION]=group_floor_config
            from .exploration import ANCHOR_FLOOR_MIGRATION,anchor_floor_config
            handlers[ANCHOR_FLOOR_MIGRATION]=lambda c:anchor_floor_config(c,state)
            from .exploration import HIGH_BRANCH_MIGRATION,high_branch_config
            handlers[HIGH_BRANCH_MIGRATION]=high_branch_config
            from .exploration import LOW_BRANCH_MIGRATION,low_branch_config
            handlers[LOW_BRANCH_MIGRATION]=low_branch_config
            from .entropy_schedule import AUTO_MIGRATION,automatic_config
            handlers[AUTO_MIGRATION]=automatic_config
            applicable=True
            for migration in migrations:
                require(migration in handlers,'Unknown reviewed configuration migration')
                try:expected=handlers[migration](expected)
                except (ValueError,KeyError):
                    # Reviews are alternative exact paths, often with different
                    # source-recipe prerequisites. An inapplicable path cannot
                    # mask a later applicable review or weaken final equality.
                    applicable=False;break
            if not applicable:continue
            if transition.get('teacher_value_changes'):
                expected.pop('teacher_value',None)
                if 'teacher_value' in signature['config']:expected['teacher_value']=signature['config']['teacher_value']
            if transition.get('teacher_phase_changes'):
                from .teacher_phase_config import toggle_compatible
                config_ok |= toggle_compatible(expected,signature['config'])
            config_ok |= expected == signature['config']
    require(config_ok, 'Reviewed resume requires unchanged config except explicitly pinned review changes')
    require(state['iteration'] > 0, 'Reviewed continuation requires a committed PPO generation')
    return True


def load_resume(root, run, state, signature, *, device='cpu', reviewed=False, diagnostic_fork=None):
    """Read/verify everything before altering state or starting collection."""
    changed = check_signature(state, signature, reviewed)
    run_origin=run
    resolve=lambda p:safe(run,p)
    if diagnostic_fork is not None:
        from brass_ai.rust_backend.lab_continuation import DiagnosticFork
        require(type(diagnostic_fork) is DiagnosticFork,'Invalid diagnostic continuation capability')
        run_origin=diagnostic_fork.authorize(root,run,state,signature)
        resolve=diagnostic_fork.resolve
    for entry in state['history']:
        safe(run_origin, project_path(root, entry['path']))
    entry = state['history'][-1]
    path = resolve(project_path(root, entry['path']))
    require(sha(path) == entry['sha256'], 'Snapshot changed')
    model, raw = load_checkpoint(path, device=device)
    from .utility import reward_spec,reviewed_reward_upgrade
    from brass_ai.learning.utility_model import utility_config
    expected=ModelConfig.preset(signature['config']['model_size'])
    target_reward=reward_spec(signature['config'])
    width=signature['config'].get('utility_hidden',32)
    architecture_ok=model.config in (expected,utility_config(expected,target_reward,hidden=width))
    upgrading=reviewed_reward_upgrade(getattr(model.config,'utility',None),target_reward)
    if upgrading:
        require(model.config==utility_config(expected,model.config.utility,hidden=width),'Reward upgrade architecture differs')
        # The original reward must be bound either to the reviewed source we
        # are leaving or to an exact, pinned transition on this same checkpoint.
        known={digest(state['signature']):state['signature']}
        for transition in reversed(state.get('source_transitions',[])):
            target=known.get(transition['to_signature'])
            if target is None or transition['checkpoint']!=entry:continue
            origin=transition['from_signature']
            check_signature(dict(state,signature=origin),target,reviewed=True)
            known[digest(origin)]=origin
        architecture_ok=any(reward_spec(s['config'])==model.config.utility for s in known.values())
        require(architecture_ok,'Checkpoint reward upgrade has no reviewed origin')
        model._reviewed_cap_upgrade=True
    require(architecture_ok and raw['training'].get('fresh_run') and project_path(root, raw['training']['fresh_run']) == run_origin,
            "Resume must use this run's residual checkpoint")
    require(raw['model_id'] == entry['model_id'] and raw['step'] == entry['generation'] == state['iteration'],
            'Resume checkpoint generation/model identity differs')
    bound = raw['training'].get('signature') == digest(state['signature'])
    # A restart after the atomic source transition, before its first new PPO
    # commit, still has the original checkpoint. Accept only that exact binding.
    if not bound:
        bindings={raw['training'].get('signature')}
        targets={digest(s):s for s in [state['signature']]+[t['from_signature'] for t in state.get('source_transitions',[])]}
        for transition in state.get('source_transitions', []):
            if transition['checkpoint']==entry and digest(transition['from_signature']) in bindings:
                target=targets.get(transition['to_signature'])
                require(target is not None,'Missing source-transition target')
                check_signature(dict(state,signature=transition['from_signature']),target,reviewed=True)
                bindings.add(transition['to_signature'])
        bound=digest(state['signature']) in bindings
    initial = (state['iteration'] == 0 and raw['training'].get('mode') == 'step5-fresh-residual-initial')
    require(bound or initial, 'Checkpoint is not bound to this run signature')
    if changed:
        # A collection-changing upgrade cannot mix old partial work. The exact
        # reviewed shadow measurement extension keeps the same frozen jobs and
        # provenance; leave their normal cold validation/recovery in place.
        from brass_ai.rust_backend.lab_shadow_config import preserves_pending
        pending = safe(run, run / f"iteration-{state['iteration']:04d}")
        require(not pending.exists() or (pending.is_dir() and
                (not any(pending.iterdir()) or preserves_pending(state,signature))),
                f'Uncommitted iteration at {pending}; finish/recover it with the previous source before upgrading')
        output = safe(run, run / f"generation-{state['iteration'] + 1:04d}.pt")
        require(not list(run.glob(output.name+'*')), f'Uncommitted checkpoint at {output}; recover it before upgrading')
        # Old full history may already be retired; only the live population and
        # evaluation anchor must still be present. Latest snapshot checked above.
        verified = {entry['path']}
        frozen_entries=state.get('population', []) + [state['evaluation_anchor']]
        if state.get('champion') is not None:frozen_entries.append(state['champion'])
        if 'champion_mix' in state:frozen_entries.extend(state['champion_mix'][k] for k in ('anchor','previous'))
        for frozen in frozen_entries:
            if frozen['path'] in verified:
                continue
            path = resolve(project_path(root, frozen['path']))
            require(sha(path) == frozen['sha256'], 'Live opponent/evaluation checkpoint changed')
            verified.add(frozen['path'])
    if (getattr(model.config,'utility',None) is not None and raw['training'].get('signature')!=digest(signature)
            and not teacher_receipt_preserved(state,signature,raw,entry)
            and not entropy_receipt_preserved(state,signature,raw,entry)
            and not ppo_probe_receipt_preserved(state,signature,raw,entry)
            and not throughput_receipt_preserved(state,signature,raw,entry)
            and not gae_floor_receipt_preserved(state,signature,raw,entry)
            and not evaluation_receipt_preserved(state,signature,raw,entry)):
        # The old receipt can predate a post-calibration policy/distillation
        # update. A reviewed source transition preserves its weights and Adam,
        # but does not certify its leaf evaluator under the repaired pipeline.
        # Replace (rather than mutate) the receipt shared with raw checkpoint
        # metadata. This also covers a restart before the first new PPO commit.
        model.utility_calibration=dict(ready=False,reward_id=digest(model.config.utility),
            version='reviewed-source-utility-calibration/1.0.0',
            reason='Reviewed source continuation requires fresh ordinary utility calibration',
            checkpoint_signature=raw['training'].get('signature'),current_signature=digest(signature))
    return model, raw, changed


def throughput_receipt_preserved(state,signature,raw,entry):
    """Reviewed execution changes do not reset a calibrated critic."""
    from .throughput_config import configure
    from .ppo_kl_control import configure_sparse
    known={digest(state['signature']):state['signature']}
    for transition in reversed(state.get('source_transitions',[])):
        if transition['checkpoint']==entry and transition['to_signature'] in known:
            known[digest(transition['from_signature'])]=transition['from_signature']
    before=known.get(raw['training'].get('signature'))
    if before is None:return False
    without=lambda s:{k:v for k,v in s.items() if k not in ('config','implementation')}
    if without(before)!=without(signature):return False
    options=[before['config']]
    try:options+=[configure(before['config']),configure_sparse(before['config']),configure(configure_sparse(before['config']))]
    except (ValueError,KeyError,TypeError):return False
    # The g1041 recipe changes future table exposure and beta feedback, not
    # critic targets/reward or stored weights. Require its exact review too.
    from .training_revision_g1041 import configure as g1041_config
    try:options.append(g1041_config(before['config'],state))
    except (ValueError,KeyError,TypeError):pass
    from .ppg_g210 import two_iteration_options
    try:options.append(two_iteration_options(before['config']))
    except (ValueError,KeyError,TypeError):pass
    from .ppg_g210 import every_iteration_options
    try:options.append(every_iteration_options(before['config']))
    except (ValueError,KeyError,TypeError):pass
    if signature['config'] not in options:return False
    return any(e.get('preserve_throughput_calibration') is True and
        e['from_implementation']==before['implementation'] and e['to_implementation']==signature['implementation'] and
        e['learning_compatibility']==digest(signature['compatibility'])
        for e in expand_source_reviews(read(CONFIG_DIR/'selfplay-resume-sources.json'))['transitions'])


def ppo_probe_receipt_preserved(state,signature,raw,entry):
    """A pinned observation-only PPO change leaves critic calibration intact."""
    from .ppo_kl_control import configure_sparse
    known={digest(state['signature']):state['signature']}
    for transition in reversed(state.get('source_transitions',[])):
        if transition['checkpoint']==entry and transition['to_signature'] in known:
            known[digest(transition['from_signature'])]=transition['from_signature']
    before=known.get(raw['training'].get('signature'))
    if before is None:return False
    without=lambda s:{k:v for k,v in s.items() if k not in ('config','implementation')}
    if without(before)!=without(signature):return False
    try:expected=configure_sparse(before['config'])
    except (ValueError,KeyError,TypeError):return False
    if signature['config']!=expected:return False
    return any(e.get('preserve_ppo_probe_calibration') is True and
        e['from_implementation']==before['implementation'] and e['to_implementation']==signature['implementation'] and
        e['learning_compatibility']==digest(signature['compatibility'])
        for e in expand_source_reviews(read(CONFIG_DIR/'selfplay-resume-sources.json'))['transitions'])


def entropy_receipt_preserved(state,signature,raw,entry):
    """Same-source entropy toggles do not invalidate an unchanged critic reward."""
    from .entropy_schedule import KEY,reviewed_config
    from .utility import reward_spec
    known={digest(state['signature']):state['signature']}
    for transition in reversed(state.get('source_transitions',[])):
        if transition['checkpoint']==entry and transition['to_signature'] in known:
            known[digest(transition['from_signature'])]=transition['from_signature']
    before=known.get(raw['training'].get('signature'))
    if before is None or before['implementation']!=signature['implementation'] or \
            reward_spec(before['config'])!=reward_spec(signature['config']) or KEY not in before['config']['update']:
        return False
    if before['config']==signature['config']:return True
    try:reviewed_config(before['config'],state,signature['config'])
    except (ValueError,KeyError,TypeError):return False
    return True


def gae_floor_receipt_preserved(state,signature,raw,entry):
    """An explicitly reviewed actor-only lambda change leaves critic calibration valid."""
    from .gae import floor_options,TRAINED_CONTRACT,FLOOR_CONTRACT,DIRECT_095_CONTRACT
    known={digest(state['signature']):state['signature']}
    for transition in reversed(state.get('source_transitions',[])):
        if transition['checkpoint']==entry and transition['to_signature'] in known:
            known[digest(transition['from_signature'])]=transition['from_signature']
    before=known.get(raw['training'].get('signature'))
    if before is None:return False
    contract=before['config'].get('advantage',{}).get('contract')
    if contract not in (TRAINED_CONTRACT,FLOOR_CONTRACT,DIRECT_095_CONTRACT):return False
    if {k:v for k,v in before.items() if k not in ('implementation','config')}!={k:v for k,v in signature.items() if k not in ('implementation','config')}:return False
    flags=[]
    if contract in (TRAINED_CONTRACT,FLOOR_CONTRACT) and signature['config'] in (before['config'],floor_options(before['config'])):
        flags.append('preserve_gae_calibration')
    if contract in (FLOOR_CONTRACT,DIRECT_095_CONTRACT):
        from .training_revision_g370 import configure
        from .trained_startup import enabled
        if enabled(before['config']) and 'v4_history' not in before['config'] and signature['config'] in (before['config'],configure(before['config'])):
            flags.append('preserve_g370_calibration')
        from .training_revision_g570 import configure as g570_config
        if enabled(before['config']) and before['config']['advantage']['contract']==DIRECT_095_CONTRACT:
            # Older migrations are alternatives, not recipes to reapply to a
            # newer signed config (e.g. g611 has a different epsilon/PPG pair).
            try:matched=signature['config']==before['config'] or signature['config']==g570_config(before['config'])
            except (ValueError,KeyError):matched=False
            if matched:flags.append('preserve_g570_calibration')
            from .training_revision_g611 import configure as g611_config
            try:matched=signature['config']==g611_config(before['config'])
            except (ValueError,KeyError):matched=False
            if matched:flags.append('preserve_g611_calibration')
    return any(any(e.get(flag) is True for flag in flags) and e['from_implementation']==before['implementation']
        and e['to_implementation']==signature['implementation'] and e['learning_compatibility']==digest(signature['compatibility'])
        for e in expand_source_reviews(read(CONFIG_DIR/'selfplay-resume-sources.json'))['transitions'])


def evaluation_receipt_preserved(state,signature,raw,entry):
    """Explicitly reviewed evaluation-only paths preserve utility calibration too."""
    from .context_evaluation_config import compatible
    known={digest(state['signature']):state['signature'],digest(signature):signature}
    for transition in reversed(state.get('source_transitions',[])):
        if transition['checkpoint']==entry and transition['to_signature'] in known:
            known[digest(transition['from_signature'])]=transition['from_signature']
    before=known.get(raw['training'].get('signature'))
    if before is None:return False
    approvals=expand_source_reviews(read(CONFIG_DIR/'selfplay-resume-sources.json'))['transitions']
    def allowed(a,b):
        if a==b:return True
        return ({k:v for k,v in a.items() if k not in ('config','implementation')}==
                {k:v for k,v in b.items() if k not in ('config','implementation')} and compatible(a['config'],b['config']) and
                any(e.get('context_evaluation_changes') and e.get('preserve_evaluation_calibration') and
                    e['from_implementation']==a['implementation'] and
                    e['to_implementation']==b['implementation'] and e['learning_compatibility']==digest(b['compatibility']) for e in approvals))
    if allowed(before,signature):return True
    reached={digest(before)}
    for transition in state.get('source_transitions',[]):
        a=transition['from_signature'];b=known.get(transition['to_signature'])
        if transition['checkpoint']==entry and digest(a) in reached and b is not None and allowed(a,b):reached.add(digest(b))
    return digest(state['signature']) in reached and allowed(state['signature'],signature)


def teacher_receipt_preserved(state,signature,raw,entry):
    """Only exact mode/share toggles, including a crash before the next checkpoint.

    A source/reward change anywhere between the checkpoint and requested recipe
    still resets readiness. Never infer permission from equal model weights.
    """
    from .teacher_phase_config import mode_only_signature
    from brass_ai.rust_backend.lab_shadow_config import signature_transition
    compatible=lambda a,b:mode_only_signature(a,b) or signature_transition(a,b)
    origin=raw['training'].get('signature')
    known={digest(state['signature']):state['signature']}
    for transition in reversed(state.get('source_transitions',[])):
        if transition['checkpoint']==entry and transition['to_signature'] in known:
            known[digest(transition['from_signature'])]=transition['from_signature']
    before=known.get(origin)
    if before is None or not compatible(before,signature):return False
    safe_bindings={origin}
    for transition in state.get('source_transitions',[]):
        if transition['checkpoint']!=entry:continue
        old=transition['from_signature'];target=known.get(transition['to_signature'])
        if digest(old) in safe_bindings and target is not None and compatible(old,target):
            safe_bindings.add(transition['to_signature'])
    return digest(state['signature']) in safe_bindings


def evaluation_directory(root, run, state, name):
    """Keep old evaluation evidence intact across an approved source change.

    A committed learner can still have an interrupted or unpublished screen.
    Its old spec must not be silently relabeled with the current implementation,
    nor should it prevent the checkpoint from continuing after a reviewed fix.
    Use a deterministic fresh namespace; the caller still verifies every other
    field of its normal evaluation specification before collecting/reusing data.
    """
    require(isinstance(name,str) and name not in ('','.','..') and Path(name).name==name,
            'Expected a single evaluation directory name')
    return evidence_directory(root,run,state,run/'evaluations'/name)


def evidence_directory(root,run,state,directory):
    """Isolate pending evaluation evidence after a verified source transition.

    Rating slots use the same guard as monitor/champion screens. Matching
    sources still pass through their normal immutable specification checks.
    """
    directory=safe(run,directory)
    spec=safe(run,directory/'spec.json')
    if not spec.is_file():return directory
    previous=read(spec);current=implementation_id()
    if previous.get('implementation')==current:return directory
    signature=state['signature']
    require(signature['implementation']==current,'Evaluation run has not adopted the current reviewed source')
    # Revalidate actual recorded transitions against pinned review receipts.
    # Several source upgrades can occur before a pending screen is retried.
    known={digest(signature):signature}
    for transition in reversed(state.get('source_transitions',[])):
        target=known.get(transition['to_signature'])
        if target is None:continue
        origin=transition['from_signature']
        check_signature(dict(state,signature=origin),target,reviewed=True)
        known[digest(origin)]=origin
    require(previous.get('implementation') in {s['implementation'] for s in known.values()},
            'Existing evaluation source is not in this run\'s reviewed transition history')
    return safe(run,directory.with_name(f'{directory.name}-source-{current[:16]}'))


def prepare_opponent_pool(root,run,state,raw,config,source_changed=False):
    """Bind either the generation's pool or its exact atomic migration receipt."""
    from . import quality_pool,pfsp_pool,pool_distinctness
    pool=state['quality_pool'];quality_pool.validate_state(pool,pool['config'],state['iteration'])
    actual=quality_pool.state_digest(pool);bound=raw['training'].get('quality_pool_digest')
    from .pool_readmission import replayed
    # g7160: a readmission on the committed checkpoint is replayed from its own backup (pool_readmission).
    if actual!=bound and not replayed(root,run,state,bound,actual):
        matches=[t for t in state.get('source_transitions',[]) if t['checkpoint']==state['history'][-1]
            and t.get('opponent_pool_migration',{}).get('from_digest')==bound
            and t['opponent_pool_migration']['to_digest']==actual]
        require(matches,'Opponent pool state differs from the committed checkpoint')
        for t in matches:
            backup=read(safe(run,run/t['backup']))
            require(digest(backup['signature'])==digest(t['from_signature']) and
                quality_pool.state_digest(backup['quality_pool'])==bound and
                (backup['iteration'],backup['games_done'])==(state['iteration'],state['games_done']),
                'PFSP source transition backup differs')
            if t['opponent_pool_migration'].get('contract')=='domino-adoption/1.0.0':
                from .domino_adoption import pool_transition
                migrated,receipt=pool_transition(backup['quality_pool'])
            elif t['opponent_pool_migration'].get('contract')=='v4-history-pool-adoption/1.0.0':
                from .v4_history import migrate as migrate_v4
                transition=t['opponent_pool_migration']
                migrated,receipt=migrate_v4(backup['quality_pool'],dict(v4_history=transition['config']),transition['policies'])
            elif t['opponent_pool_migration'].get('contract')==pool_distinctness.MIGRATION:
                migrated,receipt=pool_distinctness.migrate(backup['quality_pool'],pool['config'],state['iteration'],state['games_done'])
            elif t['opponent_pool_migration'].get('contract')==pool_distinctness.RESIZE:
                migrated,receipt=pool_distinctness.resize(backup['quality_pool'],pool['config'],state['iteration'],state['games_done'])
            elif t['opponent_pool_migration'].get('contract')==pool_distinctness.TRIM:
                migrated,receipt=pool_distinctness.trim(root,backup['quality_pool'],pool['config'],state['iteration'],
                    state['games_done'],backup.get('ratings'))
            else:migrated,receipt=pfsp_pool.migrate(backup['quality_pool'],pool['config'],state['iteration'],state['games_done'])
            require(receipt==t['opponent_pool_migration'] and quality_pool.state_digest(migrated)==actual,
                'PFSP source transition cannot be reproduced')
    if pool['config']==config['opponent_pool']:
        if pfsp_pool.pfsp(pool):require(pool['games_done']==state['games_done'],'PFSP ordinary progress differs')
        from .domino_config import enabled
        if enabled(config) and not enabled(state['signature']['config']):
            require(source_changed,'DOMiNO context sampling requires reviewed adoption')
            from .domino_adoption import pool_transition
            return pool_transition(pool)
        if 'v4_history' in config:
            from .v4_history import migrate as migrate_v4,policies
            require('v4_history' in pool or source_changed,'V4 pool adoption requires reviewed continuation')
            return migrate_v4(pool,config,policies(root,config))
        return pool,None
    require(source_changed,'Opponent sampling changes require a reviewed source/config transition')
    if pool_distinctness.configured(pool['config']) and 'protect_top_rated' in pool['config']['evict']:
        # g6690: the capacity goes up; membership unchanged, the pool grows by admission.
        return pool_distinctness.resize(pool,config['opponent_pool'],state['iteration'],state['games_done'])
    if pool_distinctness.configured(config['opponent_pool']) and pool_distinctness.configured(pool['config']):
        # g6430: v4 leaves the pool and the eviction rule trims it to the new capacity; PL top-3 members protected.
        return pool_distinctness.trim(root,pool,config['opponent_pool'],state['iteration'],state['games_done'],
            state.get('ratings'))
    if pool_distinctness.configured(config['opponent_pool']):
        # g6370: the IL member leaves; admission by self-play distinctness and PL strength.
        return pool_distinctness.migrate(pool,config['opponent_pool'],state['iteration'],state['games_done'])
    return pfsp_pool.migrate(pool,config['opponent_pool'],state['iteration'],state['games_done'])


def commit_transition(run, state, signature,*,opponent_pool=None,pool_migration=None,local_scoring_adoption=None,domino_adoption=None):
    """Call only after restoring Adam and RNG successfully, under the run lock."""
    if local_scoring_adoption is not None and 'local_scoring_adoption' in state:
        # Before the first companion checkpoint, prepare() reuses the durable
        # adoption receipt to restore the old full checkpoint. A subsequent
        # source fix may publish a new signature, but must not replace or reset
        # that receipt (including cleanup progress and the original PPG clock).
        require(state['local_scoring_adoption']==local_scoring_adoption,
                'Local scoring adoption receipt differs; existing adoption cannot be replaced')
    from .v4_share import migrate_state
    share,share_migration=migrate_state(state,signature['config'])
    previous = copy.deepcopy(state)
    backup = safe(run, run / f"state-before-source-{digest(previous['signature'])[:16]}-{state['iteration']:04d}.json")
    if backup.exists():
        require(read(backup) == previous, 'Source transition backup differs')
    else:
        write_json(backup, previous)
    updated = copy.deepcopy(state)
    updated.setdefault('source_transitions', []).append(dict(
        from_signature=previous['signature'], to_signature=digest(signature),
        checkpoint=copy.deepcopy(state['history'][-1]), iteration=state['iteration'],
        games_done=state['games_done'], backup=backup.name,
        config_changes={k:dict(before=previous['signature']['config'].get(k),after=v)
                        for k,v in signature['config'].items() if previous['signature']['config'].get(k)!=v}))
    updated['signature'] = signature
    from brass_ai.rust_backend.lab_shadow_config import rebind_backend
    rebind_backend(previous,updated)
    from .entropy_schedule import automatic_receipt
    reward_transition=automatic_receipt(signature['config'],previous)
    if reward_transition is not None:
        updated['source_transitions'][-1]['automatic_reward_step']=reward_transition
    if domino_adoption is not None:
        require('domino_adoption' not in updated or updated['domino_adoption']==domino_adoption,'DOMiNO adoption differs')
        updated['domino_adoption']=copy.deepcopy(domino_adoption)
    if local_scoring_adoption is not None and 'local_scoring_adoption' not in updated:
        updated['local_scoring_adoption']=copy.deepcopy(local_scoring_adoption)
    if share_migration is not None:
        updated['v4_share_gate']=share
        updated['source_transitions'][-1]['v4_share_migration']=share_migration
    if pool_migration is not None:
        from .quality_pool import state_digest
        require(opponent_pool is not None and state_digest(previous['quality_pool'])==pool_migration['from_digest']
            and state_digest(opponent_pool)==pool_migration['to_digest'],'PFSP transition pool binding differs')
        updated['quality_pool']=copy.deepcopy(opponent_pool)
        updated['source_transitions'][-1]['opponent_pool_migration']=copy.deepcopy(pool_migration)
    from .config import TIME_CONFIG_MIGRATION,time_budget_config
    if signature['config']==time_budget_config(previous['signature']['config']):
        updated['source_transitions'][-1]['config_migration']=TIME_CONFIG_MIGRATION
    from .config import CHAMPION_MIX_CONFIG_MIGRATION,champion_mix_config
    if (champion_mix_config(previous['signature']['config'])!=previous['signature']['config'] and
            signature['config']==champion_mix_config(time_budget_config(previous['signature']['config']))):
        updated['source_transitions'][-1]['config_migration']=CHAMPION_MIX_CONFIG_MIGRATION
    from .curriculum import activate_boost
    activate_boost(updated,signature['config'])
    if 'legacy_boost' in updated and 'legacy_boost' not in previous:
        updated['source_transitions'][-1]['legacy_boost']=copy.deepcopy(updated['legacy_boost'])
    old_interval=previous['signature']['config']['search_every_games']
    interval=signature['config']['search_every_games']
    if interval and interval!=old_interval:
        warmup=signature['config']['search_ready_games'];done=state['games_done']
        # Adopt the denser future cadence without replaying past allocations or
        # resetting the warm-up. An already overdue reservation stays due.
        future=warmup if done<warmup else warmup+((done-warmup)//interval+1)*interval
        updated['next_search_games']=min(state['next_search_games'],future)
        updated['source_transitions'][-1]['search_schedule']=dict(
            before=state['next_search_games'],after=updated['next_search_games'])
    write_json(safe(run, run / 'state.json'), updated)
    print(f"Reviewed same-run continuation: generation {state['iteration']}, {state['games_done']} games; "
          'checkpoint, Adam/RNG, population and schedule counters preserved', flush=True)
    changes=updated['source_transitions'][-1]['config_changes']
    if changes:
        print(f'Reviewed configuration changes: {changes}',flush=True)
    return updated
