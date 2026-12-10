"""Recovery league: immutable rounds, BC-compatible weights, persistent curriculum counters."""
from collections import Counter
import copy
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import time

from brass_ai.learning.search_value import ordinary_parameters
import torch

from brass_ai.bank import admission,read,sha
from brass_ai.learning.checkpoint import load_checkpoint,save_checkpoint,resume_optimizer
from brass_ai.learning.contracts import compatibility,digest,project_path,require
from brass_ai.learning.paths import bound_reference
from brass_ai.learning.model import ModelConfig
from brass_ai.step5.league import write_json,seeds_for,implementation_id
from .config import validate_config
from .demonstrations import load_dataset
from .diagnostics import summarize
from .execution import ActorPool,neural_spec
from .inference import InferenceService
from .ingress import load_collection,reader_pool
from .telemetry import environment,iteration_utilization
from .updates import ppo_update,rehearsal_dataset
from .teacher_collection import collect_due
from .curriculum import activate_boost,boost_window,boost_report,curriculum_report
from .utility import migrate,reward_spec
from . import critic_data,policy_observations


class Behavior:
    def __init__(self,identity,exploration,settings=None):
        self.evaluator=type('Identity',(),{'model_id':identity})()
        self.exploration,self.temperature=exploration,1.0
        self.exploration_version=(settings or {}).get('version',2)
        self.opening=(settings or {}).get('opening')
        self.raw_entropy=(settings or {}).get('raw_entropy',False)
        self.entropy_alphas=(settings or {}).get('alphas')
        self.entropy_schedule=(settings or {}).get('entropy_schedule')
        self.policy_id=neural_spec(identity,exploration,'mixed',version=self.exploration_version,opening=self.opening)['policy_id']


def finish_training_diagnostics(model,phases,local_scoring,*,generation=None,hold=None):
    """Materialize the small report before releasing its iteration datasets (to ``hold``, when given)."""
    report=None
    if local_scoring is not None:
        report=local_scoring.report()
        if local_scoring.active:
            from .local_scoring_auxiliary import diagnostics_schedule
            schedule=diagnostics_schedule(local_scoring.generation+1 if generation is None else generation)
            if schedule['measured']:
                require(phases is not None and phases.critic_dataset is not None,
                        'Local scoring diagnostics require the live critic dataset before release')
                report['heldout']=dict(local_scoring.diagnostics(model,phases.critic_dataset,phases.heldout_ids),**schedule)
            else:report['heldout']=dict(schedule,reason='not_due',seconds=0.)
    if phases is not None:
        dropped=phases.release()
        if hold is not None:hold(*dropped)  # g7972: freed during the next collection (collection_gc.Deferred)
    return report


def train(root,run_path,config,*,iterations=1,device='cpu',initial=None,mono=None,from_run=None,imitation_run=None,resume_reviewed_source=False,inference_devices=None,expected_generation=None,fresh=False,il_kl_probe_from_run=None):
    from .retention import owned,run_lock
    from .collector_runtime import from_config,recipe,scope,validate_teacher_budget
    runtime=from_config(config)
    validate_teacher_budget(config,runtime.get('native_inference'))
    config=recipe(config)
    _,run=owned(root,run_path)
    require(not (run/'diagnostic-fork.json').exists() and not (run.parent/'diagnostic-fork.json').exists(),
            'B03 diagnostic forks require the explicit restoration interface; ordinary training cannot adopt their path map')
    with run_lock(run),scope(runtime):
        require(not fresh or not (run/'state.json').exists(),'--fresh requires a new run; existing progress will not be overwritten')
        require_start_generation(run,expected_generation)
        if 'rehearsal_sampling' in config:
            from .rehearsal_window import cleanup
            cleanup(root,run)
        from .automatic_training import run as run_stages
        return run_stages(Path(root),run_path,config,runner=_train,iterations=iterations,device=device,initial=initial,mono=mono,from_run=from_run,imitation_run=imitation_run,resume_reviewed_source=resume_reviewed_source,inference_devices=inference_devices,il_kl_probe_from_run=il_kl_probe_from_run)


def require_start_generation(run,expected):
    if expected is None:return
    require(type(expected) is int and expected>=0,'Invalid expected generation')
    path=run/'state.json'
    require(path.is_file() and read(path)['iteration']==expected,
            f'Expected committed generation {expected}; refusing to start from a different checkpoint')


def imitation_handoff(root,run,imitation_run):
    """The completed IL a self-play run starts from: (model, origin) for a new run, (None, the committed origin) when
    the run resumes.

    g5685: a resumed run does not walk its IL lineage again. That walk re-hashed the BC runs and their IL replay
    dataset (artifacts/il-replay, deleted on the lab), which the run used only at generation 0: the IL weights seeded
    it, the dataset's validation positions built the fixed IL-KL probe now kept in the run (il-kl/, bound by
    state.il_kl_limit.probe), and rehearsal from it is off (rehearsal_weight 0). The origin was verified when the run
    started and is signed in state.signature; the caller still binds it to the config's imitation_checkpoint."""
    state_path=run/'state.json'
    if state_path.is_file():
        origin=read(state_path)['signature'].get('imitation_source')
        require(type(origin) is dict and project_path(root,origin['bc_run'])==project_path(root,imitation_run),
                'Resuming needs the committed imitation source of --imitation-run')
        return None,copy.deepcopy(origin)
    from .demonstrations import completed_imitation
    return completed_imitation(root,imitation_run)


def _train(root,run_path,config,*,iterations=1,device='cpu',initial=None,mono=None,from_run=None,imitation_run=None,resume_reviewed_source=False,inference_devices=None,il_kl_probe_from_run=None):
    from .config import time_budget_config,champion_mix_config,latest_model_recipe,quality_selfplay_recipe
    from .gae import evidence_config
    from .inference import validate_inference_devices
    inference_devices=validate_inference_devices(inference_devices,device)
    config=evidence_config(champion_mix_config(time_budget_config(config)))
    root=Path(root).resolve();run=project_path(root,run_path);validate_config(config)
    observations_off=policy_observations.enabled(config)
    # B04 has an explicit native collector/barrier. B05/B07 must qualify the
    # next committed update/canary before exposing it to the production trainer.
    from brass_ai.rust_backend.lab_shadow_config import is_active
    from brass_ai.rust_backend.lab_teacher_activation import is_on,authorize,annealing
    require(config.get('teacher_phase',{}).get('mode','off')=='off' or is_active(config),
            'Teacher on-mode requires the reviewed qualified 32-table recipe')
    quality=quality_selfplay_recipe(config)
    if quality and config['rating']['enabled']:
        from .ratings import check_dependencies
        check_dependencies()
        try:import matplotlib
        except ImportError as error:raise ValueError('Strength plots need matplotlib; install requirements-step5.txt') from error
    from brass_ai.learning.model import ARCHITECTURE,PARAMETER_LIMIT
    require((config['architecture'],config['parameter_limit'])==(ARCHITECTURE,PARAMETER_LIMIT),
            f'Fresh grouped training requires {ARCHITECTURE} and parameter limit {PARAMETER_LIMIT}; use feature-engineering.py configure')
    require(iterations>0 and not(initial and from_run),'Invalid recovery initialization')
    require(initial is None and from_run is None,'Fresh residual workflow forbids previous checkpoint/run imports')
    bc_model=bc_origin=None
    if latest_model_recipe(config):
        require(imitation_run is not None,'Latest-model recipe requires the pinned completed --imitation-run')
    if imitation_run is not None:
        require(config['imitation']['manifest'] is None,'Use --imitation-run OR in-run imitation, not both')
        bc_model,bc_origin=imitation_handoff(root,run,imitation_run)
        if latest_model_recipe(config):
            bound_reference(root,bc_origin,config['imitation_checkpoint'],('bc_run','path','manifest'))
        require(project_path(root,imitation_run)!=run,'Self-play needs its own run directory')
        require(bc_model is None or bc_model.config==ModelConfig.preset(config['model_size']),
                'BC and self-play architecture differ')
        config=copy.deepcopy(config)
        if config['rehearsal_manifest'] is None:config['rehearsal_manifest']=bc_origin['manifest']
        require(project_path(root,config['rehearsal_manifest'])==project_path(root,bc_origin['manifest']),
                'Self-play rehearsal must use the completed imitation dataset')
    revised=True
    torch.set_num_threads(config['threads'])
    pool=read(root/'training/opponents/pool.json');profiles=sorted(pool['training'])
    for p in profiles: admission(root,p,'training')
    from .legacy_search import legacy_spec
    from .config import v4_search_enabled
    teacher_specs={p:legacy_spec(root,p,config.get('legacy_budget')) for p in profiles}
    # Keep the admitted demonstration/teacher bindings stable for existing IL
    # origins. The optional RL-only variant is bound by config AND each job's
    # policy spec; it does not relabel the qualified frozen bank or old data.
    opponent_specs={p:legacy_spec(root,p,config.get('legacy_budget'),
        search_free=not v4_search_enabled(config),
        work_budget=config.get('legacy_opponent_work_budget')) for p in profiles}
    fast_specs={p:legacy_spec(root,p,config['legacy_budget'],search_free=True,
        work_budget=config['legacy_opponent_work_budget']) for p in profiles}
    signature=dict(config=config,compatibility=compatibility(),implementation=implementation_id(),legacy_pool=pool['training'],teachers=teacher_specs)
    if bc_origin:signature['imitation_source']=bc_origin
    state_path=run/'state.json'
    require(il_kl_probe_from_run is None or (not state_path.exists() and bc_origin is not None and 'il_kl_limit' in config),
            '--il-kl-probe-from-run is only for a new self-play run from completed IL')
    fixed_probe=None
    from . import policy_anchor
    anchor_values=None
    source_changed=False
    require(not resume_reviewed_source or state_path.exists(),'--resume-reviewed-source needs an existing same-run state.json')
    if state_path.exists():
        state=read(state_path)
        if bc_origin:
            signature['imitation_source']=bound_reference(root,bc_origin,state['signature'].get('imitation_source'),
                ('bc_run','path','manifest'))
        from brass_ai.rust_backend.lab_replay_compat import training_signature
        signature=training_signature(state,signature)
        if is_on(config):authorize(state,config)
        require(initial is None and from_run is None,'Omit initialization when resuming')
        from .resume import load_resume
        model,raw,source_changed=load_resume(root,run,state,signature,device=device,reviewed=resume_reviewed_source)
    else:
        require(not is_on(config),'Teacher on-mode requires the existing qualified run')
        # Before the first league commit, interrupted BC may have only its own
        # identity-bound progress receipt. Restart it from the same random seed;
        # never import partially trained or previous-run neural weights.
        allowed={'.active-run.json','imitation-progress.json'} if config['imitation']['manifest'] else {'.active-run.json'}
        if 'il_kl_limit' in config:allowed.add('il-kl')
        if config.get('value_phase',{}).get('enabled') is False:
            allowed.update(('.ppg-value-cache','.ppg-eight-cache'))
        seed_manifest=None
        if 'fresh_selfplay_seed' in config:
            from . import fresh_selfplay
            require(il_kl_probe_from_run is None,'Prepared fresh seed already contains its verified pool probe')
            seed_manifest=fresh_selfplay.load_manifest(root,run,config)
            require(bc_origin==seed_manifest['imitation_source'],'Fresh seed completed IL identity differs')
            allowed.update(('seed','population','opponent-pool','initial.pt'))
        from . import trained_startup as startup
        require(not startup.enabled(config) or seed_manifest is not None,'Trained startup requires a prepared seed manifest')
        require(not run.exists() or all(p.name in allowed for p in run.iterdir()),'New recovery directory must be empty')
        if revised: torch.manual_seed(config['seed'])
        from brass_ai.learning.model import FourSeatNet
        require(initial is None and from_run is None,'Fresh training rejects --initial and --from-run; resume this same new run instead')
        origin=None;history=[];previous_games=0;cursor=config['seed']
        seed_origin=None
        if seed_manifest is not None:
            model,seed_origin=fresh_selfplay.seed_model(root,run,config,seed_manifest,device)
        else:model=FourSeatNet(ModelConfig.preset(config['model_size'])).to(device)
        model.validate_parameter_count()
        state=dict(format='step5-recovery-league/2.2.0',signature=signature,iteration=0,games_done=0,
            previous_games=0,next_seed=cursor,history=[],origin=dict(initialization='random',seed=config['seed'],parameters=model.parameter_count),
            next_search_games=config['search_ready_games'],context_counter=0,evaluations=[],search_seconds=0.,ordinary_seconds=0.)
        from .demonstrations import fresh_imitation
        if seed_manifest is not None:
            state['origin'].update(seed_origin)
            state['imitation']=dict(enabled=True,source=bc_origin,optimizer_reset_before_ppo=True,
                note='Original completed IL retained as pool/rating reference; rehearsal follows configured weight; learner initialized from separate PPO weights')
            print(f'Fresh self-play from g{seed_origin["seed_generation"]} weights; generation/games zero, new Adam/RNG/PPG/PFSP state; all neural contexts neutral',flush=True)
        elif bc_origin:
            model.load_state_dict(bc_model.state_dict())
            state['origin'].update(initialization='fresh-heuristic-imitation',**bc_origin)
            state['imitation']=dict(enabled=True,source=bc_origin,optimizer_reset_before_ppo=True,
                                    note='Completed standalone fresh imitation; no second BC pass')
            print('Self-play starts from the completed imitation candidate; PPO optimizer is new',flush=True)
        else:
            state['imitation']=fresh_imitation(root,model,config['imitation'],config['update'],run,device,workers=config['audit_workers'],warmup=config.get('learning_rate_warmup'))
        # A new recipe never inherits the old full-epoch optimizer moments.
        optimizer=torch.optim.AdamW(ordinary_parameters(model),lr=config['learning_rate'],weight_decay=config['weight_decay'])
        if 'learning_rate_warmup' in config:
            from .learning_rate import configure
            warmup=config['learning_rate_warmup']
            configure(optimizer,config['learning_rate'],warmup['selfplay_steps'],warmup['start_factor'],'selfplay')
        if 'ppo_lr_controller' in config:
            from .lr_controller import configure as configure_controller
            configure_controller(optimizer,config['ppo_lr_controller'])
        if 'il_kl_limit' in config:
            from .il_kl_probe import load as load_probe
            from .il_kl_limit import initial_state
            if il_kl_probe_from_run is not None:
                from .il_kl_probe import import_probe
                fixed_probe,receipt=import_probe(root,run,il_kl_probe_from_run,bc_origin,model,config['il_kl_limit'],config['update'])
            else:
                fixed_probe,receipt=load_probe(root,run,bc_origin,bc_model if seed_manifest is not None else model,
                    config['il_kl_limit'],config['update'],config['audit_workers'],
                    receipt=seed_manifest['probe'] if seed_manifest is not None else None)
            initial_measure=None if observations_off else fixed_probe.measure(model,config['update'])
            if initial_measure is not None:
                require(abs(initial_measure['kl_mean'])<=1e-10,
                        'Generation-zero IL probe must reproduce the original IL policy')
            state['il_kl_limit']=initial_state(config['il_kl_limit'],receipt)
            write_json(run/'il-kl/initial-report.json',dict(generation=0,measurement=initial_measure,
                anchor_kl_enabled=not observations_off,
                limit=None if observations_off else config['il_kl_limit']['initial_limit'],
                group_limit=None if observations_off else config['il_kl_limit']['group_factor']*config['il_kl_limit']['initial_limit'],probe=receipt))
        from . import exploration
        if 'exploration_rollout' in config:state['exploration']=exploration.initial(config,0)
        init_path=run/'initial.pt'
        if quality:
            from . import quality_pool
            from brass_ai.learning.batching import model_id
            if seed_manifest is not None:
                state['quality_pool'],state['evaluation_anchor']=fresh_selfplay.initialize_pool(root,run,config,seed_manifest,fixed_probe)
            else:
                anchor=dict(path=init_path.relative_to(root).as_posix(),sha256='pending',model_id=model_id(model),generation=0)
                probe_ref=dict(fixed_probe.metadata['cache'],probe_hash=fixed_probe.metadata['probe_hash'])
                state['quality_pool']=quality_pool.initial(anchor,config['opponent_pool'],probe_ref)
            if 'critic_data' in config and not observations_off:
                from .critic_data import fingerprint
                state['quality_pool']['members'][0]['fingerprint']=fingerprint(fixed_probe,fixed_probe.arrays['reference'])
        startup_payload={}
        from . import local_scoring_auxiliary as auxiliary
        if auxiliary.accepted_warmup(config.get(auxiliary.KEY,{})):
            companion=auxiliary.Companion(model,config[auxiliary.KEY],raw=dict(model_id=model_id(model)))
            payload=companion.payload(0)
            state['auxiliary_initialization']=auxiliary.initialization_receipt(companion,payload)
            startup_payload.update({auxiliary.KEY:payload,'auxiliary_initialization':copy.deepcopy(state['auxiliary_initialization'])})
            del companion
        if startup.enabled(config):
            from .ratings import initialize as initialize_ratings
            state['population']=[quality_pool.reference(m) for m in state['quality_pool']['members']]
            state['ratings']=initialize_ratings(root,run,state,config)
            startup.initialize_gates(state,config)
            if 'v4_history' in config:
                from .v4_history import migrate as migrate_v4
                state['quality_pool'],_=migrate_v4(state['quality_pool'],config,fast_specs)
            startup_payload.update(startup_initialization=copy.deepcopy(state['startup_initialization']),
                v4_share_gate=copy.deepcopy(state['v4_share_gate']))
            print('Manual startup overrides: IL/v4 panels retired without qualification games; IL in PFSP; '
                '160 self-play / 154 history / 6 v4; competitive PL uses startup fallback. Not measured qualification.',flush=True)
        save_checkpoint(init_path,model,optimizer,training=dict(mode='step5-fresh-residual-initial',
            parent=seed_origin['parent_model_id'] if seed_origin else None,signature=digest(signature),
            initialization=state['origin']['initialization'],fresh_run=run.relative_to(root).as_posix(),imitation=state['imitation'],
            **startup_payload,
            **({'fresh_selfplay_seed':config['fresh_selfplay_seed']} if seed_manifest is not None else {}),
            **({'il_kl_limit':state['il_kl_limit']} if 'il_kl_limit' in config else {}),
            **({'exploration':state['exploration']} if 'exploration' in state else {}),
            **({'quality_pool_digest':quality_pool.state_digest(state['quality_pool'])} if quality else {})))
        raw=load_checkpoint(init_path,device=device)[1]
        state['history']=[dict(path=init_path.relative_to(root).as_posix(),sha256=sha(init_path),
            model_id=raw['model_id'],generation=0)]
        if seed_manifest is None:
            state['evaluation_anchor']=state['history'][0]
            if quality:state['quality_pool']['members'][0].update(state['evaluation_anchor'])
        activate_boost(state,config)
        if revised:
            from .retention import update_population
            update_population(root,run,state,config['population'])
        if quality and 'ratings' not in state:
            from .ratings import initialize as initialize_ratings
            state['ratings']=initialize_ratings(root,run,state,config)
        write_json(state_path,state)
    from . import trained_startup as startup
    if startup.enabled(config):
        startup.verify_gates(state,config)
        require(raw['training'].get('startup_initialization')==state['startup_initialization'],
            'Missing trained-model startup checkpoint receipt')
    from . import local_scoring_auxiliary as auxiliary
    if auxiliary.accepted_warmup(config.get(auxiliary.KEY,{})):
        auxiliary.verify_initialization(state,raw,config[auxiliary.KEY])
    optimizer=torch.optim.AdamW(ordinary_parameters(model),lr=config['learning_rate'],weight_decay=config['weight_decay'])
    cuda_resume=resume_optimizer(raw,optimizer,allow_cuda_topology_change=True)
    from .resume import apply_optimizer_config
    optimizer_resume=apply_optimizer_config(optimizer,config,generation=state['iteration'])
    if optimizer_resume.get('optimizer_revision'):
        change=optimizer_resume['optimizer_revision']
        scale=change['adam_rescale']
        print(f'g5402 optimizer revision: PPO rate {change["before"]["rate"]:.3g} -> {change["after"]["rate"]:.3g} '
              f'(base at multiplier 1); KL window restarted, cooldown {change["after"]["cooldown"]}; Adam exp_avg '
              f'x{scale["first_moment"]:.3f}, exp_avg_sq x{scale["second_moment"]:.2f} on {scale["parameters"]} tensors',flush=True)
    if optimizer_resume.get('clip_revision'):
        scale=optimizer_resume['clip_revision']
        print(f'g5685 clip revision: PPO clip {scale["old_clip"]:g} -> {scale["new_clip"]:g}; PPO Adam exp_avg '
              f'x{scale["first_moment"]:.4f}, exp_avg_sq x{scale["second_moment"]:.4f} on {scale["parameters"]} tensors '
              f'(from {scale["steps"]} logged steps; fit clip rate {scale["predicted_clipped_percent"]:.1f}% vs '
              f'logged {scale["logged_clipped_percent"]:.1f}%)',flush=True)
    from . import exploration
    exploration_state=exploration.restore(config,state,raw['training'].get('exploration'))
    pool_migration=resumed_pool=None
    if quality:
        from . import quality_pool
        from .resume import prepare_opponent_pool
        resumed_pool,pool_migration=prepare_opponent_pool(root,run,state,raw,config,source_changed)
    anchor_model=None
    if 'il_kl_limit' in config:
        from .il_kl_limit import validate_state
        from .il_kl_probe import load as load_probe
        validate_state(state.get('il_kl_limit'),config['il_kl_limit'],state['iteration'])
        from .g110_hotfix import verify_checkpoint
        if 'policy_anchor' in state:
            policy_anchor.verify_checkpoint(state,raw)
            restored_hotfix=None
        else:restored_hotfix=verify_checkpoint(state,raw)
        if restored_hotfix is not None:
            optimizer_resume['il_kl_hotfix']=restored_hotfix
            print(f'One-time IL-KL hotfix: limit={restored_hotfix["limit_after"]:.8f}, '
                  f'group_limit={restored_hotfix["group_limit_after"]:.8f}; recovery latch preserved',flush=True)
        if fixed_probe is None:
            fixed_probe,_=load_probe(root,run,bc_origin,bc_model,config['il_kl_limit'],config['update'],
                config['audit_workers'],receipt=state['il_kl_limit']['probe'])
    elif config.get('ppo_lr_controller',{}).get('mode','off')!='off':
        anchor=state['evaluation_anchor'];path=project_path(root,anchor['path'])
        require(sha(path)==anchor['sha256'],'LR health anchor checkpoint changed')
        with torch.random.fork_rng(devices=[]):
            anchor_model,anchor_raw=load_checkpoint(path,device=device)
        require(anchor_raw['model_id']==anchor['model_id'],'LR health anchor identity differs')
        anchor_model.eval().requires_grad_(False)
    if cuda_resume and cuda_resume['saved_devices']!=cuda_resume['visible_devices']:
        print(f'CUDA resume: {cuda_resume["saved_devices"]} saved / {cuda_resume["visible_devices"]} visible GPUs; '
              f'restored {cuda_resume["restored_devices"]} matching logical-device RNG streams (indices are relative to CUDA_VISIBLE_DEVICES)',flush=True)
    reward=reward_spec(config)
    migration=migrate(model,optimizer,reward)
    policy_observations.install(model,config)
    phases=None
    from .transfer_resume import prepare as prepare_transfer,ppg_payload,KEY as TRANSFER_KEY
    transfer_record,reset_buffers=prepare_transfer(root,run,state,raw)
    from .local_scoring_adoption import prepare as prepare_local,cleanup as cleanup_local
    phase_raw,local_adoption,local_adopting=prepare_local(root,run,state,raw,config,reviewed=source_changed)
    from .domino_config import enabled as domino_enabled
    from .domino_adoption import prepare as prepare_domino
    phase_raw,domino_adoption=prepare_domino(root,run,state,raw,config,phase_raw)
    phase_raw=ppg_payload(phase_raw,transfer_record,reset_buffers)
    diversity=None
    if domino_enabled(config):
        from .domino_auxiliary import Diversity
        from .domino_state import regime
        from .domino_fingerprints import inventory
        inventory(root,state)
        diversity=Diversity(model,config['diversity'],raw=raw,generation=state['iteration'],regime=regime(config,state.get('v4_share_gate')))
    local_scoring=None
    if 'local_scoring_auxiliary' in config:
        from .local_scoring_auxiliary import Companion
        local_scoring=Companion(model,config['local_scoring_auxiliary'],raw=raw,generation=state['iteration'],adopting=local_adopting)
        from .training_revision_g5402 import era_heads_follow
        local_scoring.linked_rates=era_heads_follow(config)  # g5402: PPG's step rate in PPG, PPO's in PPO
        from . import training_revision_g5466 as g5466
        # g5466: Rail-end frozen and preserved in PPO like Canal/Rail; in PPG the heads take the fixed PPO rate.
        local_scoring.fixed_ppg_rate=g5466.fixed_head_rate(config)
        if g5466.rail_end_in_ppo(config):local_scoring.rail_end_ppo=True
    if 'advantage' in config:
        from .actor_value import TrainingPhases
        phases=TrainingPhases(model,config,raw=phase_raw,generation=state['iteration'],root=root,run=run)
        if phases.gae_floor_migration:
            change=phases.gae_floor_migration
            print(f'GAE lambda floor: {change["lambda_before"]:.2f} -> {change["lambda_after"]:.2f}; '
                  f'minimum={change["lambda_floor"]:.2f}; training progress and mixed-table evidence preserved',flush=True)
        phases.local_scoring=local_scoring
        phases.diversity=diversity
        scale=getattr(phases,'ppg_adam_rescale',None)
        if scale is not None:
            # The receipt's contract names its revision (g5466, g5685, g6230 or g6670).
            print(f'{scale["contract"].split("/")[0]}: PPG clip {scale["old_clip"]:g} -> {scale["new_clip"]:g}; PPG Adam exp_avg '
                  f'x{scale["first_moment"]:.3f}, exp_avg_sq x{scale["second_moment"]:.3f} on {scale["parameters"]} tensors '
                  f'(from {scale["steps"]} logged steps; fit clip rate {scale["predicted_clipped_percent"]:.1f}% vs '
                  f'logged {scale["logged_clipped_percent"]:.1f}%)',flush=True)
        if raw is not None and state['iteration']>0:
            from .snapshot_r2_hotfix import restore as restore_snapshot_r2
            restore_snapshot_r2(state,raw,phases)
    if quality:
        from .ratings import validate_frozen_reference
        validate_frozen_reference(root,state['ratings'])
    if migration:
        print('Combined reward migration: compatible weights/Adam/RNG preserved; value targets and fitting follow the adopted reward/training recipe',flush=True)
    if phases is not None and phases.snapshot_fixed_migration:
        change=phases.snapshot_fixed_migration
        print(f'Snapshot critic weight: {change["weight_before"]:.2f} -> 1.00 fixed; '
              'recovery and decay disabled, prior controller archived',flush=True)
    from brass_ai.rust_backend.lab_backend import validate_state as validate_backend,RoutedPool
    validate_backend(state,raw)
    teacher_phase=None
    if 'teacher_phase' in config:
        from .teacher_phase import TeacherPhase
        teacher_phase=TeacherPhase(root,run,config,state,model,raw,rebuild=transfer_record if reset_buffers else None)
    if source_changed:
        from .resume import commit_transition
        if local_adoption is not None:
            from .local_scoring_adoption import archive_metadata
            local_adoption=archive_metadata(run,local_adoption,raw)
        if domino_adoption is not None:
            from .domino_adoption import archive
            archive(run,domino_adoption)
        state=commit_transition(run,state,signature,opponent_pool=resumed_pool,pool_migration=pool_migration,local_scoring_adoption=local_adoption,domino_adoption=domino_adoption)
    shadow_collector=None
    if is_active(config):
        from brass_ai.rust_backend.lab_shadow import ShadowCollector
        shadow_collector=ShadowCollector(root,run,state,mono=mono)
    if 'v4_history' in config:
        from .retention import preserve_available_companions
        inventory=preserve_available_companions(root,run,state)
        write_json(run/'auxiliary-checkpoint-inventory.json',inventory)
        write_json(state_path,state)
    if phases is not None and getattr(phases,'ppg_schedule_migration',None):
        change=phases.ppg_schedule_migration
        print(f'PPG schedule adopted at g{change["origin"]}: beta {change["beta_before"]:g} -> {change["beta_after"]:g}; '
              f'loss checks every {config["value_phase"]["acceptance_steps"]} steps, KL every {config["value_phase"]["kl_check_steps"]}; '
              'linear warmup to step 16, cosine decay to 0.001x peak over two epochs; replay and Adam preserved',flush=True)
    local_cleanup=cleanup_local(root,run,state)
    if local_cleanup:
        print(f'Local scoring adopted at g{local_cleanup["new_origin"]}: retired {local_cleanup["cleanup"]["deleted_files"]} PPG cache files / {local_cleanup["cleanup"]["deleted_bytes"]:,} bytes; next phase g{local_cleanup["next_phase"]}',flush=True)
    if phases is not None:
        cache_cleanup=phases.startup(state['iteration'])
        if cache_cleanup is not None:
            status='PPG fresh reset' if cache_cleanup.get('fresh_ppg') else 'PPG disabled'
            following=(f'next phase g{cache_cleanup["next_phase"]}' if cache_cleanup.get('fresh_ppg') else
                       'no auxiliary replay will be collected')
            print(f'{status}: startup removed {len(cache_cleanup["deleted_files"])} cache files '
                  f'({cache_cleanup["deleted_bytes"]:,} bytes); {following}',flush=True)
    from .champion import initialize as initialize_champion,enabled as champion_enabled,selfplay_policies
    from . import champion_mix
    if champion_enabled(config):initialize_champion(root,run,state)
    window=boost_window(state,config)
    if window:
        print(f'Searched-v4 recovery window: ordinary games {window["start_games"]} to {window["until_games"]}; '
              f'{max(0,window["until_games"]-state["games_done"])} remaining',flush=True)
    from .rehearsal import schedule as rehearsal_schedule
    needs_rehearsal=rehearsal_schedule(config,state['games_done'],state['iteration'])['weight']>0
    rehearsal_index=None;rehearsal=None
    if needs_rehearsal and 'rehearsal_sampling' in config:
        from .rehearsal_window import TrainIndex,window as rehearsal_window
        rehearsal_index=TrainIndex(root,config['rehearsal_manifest'])
        print(f'Rehearsal lightweight index: {rehearsal_index.rows} train decisions, {rehearsal_index.games} games; '
              f'at most {config["rehearsal_sampling"]["rows_per_iteration"]} rows sampled per iteration',flush=True)
    elif needs_rehearsal:
        rehearsal=load_dataset(root,config['rehearsal_manifest'],'train',workers=config['audit_workers'],progress=True,compact=True)[0]
    if rehearsal:
        prepared_at=time.monotonic();rehearsal=rehearsal_dataset(rehearsal,device)
        print(f'Rehearsal tensors prepared once: {len(rehearsal.data)} rows in {time.monotonic()-prepared_at:.1f}s; reused until rehearsal expires',flush=True)
    summaries=[]
    if revised: schedule_evaluations(root,run,state,device,mono,inference_devices=inference_devices)
    if quality:
        from .ratings import schedule as schedule_ratings
        with torch.random.fork_rng(devices=[]):schedule_ratings(root,run,state,config,device=device,mono=mono,inference_devices=inference_devices)
        from .temperature_rating import schedule as schedule_temperature
        with torch.random.fork_rng(devices=[]):schedule_temperature(root,run,state,config,device=device,mono=mono,inference_devices=inference_devices)
    # g7536: the weights this run trains with move into its own folder (after the startup rating slots, so none is
    # open). The first scheduled cleanup of this process reads what other runs pin inside it, and every cleanup
    # then reads only this run (retention.prune).
    from .run_imports import import_dependencies
    imports=import_dependencies(root,run,state)
    if imports['imported'] or imports['reused'] or imports['left']:
        print(f"Run imports: {imports['imported']} weights files placed in population/, {imports['reused']} already "
              f"there, {len(imports['left'])} left in place ({imports['seconds']:.1f}s)",flush=True)
    if fixed_probe is not None and 'policy_anchor' in config and not observations_off:
        anchor_values,anchor_transition=policy_anchor.prepare(root,run,state,config,fixed_probe,model)
        policy_anchor.console(anchor_transition)
        exploration_state,floor_transition=exploration.anchor_floor_transition(config,exploration_state,state.get('policy_anchor'))
        if floor_transition:print(f'Entropy floor promotion: {floor_transition["floor_ratio_after"]}; original baseline preserved',flush=True)
    from .ppo_preparation import PreparationPool
    from .retention import BackgroundPurge
    collection_host=config['host']
    if local_scoring is not None and local_scoring.active:
        from .host_runtime import local_scoring_host
        collection_host=local_scoring_host(root)
    from .collector_runtime import effective_execution,native_inference
    worker_execution=effective_execution(config['execution'])
    if native_inference() is not None:
        from brass_ai.rust_backend.lab_cpu_runtime import raise_open_file_limit
        raise_open_file_limit()
    from .collector_runtime import overlap_collection,reader_workers
    reader_count=reader_workers(config['audit_workers'])
    with InferenceService(worker_execution,device,profile=run/'profile-collection' if config['profile_steps'] else None,
                          profile_steps=config['profile_steps'],inference_devices=inference_devices) as service,reader_pool(reader_count,admission=service.cpu) as readers:
        with RoutedPool(root,collection_host,service,config,state,mono=mono,execution=worker_execution) as ordinary,ActorPool(root,collection_host,service,worker_execution,mono=mono,heavy=True) as heavy,PreparationPool(config['update'].get('preparation_workers',0)) as preparation_pool,BackgroundPurge() as background_purge:
            from .champion import schedule as schedule_champion
            # Resume an interrupted gate for the committed candidate before
            # advancing the learner or writing a new gate specification.
            if champion_enabled(config):
                with torch.random.fork_rng(devices=[]):schedule_champion(root,run,state,service,ordinary)
            from .collection_gc import Window as CollectionWindow,Deferred,thread_usage,usage_since
            collection_window=CollectionWindow()
            deferred=Deferred()  # g7972: an iteration's datasets and rows are freed during the next collection
            from .gpu_memory import Phases as GpuPhases
            gpu_phases=GpuPhases(device)  # g6547: GPU peaks per phase (g6969: measured only, cached blocks kept)
            for _ in range(iterations):
                iteration=state['iteration'];began=time.monotonic();directory=run/f'iteration-{iteration:04d}'
                from . import v4_share
                share=v4_share.prepare(root,state,config)
                if share is not None and state.get('v4_share_gate')!=share:
                    # Freeze the decision before any ordinary replay is made;
                    # interrupted collections reproduce their exact table plan.
                    state['v4_share_gate']=share
                    write_json(state_path,state)
                inference_before=service.report()
                if diversity is not None:
                    from .domino_state import regime
                    diversity.change_regime(regime(config,share))
                exploration_settings=exploration.effective(config,exploration_state,iteration)
                from . import v4_history
                retired_v4=v4_history.active(state.get('quality_pool'))
                if phases is not None:phases.retired_tables=('legacy',) if retired_v4 else ()
                current=service.register(model);behavior=Behavior(current,config['exploration'],exploration_settings)
                # g3270: freeze the long-lived heap so collector passes cannot pause collection for seconds.
                collection_window.start()
                shadow_seconds=0.;teacher_run=None
                if shadow_collector is not None:
                    shadow_began=time.monotonic()
                    teacher_run=shadow_collector.begin(teacher_phase,state,model,service,directory,overlap=overlap_collection())
                    shadow_seconds=time.monotonic()-shadow_began
                    inference_before=service.report()
                elif teacher_phase is not None:teacher_phase.begin(state,model)
                fingerprints=None
                if 'critic_data' in config and not observations_off:
                    from .critic_data import fingerprint
                    fingerprints=dict(learner=fingerprint(fixed_probe,fixed_probe.probabilities(model,config['update'])),
                        rule_bot=fingerprint(fixed_probe,rule_bot=True))
                    phases.fingerprint=fingerprints['learner']
                    if diversity is not None:
                        from .domino_fingerprints import Fingerprints
                        fingerprints['contexts']=Fingerprints(root,run,fixed_probe,model,config['update'],
                            {m['model_id']:m for m in state['quality_pool']['members']},neutral=fingerprints['learner'])
                from .ordinary import plan_collection,sampling_report
                plan_began=time.monotonic()
                try:
                    plan=plan_collection(root,directory,state,config,signature,service,current,
                                         profiles,opponent_specs,fast_specs,window,fingerprints=fingerprints,exploration=exploration_settings)
                except BaseException:
                    if teacher_run is not None:teacher_run.abort()
                    raise
                planning_seconds=time.monotonic()-plan_began
                jobs=plan['jobs'];kind_by_group=plan['kind_by_group'];composition=plan['composition']
                cursor=plan['cursor'];context_counter=plan['context_counter'];incumbent=plan['incumbent']
                historical_generations=plan['historical_generations'];mix_receipts=plan['mix_receipts']
                transition_added=plan['transition_added']
                records=[]
                normal=[j for j in jobs if j['provenance']['legacy_mode']!='searched']
                legacy=[j for j in jobs if j['provenance']['legacy_mode']=='searched']
                from .ingress import StreamingCollection
                # g7972: the main thread now waits on the games while the tables search; free the last iteration's
                # datasets and learner rows meanwhile (2-3 s of deallocation that ended the last iteration before).
                deferred.start()
                def finish_teacher():
                    # Time spent waiting for the tables counts as teacher time.
                    joined=time.monotonic();teacher_run.finish()
                    return time.monotonic()-joined
                with StreamingCollection(readers,reader_count,behavior.policy_id,kind_by_group,
                                         config.get('insolvency'),reward) as prepared_collection:
                    if teacher_run is not None and legacy:
                        # The heavy pool brings its own CPU groups; keep it sequential.
                        shadow_seconds+=finish_teacher();teacher_run=None
                    if revised and config['overlap_pools'] and normal and legacy:
                        with ThreadPoolExecutor(max_workers=2) as coordinators:
                            pending=[coordinators.submit(ordinary.collect,normal,ingress=prepared_collection),
                                     coordinators.submit(heavy.collect,legacy,on_records=prepared_collection.submit)]
                            try:
                                for future in as_completed(pending):records+=future.result()
                            except BaseException:
                                # Signal before coordinator/executor joins. A
                                # failed actor may have stranded a CPU ticket.
                                service.cpu.abort()
                                for future in pending:future.cancel()
                                raise
                    else:
                        try:
                            if normal: records+=ordinary.collect(normal,ingress=prepared_collection,
                                **({} if teacher_run is None else dict(core_plan=teacher_run.core_plan)))
                            if legacy: records+=heavy.collect(legacy,on_records=prepared_collection.submit)
                        except BaseException:
                            if teacher_run is not None:teacher_run.abort()
                            raise
                    if teacher_run is not None:shadow_seconds+=finish_teacher();teacher_run=None
                    load_began=time.monotonic();ingress_metrics={}
                    games,learner_data,diagnostics=prepared_collection.finish(records,ingress_metrics)
                collection_window.stop()
                if normal and ordinary.last_collection_report is not None:
                    diagnostics['exploration_metrics']['branching']['scheduling']=ordinary.last_collection_report
                all_games=games
                sample_groups={g['game_id']:kind_by_group[g['setup_group']] for g in all_games}
                games=[g for g in all_games if 'branch' not in g]
                require(len(games)==config['games_per_iteration'],'Ordinary game count differs')
                if 'critic_data' in config:
                    require(all('_seat_descriptors' in d[0] and d[0].get('_descriptor_generation')==iteration for d in learner_data),
                            'Ordinary collection missing current-generation seat descriptors')
                    phases.snapshot_data=[d for d in learner_data if d[0]['_critic_role']=='snapshot']
                    learner_data=[d for d in learner_data if d[0]['_critic_role']=='learner']
                if phases is not None:phases.collection(records,behavior.policy_id,kind_by_group,current)
                collected=time.monotonic()
                sampling=sampling_report(games,[d for d in learner_data if not d[0].get('_branch')],behavior.policy_id,kind_by_group,config,
                    legacy_profiles={spec['policy_id']:p for specs in (opponent_specs,fast_specs) for p,spec in specs.items()})
                if exploration_settings['version']==3:
                    sampling['exploration_regime']={k:exploration_settings[k] for k in ('version','opening','raw_entropy','branching')}
                if diversity is not None:
                    sampling.setdefault('exploration_regime',dict(version=exploration_settings['version']))['diversity']=dict(contract=config['diversity']['contract'],context_contract=config['diversity']['context_contract'])
                next_quality=quality_report=None
                if quality:
                    next_quality,quality_report=quality_pool.update_scores(state['quality_pool'],games,
                        plan['quality_tables'],plan['quality_planning'],generation=iteration+1,
                        games_done=state['games_done']+len(games))
                    quality_report['v4_history']=v4_history.advance(next_quality,games,kind_by_group,behavior.policy_id)
                    if plan.get('table_mix') is not None:
                        quality_report['table_mix']=plan['table_mix']
                        quality_report['v4_history']['next_table_counts']=dict(plan['table_mix']['tables'])
                    if pool_migration and not summaries:quality_report['migration']=pool_migration
                rehearsal_status=rehearsal_schedule(config,state['games_done'],iteration)
                teacher_term=teacher_phase.prepare(model,ppo_optimizer=optimizer) if teacher_phase is not None else None
                weight=rehearsal_status['weight']
                sampling_finished=time.monotonic();rehearsal_seconds=0.
                with ExitStack() as rehearsal_scope:
                    active_rehearsal=rehearsal
                    if rehearsal_index is not None and weight:
                        active_rehearsal=rehearsal_scope.enter_context(rehearsal_window(root,run,rehearsal_index,
                            config['rehearsal_sampling'],seed=config['seed'],iteration=iteration,device=device,
                            workers=config['audit_workers'],executor=readers))
                    ppo_began=time.monotonic();rehearsal_seconds=ppo_began-sampling_finished
                    # The value phase opens last iteration's replay age; read it ahead while PPO runs.
                    if phases is not None and hasattr(phases,'prefetch'):phases.prefetch()
                    gpu_phases.mark('collection_and_sampling')
                    update=ppo_update(model,optimizer,all_games,behavior,config['update'],
                        profile=directory/'profile-ppo' if config['profile_steps'] else None,
                        profile_steps=config['profile_steps'],
                        rehearsal=active_rehearsal,rehearsal_weight=weight,learner_data=learner_data,insolvency=config.get('insolvency'),reward=reward,
                        sample_groups=sample_groups,anchor_model=anchor_model,phases=phases,preparation_pool=preparation_pool,
                        teacher_term=teacher_term)
                    if rehearsal_index is not None and weight:update['rehearsal_sampling']=active_rehearsal.report
                    ppo_ended=time.monotonic()
                rehearsal_cleaned=time.monotonic()
                active_rehearsal=None
                next_limit=limit_report=None;anchor_probe_seconds=0.;entropy_probe_seconds=0.
                entropy_measurement=None
                final_measurement={};final_probabilities=None
                if observations_off:
                    counts=diagnostics.get('by_composition',{}).get('selfplay',{}).get('health_counts')
                    if counts and counts['all_learner_tables']!=counts['tables']:counts=None
                    next_limit,limit_report=policy_observations.advance_health(state['il_kl_limit'],counts,
                        generation=iteration+1,warmup_done=update['controller_warmup_done'])
                elif fixed_probe is not None:
                    from .il_kl_limit import advance
                    counts=diagnostics.get('by_composition',{}).get('selfplay',{}).get('health_counts')
                    if counts and counts['all_learner_tables']!=counts['tables']:counts=None
                    final_measurement,final_probabilities=fixed_probe.evaluate(model,config['update'],reference=anchor_values)
                    anchor_probe_seconds+=final_measurement['elapsed_seconds']
                    next_limit,limit_report=advance(state['il_kl_limit'],final_measurement,
                        counts,generation=iteration+1,warmup_done=update['controller_warmup_done'])
                    policy_anchor.annotate(limit_report,state)
                from .lr_controller import finish_iteration
                active_anchor=None if observations_off else (state.get('policy_anchor',{}).get('active') or {}).get('checkpoint',state['evaluation_anchor'])
                update['lr_controller']=finish_iteration(optimizer,update,config,sampling,games,behavior.policy_id,
                    kind_by_group,active_anchor,calibrated_anchor=limit_report['lr_gate'] if limit_report and not observations_off else None,
                    economic_health=limit_report['health'] if observations_off else None)
                # g4475: the soft held-out check once more, after PPO and before PPG (measurement only).
                if teacher_phase is not None:teacher_phase.after_ppo(model)
                gpu_phases.mark('ppo')
                ppo_finished=time.monotonic();value_usage=thread_usage()
                search_values = teacher_phase.search_value if teacher_phase is not None else None
                if search_values is not None:
                    from .search_value_iteration import ordinary_guard
                    search_values.prepare_ppg(phases,iteration+1,
                        ordinary=ordinary_guard(update,diagnostics.get('health_counts')),
                        annealing=annealing(config,state))
                value_report=phases.fit(model,preparation_pool=preparation_pool) if phases is not None else None
                search_value_report=search_values.finish_ppg() if search_values is not None else None
                gpu_phases.mark('value_phase')
                updated=time.monotonic();done=state['games_done']+len(games)
                value_usage=usage_since(value_usage)  # g7972: the main thread's CPU, faults and switches over it
                ordinary_inference=service.report()
                if rehearsal_schedule(config,done,iteration+1)['weight']==0:rehearsal=None
                ordinary_seconds=state.get('ordinary_seconds',0.)+updated-began-shadow_seconds
                def recalibrate_teacher_utility(auxiliary=None):
                    # Policy distillation moves the shared encoder. Refit only
                    # its utility head against this iteration's fresh ordinary
                    # returns and the explicitly opted-in teacher mixture.
                    from .updates import Dataset
                    from .utility import calibrate
                    return calibrate(model,optimizer,Dataset(learner_data,device,policy=False),config['update'],auxiliary=auxiliary,
                                     indices=phases.learner_train_ids if phases is not None else None)
                from .teacher_collection import due_collections
                from .review_metrics import teacher_drift_probe
                teaching_probe=(teacher_drift_probe(model,learner_data,behavior,config['update'])
                    if due_collections(done,state['next_search_games'],config) else None)
                search,next_search,cursor,search_seconds=collect_due(root,run,directory,config,state,signature,
                    model,optimizer,service,heavy,done=done,cursor=cursor,ordinary_seconds=ordinary_seconds,
                    ordinary_game_seconds=(collected-began-shadow_seconds)/max(1,len(games)),
                    recalibrate=recalibrate_teacher_utility if reward is not None else None,
                    ordinary_data=([learner_data[i] for i in phases.learner_train_ids] if phases is not None else learner_data),
                    ordinary_policy_id=behavior.policy_id)
                # Search policy updates share the trunk/Adam but occur outside
                # the PPO KL guard. Measure their TOTAL drift from collection.
                # No resampling or RNG consumption, and no teacher PPO targets.
                if search.get('updated'):
                    from .updates import Dataset,policy_measure
                    from .telemetry import Timings
                    drift_data=Dataset(learner_data,device)
                    meaningful=[i for i,forced in enumerate(drift_data.forced_cpu) if not forced]
                    model.eval()
                    search['post_teacher_sampled_kl']=policy_measure(model,drift_data,meaningful,
                        behavior,config['update'],Timings())
                    search['post_teacher_kl_scope']='Total drift from frozen ordinary behavior after PPO and teaching; all nonforced learner rows'
                    del drift_data
                    if teaching_probe is not None:
                        search['teaching_only_categorical_probe']=dict(teaching_probe.measure(model),
                            scope='Exact KL(post-PPO behavior || post-teaching behavior); bounded proportional era/phase probe, RNG-neutral; diagnostic only')
                del teaching_probe
                teaching_finished=time.monotonic()
                weights_changed=bool((value_report or {}).get('optimizer_steps') or search.get('updated')
                                     or (search_value_report or {}).get('updated'))
                # The LR decision above retains its exact post-PPO signal.
                # Final limits, quality admission and checkpoint probes include
                # shared-trunk movement from the separate value/teacher phases.
                if fixed_probe is not None and weights_changed and not observations_off:
                    final_measurement,final_probabilities=fixed_probe.evaluate(model,config['update'],reference=anchor_values)
                    anchor_probe_seconds+=final_measurement['elapsed_seconds']
                    next_limit,limit_report=advance(state['il_kl_limit'],final_measurement,
                        counts,generation=iteration+1,warmup_done=update['controller_warmup_done'])
                    policy_anchor.annotate(limit_report,state)
                from . import entropy_schedule
                if observations_off and entropy_schedule.measurement_due(config,iteration+1):
                    require(fixed_probe is not None,'Entropy monitoring needs the existing fixed probe')
                    entropy_measurement,final_probabilities=fixed_probe.entropy_only(model,config['update'])
                    entropy_probe_seconds=entropy_measurement['elapsed_seconds']
                    final_measurement=entropy_measurement
                if phases is not None:
                    from .gae import rating_evidence
                    final_probe=(phases.ppo_probe.measure(model,anchor=anchor_model) if weights_changed
                                 else update['categorical_probe'])
                    update['final_categorical_probe']=dict(final_probe,reused_post_ppo=not weights_changed,
                        scope='Final checkpoint weights after PPO, value phase and any teaching; reference is collection behavior')
                    phases.finish(generation=iteration+1,update=update,
                        anchor_gate=limit_report['lr_gate'] if limit_report else (update.get('lr_controller') or {}).get('health'),
                        rating=rating_evidence(root,state,config['advantage']['gate']),exploration=exploration_settings)
                local_scoring_report=finish_training_diagnostics(model,phases,local_scoring,generation=iteration+1,
                                                                 hold=deferred.hold)
                entropy_report=None
                if exploration_state is not None:
                    healthy=bool(limit_report and limit_report['health'].get('ok') is True and
                        update['optimizer_steps']>0 and not update['kl_early_stop'] and
                        not (value_report or {}).get('kl_guard_tripped',False) and
                        update['categorical_probe']['categorical_kl']<=1.5*config['update']['target_kl'])
                    exploration_state,entropy_report=exploration.advance(exploration_state,config,final_measurement,
                        generation=iteration+1,warmup_done=update['controller_warmup_done'],healthy=healthy,
                        policy_anchor=state.get('policy_anchor'))
                pool_positions=None
                if quality:
                    from . import pool_distinctness
                    if pool_distinctness.draw_due(next_quality,iteration+1):
                        # g6370: every admission boundary draws learner decisions for the rolling distinctness probe.
                        pool_positions=pool_distinctness.sample_positions(learner_data,
                            next_quality['config']['distinctness'],iteration+1,pool_distinctness.draw_size(next_quality))
                deferred.hold(learner_data)  # g7972: freed during the next collection, not here
                del learner_data
                output=run/f'generation-{iteration+1:04d}.pt'
                pool_admission_began=time.monotonic()
                if quality:
                    from brass_ai.learning.batching import model_id
                    pending_entry=dict(path=output.relative_to(root).as_posix(),sha256='pending',
                        model_id=model_id(model),generation=iteration+1)
                    from .training_revision_g8994 import readmit_evicted
                    next_quality,pool_admission=quality_pool.finish(root,run,next_quality,model,pending_entry,
                        fixed_probe,config['update'],limit_report,probabilities=final_probabilities,
                        compute_fingerprints=not observations_off,positions=pool_positions,ratings=state.get('ratings'),
                        readmit_evicted=readmit_evicted(config))
                    del pool_positions
                    quality_pool.finish_report(quality_report,next_quality,pool_admission)
                diagnostics_finished=time.monotonic()
                teacher_report=teacher_phase.finish(model,update) if teacher_phase is not None else None
                teacher_finished=time.monotonic()
                report=dict(format='step5-recovery-report/'+'2.2.0',iteration=iteration,composition=dict(composition),
                    v4_share_gate=v4_share.report(share,composition),
                    panel_gates=copy.deepcopy(state.get('ratings',{}).get('panel_gates')),
                    policy_anchor=copy.deepcopy(state.get('policy_anchor')),
                    rating_coverage=copy.deepcopy(state.get('ratings',{}).get('coverage')),
                    exploration_rollout=exploration_settings,entropy_control=entropy_report,
                    entropy_schedule=(entropy_report or {}).get('entropy_schedule'),entropy_measurement=entropy_measurement,
                    quality_pool=quality_report,
                    il_kl_limit=limit_report,rehearsal_schedule=rehearsal_status,
                    sampling=sampling,curriculum=curriculum_report(state['games_done'],done,config) if latest_model_recipe(config) else None,
                    reward_migration=migration if not summaries else None,
                    optimizer_resume=optimizer_resume if not summaries else None,
                    legacy_boost=boost_report(state['games_done'],done,config,window),
                    actor=update,value_phase=value_report,search=search,**diagnostics,incoming_model_id=current,incoming_policy_id=behavior.policy_id,
                    seat_fingerprints=(dict(enabled=False,descriptor_columns=28,neutral_value=0.) if observations_off else
                        {k:v for k,v in (fingerprints or {}).items() if k!='contexts'} if fingerprints else None),
                    selfplay_incumbent=incumbent,
                    selfplay_opponents=champion_mix.summarize(state,config,mix_receipts) if champion_mix.enabled(config) else None,
                    games_done=done,cumulative_games=state['previous_games']+done,
                    timings=dict(collection_seconds=load_began-began-shadow_seconds,
                        planning_seconds=planning_seconds,
                        teacher_collection_seconds=shadow_seconds,
                        shadow_collection_seconds=shadow_seconds if not is_on(config) else 0.,
                        sampling_seconds=sampling_finished-collected,
                        rehearsal_prepare_seconds=rehearsal_seconds,ppo_seconds=ppo_ended-ppo_began,
                        rehearsal_cleanup_seconds=rehearsal_cleaned-ppo_ended,
                        post_ppo_diagnostics_seconds=ppo_finished-rehearsal_cleaned,
                        value_phase_seconds=updated-ppo_finished,
                        replay_load_seconds=collected-load_began,
                        search_and_distill_seconds=teaching_finished-updated,
                        final_diagnostics_seconds=diagnostics_finished-teaching_finished),execution=records,
                    inference=service.report(),inference_scope='cumulative for this invocation',
                    legacy_modes=dict(Counter(j['provenance']['legacy_mode'] for j in jobs if j['provenance']['legacy_mode'])),
                    historical_opponents=dict(generation_seats=dict(sorted(historical_generations.items())),
                        pool_generations=[e['generation'] for e in state.get('population',[])],
                        sampling=(quality_pool.sampling_description(next_quality)
                                  if quality else '25% initial/IL, 25% recent, 50% older reservoir; unavailable strata fall back')),
                    environment=environment(device),strength='requires fresh post-update evaluation')
                report['collection_gc']=collection_window.report
                report['deferred_release']=deferred.report()  # g7972: the last iteration's objects, freed this collection
                if value_usage is not None:
                    report['host_usage']=dict(value_phase=value_usage,
                        scope='g7972: the main thread over the value phase (getrusage RUSAGE_THREAD) and the machine\'s '
                              'CPU pressure at its end; cpu_share is CPU seconds per wall second')
                report['timings'].update(anchor_probe_seconds=anchor_probe_seconds,
                    entropy_probe_seconds=entropy_probe_seconds,
                    auxiliary_diagnostics_seconds=(local_scoring_report or {}).get('heldout',{}).get('seconds',0.),
                    pool_admission_seconds=diagnostics_finished-pool_admission_began)
                if share is not None:
                    report['curriculum'].update(effective_tables=dict(composition),
                        v4_share_reduced=share['activated'] is not None)
                report['utilization']=iteration_utilization(inference_before,ordinary_inference,records,
                    load_began-began-shadow_seconds,len(games),worker_execution)
                report['utilization']['replay_ingress']=ingress_metrics
                if 'seat_contexts' in config:
                    report['seat_contexts']=dict(config['seat_contexts'],diversity_enabled=False)
                from .review_metrics import gate_diagnostics
                report['gate_diagnostics']=gate_diagnostics(update,value_report,limit_report,quality_report)
                if local_scoring_report is not None:
                    report['local_scoring_auxiliary']=local_scoring_report
                if teacher_report is not None:
                    teacher_report['side_effects'].update(il_kl_health=limit_report,entropy=entropy_report)
                    report['teacher_phase']=teacher_report
                if state.get('local_scoring_adoption'):report['local_scoring_adoption']=state['local_scoring_adoption']
                checkpoint_began=time.monotonic()
                if diversity is not None:
                    assigned=[(j['provenance']['kind'],a) for j in jobs for a in j['provenance']['diversity_assignment']['seats'] if a is not None]
                    completed=[(kind_by_group[g['setup_group']],a) for g in games
                        for a in g['_diversity_assignment']['seats'] if a is not None]
                    diversity.report.update(assigned=dict(Counter(str(a['strategy_id']) for _,a in assigned)),
                        assigned_by_table_role_seat=dict(Counter(f'{kind}/{a["training_role"]}/{a["physical_seat"]}/{a["strategy_id"]}' for kind,a in assigned)),
                        completed=dict(Counter(str(a['strategy_id']) for _,a in completed)),
                        completed_by_table_role_seat=dict(Counter(f'{kind}/{a["training_role"]}/{a["physical_seat"]}/{a["strategy_id"]}' for kind,a in completed)),
                        history_contexts=quality_report.get('context_outcomes',{}) if quality_report else {},
                        fingerprints=(dict(enabled=False,reason='neutral_critic_inputs') if observations_off else fingerprints['contexts'].report),
                        pfsp_context_regime=config['diversity']['context_contract'])
                    report['diversity']=copy.deepcopy(diversity.report)
                anchor_commit=policy_anchor.checkpoint_state(state)
                search_value_payload=search_values.payload(iteration+1) if search_values is not None else None
                if 'native_backend' in state:
                    from brass_ai.rust_backend.lab_replay_compat import execution
                    native_execution=execution()
                    report['native_backend']=dict(mode=state['native_backend']['mode'],
                        qualification=state['native_backend']['qualification'],collection=ordinary.last_collection_report,
                        execution=native_execution)
                if search_value_report is not None: report['search_value']=search_value_report
                identity=save_checkpoint(output,model,optimizer,step=iteration+1,
                    training=dict(mode='step5-population-ppo',recipe=update['format'],
                        parent=current,signature=digest(signature),fresh_run=run.relative_to(root).as_posix(),initialization='random-lineage',
                        **({'startup_initialization':state['startup_initialization']} if startup.enabled(config) else {}),
                        **({'auxiliary_initialization':state['auxiliary_initialization']} if 'auxiliary_initialization' in state else {}),
                        evidence=dict(iteration=iteration,games_done=done,report=(directory/'report.json').relative_to(root).as_posix(),
                                      update_digest=digest(update)),
                        **({'il_kl_limit':next_limit} if next_limit is not None else {}),
                        **({'policy_anchor':anchor_commit} if anchor_commit is not None else {}),
                        **({'exploration':exploration_state} if exploration_state is not None else {}),
                        **({'teacher_phase':teacher_phase.payload(iteration+1)} if teacher_phase is not None else {}),
                        **({'native_backend':state['native_backend']} if 'native_backend' in state else {}),
                        **({'native_backend_execution':native_execution} if 'native_backend' in state else {}),
                        **({TRANSFER_KEY:state[TRANSFER_KEY]} if TRANSFER_KEY in state else {}),
                        **({'search_value':search_value_payload} if search_value_payload is not None else {}),
                        **({'v4_share_gate':share} if share is not None else {}),
                        **({'actor_value_phases':phases.payload()} if phases is not None else {}),
                        **({'local_scoring_auxiliary':local_scoring.payload(iteration+1)} if local_scoring is not None else {}),
                        **({'domino':diversity.payload()} if diversity is not None else {}),
                        **({'quality_pool_digest':quality_pool.state_digest(next_quality)} if quality else {})))
                report['post_update_model_id']=identity
                report['timings']['checkpoint_seconds']=time.monotonic()-checkpoint_began
                # g3658: the commit, timed (it was the iteration's unmeasured remainder); reports and state are compact JSON.
                commit_began=time.monotonic()
                commit=dict(teacher_finish_seconds=teacher_finished-diagnostics_finished,
                    report_assembly_seconds=checkpoint_began-teacher_finished)
                write_json(directory/'report.json',report,compact=True)
                commit['report_write_seconds']=time.monotonic()-commit_began
                entry=dict(path=output.relative_to(root).as_posix(),sha256=sha(output),model_id=identity,generation=iteration+1)
                state.update(iteration=iteration+1,games_done=done,next_seed=cursor,context_counter=context_counter,
                    history=state['history']+[entry],next_search_games=next_search,
                    search_seconds=search_seconds,ordinary_seconds=ordinary_seconds)
                if next_limit is not None:state['il_kl_limit']=next_limit
                if diversity is not None:state['domino_state_digest']=digest(diversity.pending)
                if teacher_phase is not None:
                    state['teacher_phase']=teacher_phase.payload(iteration+1)
                    state['teacher_seed_cursor']=teacher_phase.cursor
                if search_value_payload is not None:
                    from .search_value_iteration import stamp
                    state['search_value']=stamp(search_value_payload)
                if anchor_commit is not None:state['policy_anchor']=anchor_commit
                if exploration_state is not None:state['exploration']=exploration_state
                if quality:
                    for member in next_quality['members']:
                        if member['generation']==iteration+1 and not v4_history.bot(member):member.update(entry)
                    state['quality_pool']=next_quality
                if champion_mix.enabled(config):state['champion_mix']['transition_tables']+=transition_added
                state['recent_training']=(state.get('recent_training',[])+[dict(iteration=iteration,games_done=done,
                    v4_share_gate=report['v4_share_gate'],
                    panel_gates=report['panel_gates'],
                    policy_anchor=report['policy_anchor'],rating_coverage=report['rating_coverage'],
                    exploration_rollout=exploration_settings,entropy_control=entropy_report,
                    entropy_schedule=report['entropy_schedule'],entropy_measurement=entropy_measurement,
                    exploration_metrics=diagnostics.get('exploration_metrics'),
                    quality_pool=quality_report,
                    il_kl_limit=limit_report,rehearsal_schedule=rehearsal_status,
                    value_phase=value_report,
                    local_scoring_auxiliary=report.get('local_scoring_auxiliary'),
                    diversity=report.get('diversity'),
                    health_counts=diagnostics.get('health_counts'),
                    health_by_composition={k:v.get('health_counts') for k,v in diagnostics.get('by_composition',{}).items()},
                    sampling=sampling,curriculum=report['curriculum'],
                    learning_rate=config['learning_rate'],learning_rate_schedule=update.get('learning_rate_schedule'),
                    actor={k:v for k,v in update.items() if k not in ('timings','memory')},
                    search={k:v for k,v in search.items() if k not in ('collection','updates')})])[-2:]
                if teacher_report is not None:state['recent_training'][-1]['teacher_phase']=teacher_report
                # The previous cleanup's purge ran beside this iteration; finish it before committing.
                joining=time.monotonic();commit['lineage_seconds']=joining-commit_began-commit['report_write_seconds']
                previous_purge=background_purge.join()
                commit['purge_join_seconds']=time.monotonic()-joining
                if previous_purge is not None:report['previous_cleanup_purge']=previous_purge
                if revised:
                    from .retention import update_population
                    populating=time.monotonic()
                    update_population(root,run,state,config['population'])
                    commit['population_seconds']=time.monotonic()-populating
                writing=time.monotonic()
                write_json(state_path,state,compact=True)
                commit['state_write_seconds']=time.monotonic()-writing
                cleaning=time.monotonic();owner_seconds={}
                commit_cleanups(state_path,state,iteration+1,search_values=search_values,
                                owners=(teacher_phase,local_scoring,phases,diversity),timings=owner_seconds)
                commit_ended=time.monotonic();commit['owner_cleanup_seconds']=commit_ended-cleaning
                commit['owner_cleanup_parts']=owner_seconds
                if revised:
                    evaluation_began=time.monotonic()
                    from .champion import schedule as schedule_champion
                    if champion_enabled(config):
                        with torch.random.fork_rng(devices=[]):
                            report['champion_gate']=schedule_champion(root,run,state,service,ordinary)
                    schedule_evaluations(root,run,state,device,mono,inference_devices=inference_devices)
                    if quality:
                        context_seconds_before=state.get('context_evaluation',{}).get('timing',{}).get('added_seconds',0.)
                        with torch.random.fork_rng(devices=[]):
                            report['strength_rating']=schedule_ratings(root,run,state,config,device=device,mono=mono,inference_devices=inference_devices)
                            report['temperature_rating']=schedule_temperature(root,run,state,config,device=device,mono=mono,inference_devices=inference_devices)
                        if 'context_evaluation' in state:
                            ctx=state['context_evaluation']
                            report['context_evaluation']=dict(activation_generation=ctx['activation_generation'],
                                next_due_generation=ctx['next_due_generation'],pending=ctx['pending'],
                                latest=ctx['panels'][-1] if ctx['panels'] else None,latest_visualization=ctx['latest_visualization'])
                            report['timings']['context_evaluation_seconds']=ctx['timing']['added_seconds']-context_seconds_before
                        if fixed_probe is not None and 'policy_anchor' in config and not observations_off:
                            anchor_values,anchor_transition=policy_anchor.prepare(root,run,state,config,fixed_probe,model)
                            policy_anchor.console(anchor_transition)
                            report['anchor_transition']=anchor_transition
                            exploration_state,floor_transition=exploration.anchor_floor_transition(config,exploration_state,state.get('policy_anchor'))
                            if floor_transition:report['entropy_floor_transition']=floor_transition
                    report['timings']['evaluation_seconds']=time.monotonic()-evaluation_began
                    from .training_revision_g6670 import removes_parent_checkpoints
                    if quality and removes_parent_checkpoints(config):
                        # g6670: once, after the first committed iteration, the retired rating checkpoints stored in
                        # the parent run are removed there where nothing pins them (rating_parent_cleanup).
                        from .rating_parent_cleanup import cleanup as parent_rating_cleanup
                        parent_cleanup=parent_rating_cleanup(root,run,state,generation=state['iteration'])
                        if parent_cleanup is not None:
                            report['parent_rating_cleanup']=parent_cleanup
                            for where,item in parent_cleanup['parents'].items():
                                print(f'g6670 parent rating cleanup {where}: {item["status"]}; {item["removed"]} of '
                                      f'{item["planned"]} weights files removed ({item["removed_bytes"]/2**30:.2f} GiB), '
                                      f'{item["kept_pinned"]} kept (still pinned), {item["missing"]} already gone'
                                      +(f'; {item["reason"]}' if item.get('reason') else ''),flush=True)
                    from .retention import scheduled_prune
                    cleanup_began=time.monotonic()
                    report['cleanup']=scheduled_prune(root,run,config['retention'],background=background_purge)
                    report['timings']['cleanup_seconds']=time.monotonic()-cleanup_began
                    trimming=time.monotonic()
                    service.trim([e['model_id'] for e in state['population']]+[identity]+
                                 ([state['champion']['model_id']] if incumbent else [])+
                                 ([state['champion_mix'][k]['model_id'] for k in ('anchor','previous')] if champion_mix.enabled(config) else []))
                    commit['trim_seconds']=time.monotonic()-trimming
                # g3658: the iteration's one full collector pass (collection_gc), after the commit.
                # g7972: device memory too, so a cycle holding tensors runs the pass early during a quiet stretch.
                iteration_gc=collection_window.finish(device_bytes=(lambda:torch.cuda.memory_allocated(device))
                                                      if torch.device(device).type=='cuda' else None)
                if iteration_gc is not None:
                    report['iteration_gc']=iteration_gc
                    from .collection_gc import persist_census
                    persist_census(iteration_gc,run,iteration)  # g7765: the census survives retention
                report['commit_timings']=dict(commit,scope='Commit work between final diagnostics and evaluation, and the inference-cache trim')
                report['timings'].update(commit_seconds=(checkpoint_began-diagnostics_finished)+(commit_ended-commit_began),
                    trim_seconds=commit.get('trim_seconds',0.),
                    gc_full_collection_seconds=iteration_gc['full_collection']['seconds'] if iteration_gc else 0.)
                report['timings']['iteration_seconds']=time.monotonic()-began
                gpu_phases.mark('teaching_commit_and_evaluation')
                gpu=gpu_phases.take()
                if gpu is not None:report['gpu_memory']=gpu
                write_json(directory/'report.json',report,compact=True)
                from .context_evaluation import record_iteration_time
                record_iteration_time(root,run,state,report)
                summaries.append(report);summaries=summaries[-2:]
                control=update.get('lr_controller')
                controller_line=(f' LRmult={control["multiplier_after"]:.3f} {control["mode"]}:{control["decision"]}' if control else '')
                if share is not None:
                    controller_line+=f' v4={composition["legacy"]}/{len(games)}[{"reduced" if share["activated"] else "base"}]'
                if entropy_report:
                    controller_line+=f' q=3 eps={config["exploration"]:.2f} explore_age={exploration_settings["age"]}'
                    controller_line+=' entropy='+','.join(f'{g}:{v["effective_alpha"]:.5f}' for g,v in entropy_report['groups'].items())
                    if report.get('entropy_schedule'):
                        schedule=report['entropy_schedule']
                        controller_line+=f' anneal={schedule["progress"]}/{schedule["ramp_iterations"]} held={schedule["held"]} {schedule["reason"]}'
                        if schedule.get('one_time_raise'):
                            controller_line+=f' entropy_raise={schedule["one_time_raise"]["step"]}/{schedule["one_time_raise"]["ramp_iterations"]}'
                        if schedule['waiting_for_insolvency_step']:
                            from .entropy_schedule import automatic
                            controller_line+=(' REWARD_AUTO_NEXT' if automatic(config) else ' REWARD_STEP_PENDING')
                    elif entropy_report['mode']=='off':controller_line+='(fixed)'
                    elif 'floor_ratio_by_group' in entropy_report:
                        controller_line+=' Hfloor='+','.join(f'{g}:{v:.2f}' for g,v in entropy_report['floor_ratio_by_group'].items())+'*baseline'
                        controller_line+=('(anchor-promotions='+str(entropy_report['floor_anchor_promotions'])+')'
                            if 'floor_anchor_promotions' in entropy_report else '(fixed)')
                        if report.get('entropy_floor_transition'):
                            controller_line+=' next_Hfloor='+','.join(f'{g}:{v:.2f}' for g,v in report['entropy_floor_transition']['floor_ratio_after'].items())
                    elif entropy_report['floor_decay_per_iteration']==1.:
                        controller_line+=f' Hfloor={entropy_report["floor_start_ratio"]:.2f}*baseline(fixed)'
                if phases is not None:
                    gate=update['gae']['gate']
                    controller_line+=f' GAE={gate["lambda_used"]:.2f}->{gate["lambda_next"]:.2f} value_steps={value_report["optimizer_steps"]}'
                    controller_line+=f'/{value_report["attempted_steps"]} value_stop={value_report["early_stop_reason"] or "none"}'
                    clipping=value_report.get('gradient_clipping')
                    if clipping and clipping['steps']:
                        # g5402: PPG's clipped/attempted steps at its own clip, and the median pre-clip norm.
                        controller_line+=(f' value_clip={clipping["clipped_steps"]}/{clipping["steps"]}@{clipping["max_norm"]:g}'
                            f' value_gnorm={clipping["pre_clip_norm"]["median"]:.2f}')
                    controller_line+=(f' value_lr={value_report["learning_rate"]:.2g}' if value_report['enabled'] else ' PPG=off')
                    if (value_report.get('learning_rate_source') or {}).get('source')=='ppo-last-applied':
                        controller_line+=f' value_peak={value_report["peak_learning_rate"]:.2g}[PPO]'
                    if value_report.get('beta_mode')=='adaptive-up-down':
                        controller_line+=f' PPGbeta={value_report["beta_clone_final"]:g}->{value_report["beta_clone_next"]:g}'
                    if update.get('value_gradient',{}).get('mode')=='detach-encoder':controller_line+=' critic=PPO-heads/PPG-shared'
                    if update.get('value_preservation'):
                        preservation=update['value_preservation']
                        controller_line+=f' critic=preserve Vkeep={preservation["end_weighted_objective"]:.5f} Vdrift={preservation["utility_probe_rms"]:.5f}'
                    if value_report.get('schedule'):
                        controller_line+=(f' PPG={"phase" if value_report["scheduled"] else "waiting"}'
                            f' next=g{value_report["schedule"]["next_phase"]}'
                            f' ages={len(value_report["buffer"]["ages"])}'
                            f' budget={value_report.get("planned_steps",0)}steps'
                            f' epochs={value_report["epoch_controller"]["cap_used"]}->{value_report["epoch_controller"]["cap_next"]}'
                            f' epoch_gate={value_report["epoch_controller"]["decision"]}')
                    if value_report.get('acceptance_steps'):
                        controller_line+=f' value_intervals={value_report["accepted_intervals"]}/{len(value_report["interval_reports"])}'
                    stage=gate.get('stage_evidence')
                    if stage:
                        controller_line+=(f' GAE-health={gate["healthy_streak"]}/{stage["required_iterations"]}'
                            f' {stage.get("source","ppg").upper()}-critic-window={stage["accepted_steps"]}steps/{stage["accepted_iterations"]}iters')
                    split=value_report.get('split') or {}
                    v4_holdout=split.get('by_table',{}).get('legacy')
                    if v4_holdout and not retired_v4:controller_line+=f' v4_holdout={v4_holdout["heldout_games"]}/{v4_holdout["games"]}'
                    if diversity is not None:
                        controller_line+=f' DOMiNO={diversity.config["mode"]}:{diversity.report.get("readiness","pending")}'
                    if phases.buffer:
                        controller_line+=f' value_rows={value_report["distinct_current_rows_used"]}+{value_report["distinct_previous_rows_used"]}'
                    if phases.critic_state is not None:
                        controller_line+=f' snapshots={int(phases.critic_state["snapshots_active"])}@{phases.critic_state["snapshot_weight"]:.2f}'
                        controller_line+=critic_data.recovery_console(value_report.get('critic_rollout',{}))
                        controller_line+=' GAE-mixed='+','.join(f'{k}:{v["lambda_next"]:.2f}[{v["streak"]}/10]'
                            +(f'({v["evidence"]["mixed"]["games"]}g/{v["evidence"]["minimum_games"]},'
                              f'{v["evidence"]["contributing_iterations"]}i)' if 'evidence' in v else '')
                            for k,v in gate['table_gate'].items() if v.get('status')!='retired')
                if limit_report:
                    if observations_off:controller_line+=' AnchorKL=off'
                    else:controller_line+=(f' AnchorKL[g{limit_report["anchor_reference"]["generation"]}]='
                        f'{limit_report["measurement"]["kl_mean"]:.4f}/{limit_report["limit_after"]:.4f}'
                        f' group_limit={limit_report["group_limit_after"]:.4f} {limit_report["decision"]}'
                        f' LRraise={int(limit_report["lr_increases_permitted_by_anchor"])}')
                    transition=report.get('anchor_transition') or {}
                    if transition.get('decision')=='promote':
                        controller_line+=f' next_anchor=g{transition["reference_generation"]}'
                    checks=report['gate_diagnostics']
                    controller_line+=f' health={"ok" if checks["health_ok"] else ",".join(checks["health_reasons"])}'
                if quality_report:
                    controller_line+=f' history={quality_report["size"]}/{quality_report["max_members"]} {quality_report["admission"]["reason"]}'
                    controller_line+=quality_pool.pfsp_pool.console(quality_report)
                from .review_metrics import mixed_ev_console
                controller_line+=mixed_ev_console(report['gate_diagnostics'])
                if report.get('local_scoring_auxiliary'):
                    aux=report['local_scoring_auxiliary']
                    controller_line+=(f' local={aux["mode"]}@{aux["shared_gradient_scale"]:.2f}'
                        f' rows={aux["retained"]["rows"]}/{aux["available"]["rows"]}'
                        f' head_steps={aux["companion_steps"]["ppo"]}+{aux["companion_steps"]["ppg"]}')
                    if aux.get('ownership_stop'):
                        # g3318: the heads' own held-out owner-CE stop (kept/attempted head steps, CE before -> after).
                        stop=aux['ownership_stop'];ce=lambda x:'-' if x is None else f'{x:.4f}'
                        controller_line+=(f' aux_ce={ce(stop["before"] and stop["before"]["owner_ce"])}->'
                            f'{ce(stop["after"] and stop["after"]["owner_ce"])}'
                            f' aux_kept={stop["kept_head_steps"]}/{stop["attempted_head_steps"]}'
                            f' heads_only={stop["head_only_steps"]} aux_stop={stop["stop_reason"]}')
                        if stop['before'] and stop['before'].get('rail_end_owner_ce') is not None:
                            # g4770: the restored Rail-end head's held-out CE (reported; Canal/Rail decide the stop).
                            controller_line+=(f' railend_ce={ce(stop["before"]["rail_end_owner_ce"])}->'
                                f'{ce(stop["after"] and stop["after"]["rail_end_owner_ce"])}')
                    search_aux=(report.get('value_phase') or {}).get('search_auxiliary')
                    if search_aux:
                        # g3423: search-table roots mixed into the PPG batches; their validation tables pooled in the stop.
                        ce=lambda x:'-' if x is None else f'{x:.4f}'
                        held=search_aux.get('heldout_owner_ce') or {};pick=lambda d:d and d['owner_ce']
                        crit=search_aux.get('criterion') or {}
                        shown=search_aux.get('presented') or {};kept=search_aux.get('kept') or {}
                        controller_line+=(f' search_aux={(search_aux.get("train") or {}).get("rows",0)}rows/'
                            f'{(search_aux.get("train") or {}).get("games",0)}games'
                            f' search_held={(search_aux.get("heldout") or {}).get("games",0)}games'
                            f' search_ce={ce(pick(held.get("before")))}->{ce(pick(held.get("after")))}'
                            f' aux_crit={ce(crit.get("before"))}->{ce(crit.get("after"))}'
                            f' search_kept={kept.get("heads_rows",0)}/{shown.get("rows",0)}'
                            + (f' search_skip={search_aux["reason"]}' if search_aux.get('reason') else ''))
                        kinds=(search_aux.get('train') or {}).get('kinds') or {}
                        if set(kinds)-{'turn'}:
                            # g3471: the expanded rows by kind (turn starts, second actions, sampled decisions).
                            controller_line+=(f' search_rows={kinds.get("turn",0)}+{kinds.get("second",0)}'
                                              f'+{kinds.get("sampled",0)}')
                    if 'warmup' in aux:
                        warmup=aux['warmup'];next_stage=warmup['after_commit']
                        controller_line+=(f' aux_stage={warmup["before"]["stage"]}'
                            f' fit={warmup["retained_fitting_steps"]}steps/{warmup["distinct_fitting_games"]}games'
                            f' aux_next={next_stage["encoder_gradient_multiplier"]:.2f}')
                teacher_line=(f'teacher rows={search.get("teacher_rows",0)} steps={search.get("optimizer_steps",0)}')
                if teacher_report is not None:
                    tt=teacher_report['term']
                    teacher_line=(f'teacher={teacher_report["mode"]} labels={teacher_report["collection"].get("labels",0)} '
                        f'beta={tt.get("beta")} share={tt.get("share",{}).get("median")} '
                        f'heldout_dKL={teacher_report["heldout"]["delta"]["all"]}')
                    if 'movement' in teacher_report['heldout']:
                        # g3270 validation tables: the policy's own movement on them, and the pull toward the teacher.
                        teacher_line+=(f' heldout_move={teacher_report["heldout"]["movement"]["all"]}'
                                       f' heldout_pull={teacher_report["heldout"]["pull"]["all"]}')
                    if 'soft' in tt:
                        # g3423 soft policy S1: stage, fit on the label rows, trunk share, movement, validation tables.
                        sp=tt['soft'];sh=teacher_report['heldout'].get('soft') or {}
                        g4=lambda v:'None' if v is None else f'{v:.4g}'
                        teacher_line+=(f' soft={sp["stage"]}:{sp["multiplier"]:.1f} soft_kl={g4(sp["kl"]["first"])}->{g4(sp["kl"]["last"])}'
                            f' soft_share={g4(sp["share"]["median"])} soft_moved={g4(sp["head_change"])}'
                            + (f' soft_heldout={g4((sh.get("before") or {}).get("kl"))}->'  # g6230: before and after PPO
                               f'{g4((sh.get("after_ppo") or {}).get("kl"))}(ppo)'
                               f' soft_rate={g4(sp["learning_rate"]["last"])}' if 'after' not in sh else
                               f' soft_heldout={g4((sh.get("before") or {}).get("kl"))}->'
                               # g4475: the after-PPO check between them, when measured.
                               + (f'{g4(sh["after_ppo"].get("kl"))}(ppo)->' if sh.get('after_ppo') else '')
                               + f'{g4((sh.get("after") or {}).get("kl"))}'))
                    qualification=tt.get('gradient_qualification') or {}
                    if qualification:
                        teacher_line+=(f' grad_qualification={"passed" if qualification["passed"] else "pending"}'
                            f' fixed_beta={tt.get("fixed_beta")} target={qualification["target"]}')
                    if 'adaptive_beta' in tt:
                        beta = tt['adaptive_beta']
                        teacher_line += ((f' beta_eta={beta["eta"]:g}' if 'eta' in beta else '')
                                         + (f' beta_rho={beta["rho"]:g}' if 'rho' in beta else '')
                                         + f' beta_next={beta["beta_next"]:.6g} actor_norm={beta["actor_norm_mean"]}'
                                         f' teacher_raw_norm={beta["raw_teacher_norm_mean"]} ema_share={beta["ema_share"]}')
                    if 'beta_remeasurement' in tt:
                        measurement = tt['beta_remeasurement']
                        if 'measured_generation' not in measurement:
                            teacher_line += ' beta_remeasurement=pending'
                        elif measurement['measured_generation'] == iteration:
                            teacher_line += f' beta_remeasurement=accepted:{measurement["beta"]:.6g}'
                from .ppo_kl_control import sampled_console
                print(f'Recovery generation {iteration+1}: {done} games, {update["optimizer_steps"]} PPO steps; '
                      f'collect={report["timings"]["collection_seconds"]:.1f}s prepare={collected-load_began:.1f}s '
                      f'rehearsal={rehearsal_seconds:.1f}s PPO={report["timings"]["ppo_seconds"]:.1f}s '
                      f'value_phase={report["timings"]["value_phase_seconds"]:.1f}s '
                      f'teacher={report["timings"]["search_and_distill_seconds"]:.1f}s '
                      +(f'{"teacher_collect" if is_on(config) else "shadow_collect"}={shadow_seconds:.1f}s ' if shadow_collector is not None else '')+
                      f'diagnostics={report["timings"]["post_ppo_diagnostics_seconds"]+report["timings"]["final_diagnostics_seconds"]:.1f}s '
                      f'eval={report["timings"].get("evaluation_seconds",0):.1f}s cleanup={report["timings"].get("cleanup_seconds",0):.1f}s; '
                      f'total={report["timings"]["iteration_seconds"]:.1f}s; '
                      f'NN batch mean={report["utilization"]["mean_inference_batch"]:.2f}; '
                      f'LR={update["learning_rates"][0]:.1e}{controller_line} '
                      f'{"KLT1" if "opening_objective" in update else "KLcat"}={update.get("categorical_probe",{}).get("categorical_kl",0.):.5f} '
                      + (f'KLbehavior={update["categorical_probe"]["behavior_categorical_kl"]:.5f} ' if 'opening_objective' in update else '') +
                      sampled_console(update) +
                      f'KLstop={update.get("kl_guard",{}).get("stop_reason") or "none"} '
                      f'value={update["epochs"][-1]["value"]:.4f}; '
                      f'insolvency events={update["insolvency"].get("events",0)} '
                      f'mean cost={update["insolvency"].get("mean_cost_per_trajectory",0):.4f}; '
                      +teacher_line,flush=True)
                # g3471: self-play learner VP by table type (standard tables and cotton exploration tables).
                tables=(report.get('economy') or {}).get('cotton_by_selfplay') or {}
                if tables and all('vp_sum' in tables[k] for k in tables):
                    shown=[('all',sum(t['vp_sum'] for t in tables.values()),sum(t['seat_games'] for t in tables.values()),
                            sum(t['tables'] for t in tables.values()))]+[(name,tables[key]['vp_sum'],tables[key]['seat_games'],tables[key]['tables'])
                            for key,name in (('standard_exploration','standard'),('cotton_exploration','cotton')) if key in tables]
                    print('Self-play mean final VP per learner seat: '+', '.join(
                        f'{name} {vp/seats:.2f} ({count} tables)' for name,vp,seats,count in shown if seats),flush=True)
                from . import entropy_schedule as anneal
                if anneal.automatic(config) and anneal.waiting(exploration_state[anneal.KEY]):
                    # Checkpoint, caches, ratings and compact history are fully
                    # committed. Close all workers before the outer loop adopts
                    # the next reward through the normal verified resume path.
                    break
            deferred.join()  # g7972: a release still running ends before the workers close
    return dict(run=str(run),completed_iteration=state['iteration'],checkpoint=state['history'][-1],
                best=state.get('champion'),summaries=summaries,
                summary_scope='latest two iterations; bounded compact older metrics in retention-history.json')


def commit_cleanups(state_path,state,generation,*,search_values=None,owners=(),timings=None):
    """Run the cleanups that wait for a durable commit, then save what they recorded.

    The cleanups delete superseded files and write what they deleted into this
    iteration's reports, which state['recent_training'] shares (the value phase's
    `buffer.committed_cleanup`). Saving again keeps state.json equal to the live
    state. Rating compaction's stale-writer guard compares the two. A rated
    iteration saved its slot before compacting and hid this; an iteration the
    rating cadence skips (g3180) does not.

    g3658: owners that check the durable commit read it from the state just written
    (``committed_state``), instead of parsing the 20 MB state.json again each.
    g5466: `timings` (a dict) receives each owner's seconds by class name, and the state write's.
    """
    clock=time.monotonic
    def timed(name,began):
        if timings is not None:timings[name]=timings.get(name,0.)+clock()-began
    began=clock()
    if search_values is not None:search_values.committed(state);timed(type(search_values).__name__,began)
    for owner in owners:
        if owner is None:continue
        began=clock()
        if getattr(owner,'committed_state',False):owner.committed(generation,state=state)
        else:owner.committed(generation)
        timed(type(owner).__name__,began)
    began=clock()
    write_json(state_path,state,compact=True);timed('state_write',began)


def schedule_evaluations(root,run,state,device,mono,*,inference_devices=None):
    """Committed game-count schedule; evaluation never advances the train cursor."""
    from brass_ai.step5.evaluation import evaluation_config
    from .evaluation import evaluate
    from .resume import evaluation_directory
    config=state['signature']['config'];schedule=config['evaluation_schedule']
    if not schedule['enabled']: return
    for name,interval,lineups in [('monitor',schedule['monitor_every_games'],['recent-neural']),
                                ('broader',schedule['broader_every_games'],['mixed-neural','mixed-v3'])]:
        slot=state['games_done']//interval
        if slot==0 or any(e['panel']==name and e['slot']>=slot for e in state['evaluations']): continue
        candidate=state['history'][-1];available=state['population']+[state['evaluation_anchor']]
        refs=list({e['model_id']:e for e in available if e['model_id']!=candidate['model_id']}.values())
        # Defer broader panels until two independently frozen neural versions exist.
        if len(refs)<(2 if name=='broader' else 1): continue
        # A four-game alarm against a moving near-neighbour can hide regression
        # from IL. Keep its size/frequency, but compare against the fixed anchor.
        refs=[state['evaluation_anchor']] if name=='monitor' else refs[-2:]
        if refs[0]['model_id']==candidate['model_id']:continue
        cfg=evaluation_config(config,setups=schedule[name+'_setups'],seed=schedule['seed']+slot*1000,
            lineups=lineups,include_legacy=name=='broader',panel='development',use_search=False)
        directory=evaluation_directory(root,run,state,f'{name}-{slot:04d}')
        result=evaluate(root,directory,candidate['path'],[r['path'] for r in refs],cfg,device=device,mono=mono,inference_devices=inference_devices)
        require(result['failed_games']==0,'Incomplete scheduled evaluation')
        state['evaluations'].append(dict(panel=name,slot=slot,games_done=state['games_done'],candidate=candidate,
            references=refs,games=result['games'],spec_sha256=sha(directory/'spec.json'),
            report=directory.relative_to(root).as_posix()+'/report.json',report_sha256=sha(directory/'report.json')))
        write_json(run/'state.json',state)
