"""Strict recovery schemas; optimizer batch and memory microbatch are distinct."""
import math
import copy
from brass_ai.learning.contracts import require
from brass_ai.search.common import SearchConfig

# Training-only defaults; evaluation/laptop SearchConfig defaults stay intact.
SEARCH_EVERY_GAMES=160
SEARCH_COLLECTIONS_PER_ITERATION=2
# None disables only cumulative admission; each reserved turn still has a clock.
SEARCH_WALL_FRACTION=None
SEARCH_SECONDS=12.0
SEARCH_WORKERS=4
TEACHER_SEARCH_WORKERS=8
# Completed evidence in the saved 12-second lab searches suggests these
# provisional work caps (rounded phase upper quartiles, at least four paths per
# worker). These are attempts across the WHOLE forest/turn, not per worker.
TEACHER_WORK_BUDGET = dict(contract='teacher-turn-work/1.1.0',mode='simulations',watchdog_seconds=120.0,
    simulations_per_phase=dict(canal_early=32,canal_late=16,rail_early=16,rail_late=16))
LEGACY_OPPONENT_WORK_BUDGET = dict(contract='legacy-opponent-turn-work/1.1.0',
    mode='simulations',simulations_per_turn=16,watchdog_seconds=120.0)
NN_WORK_BUDGET = dict(contract='nn-turn-work/1.0.0',mode='simulations',
    simulations_per_turn=16,watchdog_seconds=120.0)
# Keep the work contracts above readable for archived data and explicit small
# comparisons. These versioned whole-turn clocks are the active Step 5 defaults.
TEACHER_TIME_BUDGET_V1 = dict(contract='teacher-turn-time/1.0.0',mode='time',seconds_per_turn=12.0)
TEACHER_PHASE_TIME_BUDGET_V1 = dict(contract='teacher-turn-time/1.1.0',mode='time',
    seconds_per_phase=dict(canal_early=12.0,canal_late=12.0,rail_early=12.0,rail_late=24.0))
TEACHER_PHASE_TIME_BUDGET_V2 = dict(contract='teacher-turn-time/1.1.0',mode='time',
    seconds_per_phase=dict(canal_early=12.0,canal_late=12.0,rail_early=16.0,rail_late=24.0))
TEACHER_PHASE_TIME_BUDGET_V3 = dict(contract='teacher-turn-time/1.1.0',mode='time',
    seconds_per_phase=dict(canal_early=12.0,canal_late=16.0,rail_early=20.0,rail_late=20.0))
TEACHER_PHASE_TIME_BUDGET_V4 = dict(contract='teacher-turn-time/1.1.0',mode='time',
    seconds_per_phase=dict(canal_early=9.0,canal_late=9.0,rail_early=12.0,rail_late=16.0))
TEACHER_PHASE_TIME_BUDGET_V5 = dict(contract='teacher-turn-time/1.1.0',mode='time',
    seconds_per_phase=dict(canal_early=9.0,canal_late=12.0,rail_early=12.0,rail_late=12.0))
TEACHER_TIME_BUDGET = copy.deepcopy(TEACHER_PHASE_TIME_BUDGET_V5)
LEGACY_TIME_BUDGET = dict(contract='legacy-opponent-turn-time/1.0.0',mode='time',seconds_per_turn=1.0)
NN_TIME_BUDGET = dict(contract='nn-turn-time/1.0.0',mode='time',seconds_per_turn=12.0)
ARCHIVED_TIME_CONFIG_MIGRATION = 'step5-whole-turn-time/1.0.0'
ARCHIVED_PHASE_TIME_CONFIG_MIGRATION = 'step5-phase-teacher-time/1.0.0'
ARCHIVED_EARLY_RAIL_TIME_CONFIG_MIGRATION = 'step5-phase-teacher-time/1.1.0'
TIME_CONFIG_MIGRATION = 'step5-phase-teacher-time/1.2.0'
PPO_MICROBATCH_CONFIG_MIGRATION = 'step5-ppo-batching-2048-524288/1.0.0'
THROUGHPUT_CONFIG_MIGRATION = 'step5-throughput-512-131072/1.0.0'


def throughput_config(config):
    """Reviewed execution settings; no optimizer/evidence reset or recipe edit."""
    result=copy.deepcopy(config)
    result['update'].update(microbatch_size=512,max_candidate_cells=131072,preparation_workers=4)
    # Looser padding and model cohorts lost the bounded CPU comparison. Keep
    # established scheduling; expose the knobs for an isolated GPU benchmark.
    result['execution'].update(padding_ratio=2.,model_cohorts=False)
    return result


def ppo_microbatch_config(config):
    """Explicit memory-partition limits; effective optimizer batch stays fixed."""
    result=copy.deepcopy(config)
    require(type(result.get('update')) is dict and
        type(result['update'].get('microbatch_size')) is int and result['update']['microbatch_size']>0,
        'Missing PPO microbatch configuration')
    result['update']['microbatch_size']=2048
    result['update']['max_candidate_cells']=524288
    return result


def time_budget(value):
    return isinstance(value,dict) and value.get('mode')=='time'


def _time_fields(value,default):
    require(value==default and set(value)==set(default) and
            type(value['seconds_per_turn']) in (int,float),'Invalid whole-turn time contract')
    return value
PPO_LEARNING_RATE=1e-5
# A full 80-turn collection supplies 8 batches of 16 using all 80 positions,
# then 48 second presentations. Missing evidence reduces or skips updates;
# a surviving decision is never repeated to fill an otherwise empty batch.
DISTILLATION=dict(min_samples=16,min_games=2,min_samples_per_phase=2,batch_size=16,max_reuse=2)
# Policy-only teacher phases never fit these auxiliary outcome targets.
# Diagnostics are independently opt-in
# until their full-iteration overhead has been measured on representative runs.
TEACHER_VALUE=dict(contract='teacher-outcome-value/1.0.0',enabled=False,loss_weight=.1,
    teacher_fraction=.25,samples_per_game=24,max_samples=128,max_reuse=2,
    diagnostics=False,probe_positions=128)


def teacher_value_config(value=None):
    # Fresh recipes explicitly write TEACHER_VALUE. Omission belongs to older
    # signed configurations and must retain their policy-only teaching behavior.
    value=copy.deepcopy(dict(TEACHER_VALUE,enabled=False) if value is None else value)
    require(type(value) is dict and set(value)==set(TEACHER_VALUE) and
            value['contract']==TEACHER_VALUE['contract'],'Invalid teacher auxiliary value contract')
    require(all(type(value[k]) is bool for k in ('enabled','diagnostics')),'Invalid teacher value switches')
    for key,limit in (('samples_per_game',128),('max_samples',128),('max_reuse',2),('probe_positions',128)):
        require(type(value[key]) is int and 1<=value[key]<=limit,'Invalid bounded teacher value '+key)
    for key in ('loss_weight','teacher_fraction'):
        require(type(value[key]) in (int,float) and math.isfinite(value[key]) and 0<value[key]<1,
                'Invalid teacher value '+key)
    return value


def teacher_search_config(options):
    """Training defaults without changing standalone/evaluation search clocks."""
    return SearchConfig(**dict({'seconds':SEARCH_SECONDS,'workers':SEARCH_WORKERS,
                               'pending_paths':2,'batch_size':2},**options)).validate()


def teacher_work_budget_config(value):
    """Validate current and archived receipts without relabelling old evidence."""
    if value is None:return None
    if time_budget(value):
        if value.get('contract')==TEACHER_TIME_BUDGET_V1['contract']:
            return _time_fields(value,TEACHER_TIME_BUDGET_V1)
        require(set(value)==set(TEACHER_TIME_BUDGET) and value.get('contract')==TEACHER_TIME_BUDGET['contract'],
                'Invalid phase-specific teacher time contract')
        phases=value['seconds_per_phase']
        require(type(phases) is dict and set(phases)==set(TEACHER_TIME_BUDGET['seconds_per_phase']),
                'Missing teacher time phase')
        require(all(type(n) in (int,float) and math.isfinite(n) and 0<n<=120 for n in phases.values()),
                'Teacher phase seconds must be finite and at most 120')
        return value
    _work_fields(value,TEACHER_WORK_BUDGET,'teacher-turn-work/1.0.0')
    phases=value['simulations_per_phase']
    require(type(phases) is dict and set(phases)==set(TEACHER_WORK_BUDGET['simulations_per_phase']),
            'Missing teacher work phase')
    require(all(type(n) is int and 1<=n<=100000 for n in phases.values()),
            'Invalid teacher phase simulation budget')
    return value


def teacher_time_seconds(value,phase=None):
    """Resolve one shared turn clock; no phase means the maximum failure bound."""
    teacher_work_budget_config(value)
    require(time_budget(value),'Expected teacher time budget')
    if 'seconds_per_turn' in value:return value['seconds_per_turn']
    phases=value['seconds_per_phase']
    return max(phases.values()) if phase is None else phases[phase]


def search_wall_fraction(value):
    require(value is None or (type(value) in (int,float) and math.isfinite(value) and 0<value<=.90),
            'Invalid search fraction: use null/None or a number in (0, .90]')
    return value


def legacy_opponent_work_budget_config(value):
    """Lab-only searched opponents, demonstrations and frozen evaluations."""
    if value is None:return None
    if time_budget(value):return _time_fields(value,LEGACY_TIME_BUDGET)
    _work_fields(value,LEGACY_OPPONENT_WORK_BUDGET,'legacy-opponent-turn-work/1.0.0')
    require(type(value['simulations_per_turn']) is int and 4<=value['simulations_per_turn']<=100000,
            'Invalid legacy opponent simulation budget')
    return value


def _work_fields(value,default,archived=None):
    require(type(value) is dict,'Invalid work budget')
    old=value.get('contract')==archived and archived is not None
    require(set(value)==set(default)-({'watchdog_seconds'} if old else set()),'Invalid work budget fields')
    require(value['contract'] in ((default['contract'],archived) if archived is not None else (default['contract'],)) and value['mode']=='simulations',
            'Unknown work budget contract/mode')
    if not old:
        watchdog=value['watchdog_seconds']
        require(type(watchdog) in (int,float) and math.isfinite(watchdog) and 30<=watchdog<=600,
                'Work watchdog must be finite and between 30 and 600 seconds')


def nn_work_budget_config(value):
    if time_budget(value):return _time_fields(value,NN_TIME_BUDGET)
    _work_fields(value,NN_WORK_BUDGET)
    require(type(value['simulations_per_turn']) is int and 1<=value['simulations_per_turn']<=100000,
            'Invalid NN turn simulation budget')
    return value


def current_work_budget(value,default):
    """Explicitly upgrade active configuration, never stored traces/teacher labels."""
    result=copy.deepcopy(default if value is None else value)
    if 'watchdog_seconds' in default and default['contract'].endswith('/1.1.0') and result.get('contract')==default['contract'].replace('/1.1.0','/1.0.0'):
        result.update(contract=default['contract'],watchdog_seconds=default['watchdog_seconds'])
    return result


def time_budget_config(config):
    """Explicit active-recipe upgrade; same-run signature changes require review."""
    if latest_model_recipe(config):
        # This recipe already pins its clocks. Do not replay an archived clock
        # migration merely because its explicit values match an older default.
        teacher_work_budget_config(config['teacher_work_budget'])
        return copy.deepcopy(config)
    result=archived_early_rail_time_budget_config(config)
    # Upgrade only the exact preceding default, preserving custom phase clocks.
    if result['teacher_work_budget']==TEACHER_PHASE_TIME_BUDGET_V2:
        result['teacher_work_budget']=copy.deepcopy(TEACHER_PHASE_TIME_BUDGET_V3)
    return result


def archived_early_rail_time_budget_config(config):
    """Keep the preceding 12/12/16/24 migration's receipts reproducible."""
    result=archived_phase_time_budget_config(config)
    if result['teacher_work_budget']==TEACHER_PHASE_TIME_BUDGET_V1:
        result['teacher_work_budget']=copy.deepcopy(TEACHER_PHASE_TIME_BUDGET_V2)
    return result


def archived_phase_time_budget_config(config):
    """Keep the first phase migration's 12/12/12/24 receipts reproducible."""
    result=copy.deepcopy(config)
    work=teacher_work_budget_config(result.get('teacher_work_budget'))
    archived=not work or work.get('contract')!=TEACHER_PHASE_TIME_BUDGET_V1['contract']
    for key,default,validator in (('teacher_work_budget',TEACHER_PHASE_TIME_BUDGET_V1,teacher_work_budget_config),
                        ('legacy_opponent_work_budget',LEGACY_TIME_BUDGET,legacy_opponent_work_budget_config)):
        validator(result.get(key))
        if key!='teacher_work_budget' or archived:result[key]=copy.deepcopy(default)
    result['search']['seconds']=SEARCH_SECONDS
    fraction=search_wall_fraction(result.get('search_wall_fraction',SEARCH_WALL_FRACTION))
    result['search_wall_fraction']=None if archived else fraction
    if archived and result.get('search_games')==4:result['search_games']=5
    return result


def archived_time_budget_config(config):
    """Exact old migration, solely for validating historical source receipts."""
    result=copy.deepcopy(config)
    for key,default,validator in (('teacher_work_budget',TEACHER_TIME_BUDGET_V1,teacher_work_budget_config),
                        ('legacy_opponent_work_budget',LEGACY_TIME_BUDGET,legacy_opponent_work_budget_config)):
        validator(result.get(key));result[key]=copy.deepcopy(default)
    result['search']['seconds']=SEARCH_SECONDS
    fraction=search_wall_fraction(result.get('search_wall_fraction',.50))
    require(fraction is not None,'Archived migration requires a numeric search fraction')
    result['search_wall_fraction']=min(fraction,.50)
    return result


# Import compatibility for preflight scripts; no silent fixed-work continuation.
fixed_work_config=time_budget_config


EXECUTION = dict(processes=8, hosts_per_process=4, heavy_processes=8,
    batch_size=64, max_candidate_cells=131072, flush_ms=2.0, worker_threads=1,
    max_decisions=2000, max_models=72)
UPDATE = dict(effective_batch_size=2048, microbatch_size=512, max_candidate_cells=131072,
    epochs=2, clip=.2, target_kl=.01, entropy_weight=.005, value_weight=.5,
    grad_clip=1.0, normalize_advantages=True, precision='fp32', bucket=True)
ARCHIVED_CURRICULUM = [
    dict(until=20000, selfplay=15, historical=25, legacy=60),
    dict(until=100000, selfplay=45, historical=25, legacy=30),
    dict(until=None, selfplay=60, historical=25, legacy=15)]
PREVIOUS_FIXED_CURRICULUM = [dict(until=None,selfplay=60,historical=30,legacy=10)]
CURRICULUM = [dict(until=None,selfplay=50,historical=45,legacy=5)]
ARCHIVED_LATEST_MODEL_RECIPE='latest-model-selfplay/1.0.0'
PREVIOUS_FIXED_RECIPE='latest-model-selfplay/2.0.0'
LATEST_MODEL_RECIPE='latest-model-selfplay/3.0.0'
ORDINARY_LEARNER_EXPLORATION=.03

EXECUTION_V21 = dict(EXECUTION, processes=24, hosts_per_process=2, flush_ms=1.0,
    shard_games=8, shard_bytes=268435456, feature_cache=True, policy_cache=32,search_workers_per_turn=4,
    cpu_budget=64,cpu_reserve=4)
UPDATE_V21 = dict(UPDATE, actor_nonforced=True, critic_batch_size=2048, kl_probe_rows=2048)
RETENTION = dict(enabled=True, resume_checkpoints=2, replay_rounds=4, quarantine_hours=24,
    evaluation_samples=4, profile_traces=2, history_reports=128)
CHAMPION_LEGACY = dict(enabled=True, every_games=6400, setups=8, min_win_share=.55, seed=1910000)
CHAMPION_PROTOCOL = 'two-stage-champion/1.0.0'
CHAMPION = dict(CHAMPION_LEGACY, enabled=False, protocol=CHAMPION_PROTOCOL, confirmation_setups=64,
    screen_min_win_share=.56, min_ci_lower=.49)
POPULATION = dict(recent=2, anchors=22)
EVALUATION_SCHEDULE = dict(enabled=False, monitor_every_games=6400, broader_every_games=25600,
    monitor_setups=1, broader_setups=1, seed=910000)
LEGACY_BUDGET = dict(role='lab', seconds=1.0, search_workers=4, global_workers=60, work_multiplier=1)
LEGACY_OPPONENTS = dict(search_free_until_games=10000)
IMITATION = dict(manifest=None,epochs=10,patience=2,min_epochs=3,learning_rate=6e-5)
INSOLVENCY = dict(event_cost=.040,max_cost=.100)
INSOLVENCY_EVENT_CONFIG_MIGRATION = 'step5-insolvency-event-cost/1.0.0'
INSOLVENCY_010_CONFIG_MIGRATION = 'step5-insolvency-event-cost/2.0.0'
INSOLVENCY_020_CONFIG_MIGRATION = 'step5-insolvency-event-cost/3.0.0'
INSOLVENCY_040_CONFIG_MIGRATION = 'step5-insolvency-event-cost/4.0.0'
INSOLVENCY_040_CAP100_CONFIG_MIGRATION = 'step5-insolvency-event-cost/5.0.0'
VP_CAP_CONFIG_MIGRATION = 'step5-vp-reward-cap/1.0.0'


def vp_cap_config(config):
    """Explicit 180-VP reward migration; historical signed configs stay raw."""
    from brass_ai.learning.reward import VP_CAP,specification
    result=copy.deepcopy(config)
    require('reward' in result,'VP cap requires combined-return training')
    previous=specification(result['reward'],result['insolvency'])
    require(result['search'].get('reward')==previous,'Search/learner rewards differ')
    result['reward']['vp_cap']=VP_CAP
    result['search']['reward']=specification(result['reward'],result['insolvency'])
    return result


def insolvency_event_config(config):
    """Explicit fresh/config-helper upgrade; never silently edit a resumed run."""
    result=copy.deepcopy(config)
    if result.get('insolvency')==dict(event_cost=.005,max_cost=.075):
        search=result.get('search',{}).get('reward')
        if search is not None:
            require(search['insolvency']==result['insolvency'],'Search/learner insolvency differs')
            search['insolvency']=dict(event_cost=.0075,max_cost=.075)
        result['insolvency']=dict(event_cost=.0075,max_cost=.075)
    return result


def insolvency_010_config(config):
    """New explicit migration; keep the earlier signed .005 -> .0075 exact."""
    result=copy.deepcopy(config)
    if result.get('insolvency')==dict(event_cost=.0075,max_cost=.075):
        search=result.get('search',{}).get('reward')
        if search is not None:
            require(search['insolvency']==result['insolvency'],'Search/learner insolvency differs')
            search['insolvency']=dict(event_cost=.010,max_cost=.075)
        result['insolvency']=dict(event_cost=.010,max_cost=.075)
    return result


def insolvency_020_config(config):
    """Explicit .010/.075 -> .020/.080; preserve earlier signed migrations."""
    result=copy.deepcopy(config)
    if result.get('insolvency')==dict(event_cost=.010,max_cost=.075):
        search=result.get('search',{}).get('reward')
        if search is not None:
            require(search['insolvency']==result['insolvency'],'Search/learner insolvency differs')
            search['insolvency']=dict(event_cost=.020,max_cost=.080)
        result['insolvency']=dict(event_cost=.020,max_cost=.080)
    return result


def insolvency_040_config(config):
    """Explicit .020/.080 -> .040/.160; never rewrite historical recipes."""
    result=copy.deepcopy(config)
    if result.get('insolvency')==dict(event_cost=.020,max_cost=.080):
        search=result.get('search',{}).get('reward')
        if search is not None:
            require(search['insolvency']==result['insolvency'],'Search/learner insolvency differs')
            search['insolvency']=dict(event_cost=.040,max_cost=.160)
        result['insolvency']=dict(event_cost=.040,max_cost=.160)
    return result


def insolvency_040_cap100_config(config):
    """Pending g620 revision: .040 per event, .100 cap; retain prior receipts."""
    result=copy.deepcopy(config)
    if result.get('insolvency') in (dict(event_cost=.020,max_cost=.080),dict(event_cost=.040,max_cost=.160)):
        search=result.get('search',{}).get('reward')
        if search is not None:
            require(search['insolvency']==result['insolvency'],'Search/learner insolvency differs')
            search['insolvency']=dict(event_cost=.040,max_cost=.100)
        result['insolvency']=dict(event_cost=.040,max_cost=.100)
    return result
CHAMPION_OPPONENTS = dict(contract='staged-champion-opponents/1.0.0',stage_iterations=5,max_champion_opponents=2)
CHAMPION_MIX_CONFIG_MIGRATION = 'step5-staged-champion-opponents/1.0.0'
LEGACY_BOOST = dict(stages=[dict(games=20000,selfplay=15,historical=25,legacy=60),
                          dict(games=80000,selfplay=45,historical=25,legacy=30)])


def latest_model_recipe(config):
    return config.get('selfplay_recipe') in (ARCHIVED_LATEST_MODEL_RECIPE,PREVIOUS_FIXED_RECIPE,LATEST_MODEL_RECIPE)


def fixed_selfplay_recipe(config):
    return config.get('selfplay_recipe') in (PREVIOUS_FIXED_RECIPE,LATEST_MODEL_RECIPE)


def quality_selfplay_recipe(config):
    return config.get('selfplay_recipe')==LATEST_MODEL_RECIPE


def learner_seats_per_table(config,kind):
    return 4 if kind=='selfplay' else 2 if fixed_selfplay_recipe(config) else 1


def v4_search_enabled(config):
    """Missing means the historical setting; fresh recipes explicitly disable it."""
    value=config.get('v4_search_enabled',True)
    require(type(value) is bool,'Invalid v4_search_enabled flag')
    return value


def latest_model_config(config,imitation_checkpoint):
    """Generate a fresh IL recipe from current settings, never a run snapshot."""
    result=copy.deepcopy(config)
    result.pop('fresh_selfplay_seed',None)
    result.pop('trained_startup',None)
    result.pop('v4_history',None)  # A run-specific manual move cannot authorize a new IL run.
    from brass_ai.learning.model import ARCHITECTURE,PARAMETER_LIMIT
    from .learning_rate import DEFAULT_WARMUP
    from .lr_controller import AUTO_CONTROLLER,AUTO_CONTRACT
    from .il_kl_limit import DEFAULT as AUTO_IL_KL,current_config as current_il_kl_config
    from .rehearsal import DEFAULT_FLOOR
    from .rehearsal_window import DEFAULT as REHEARSAL_SAMPLING
    from .gae import DEFAULT as ADVANTAGE
    from .ppg_config import DEFAULT as VALUE_PHASE
    from .critic_data import FIXED_DEFAULT as CRITIC_DATA
    from brass_ai.learning.seat_descriptors import DEFAULT as SEAT_DESCRIPTORS
    from .quality_config import TABLE_PLAN,OPPONENT_POOL,RATING,sampling_config
    # The width-512 learning-rate adjustment was introduced with v11. Moving
    # the local addition in v11.1 must not apply that adjustment a second time.
    if result.get('architecture') not in (ARCHITECTURE,'brass-four-seat-mlp-resnet/11.0.0','brass-four-seat-mlp-resnet/11.1.0'):
        result['learning_rate']*=.6
        result['imitation']['learning_rate']*=.6
        result['update']['grad_clip']=min(result['update']['grad_clip'],1.)
    result.setdefault('learning_rate_warmup',copy.deepcopy(DEFAULT_WARMUP))
    result.update(architecture=ARCHITECTURE,parameter_limit=PARAMETER_LIMIT)
    result.update(selfplay_recipe=LATEST_MODEL_RECIPE,curriculum=copy.deepcopy(CURRICULUM),
        champion=dict(result.get('champion',CHAMPION),enabled=False),
        evaluation_schedule=dict(result.get('evaluation_schedule',EVALUATION_SCHEDULE),enabled=False),
        teacher_work_budget=copy.deepcopy(TEACHER_TIME_BUDGET),search_wall_fraction=None,
        imitation_checkpoint=copy.deepcopy(imitation_checkpoint),exploration=ORDINARY_LEARNER_EXPLORATION,
        teacher_enabled=False,v4_search_enabled=False,
        population=copy.deepcopy(POPULATION),legacy_opponents=dict(search_free_until_games=0))
    # This helper explicitly creates a new recipe. Continuation admits only
    # exact source/config reviews and their separately versioned migrations.
    result['update'].pop('fixed_entropy',None)
    result['update'].pop('entropy_schedule',None)
    # Re-enter the historical recipe builder when regenerating from the new
    # reduced-cap config. This is fresh config generation, never resume.
    from .training_revision_g1322 import CURRENT as G1322_REWARD,PREVIOUS as G1320_REWARD
    if result.get('insolvency')==G1322_REWARD:
        require(result['search']['reward']['insolvency']==G1322_REWARD,'Search/learner insolvency differs')
        result['insolvency']=copy.deepcopy(G1320_REWARD)
        result['search']['reward']['insolvency']=copy.deepcopy(G1320_REWARD)
    result['ppo_lr_controller']=dict(AUTO_CONTROLLER,**result.get('ppo_lr_controller',{}))
    result['ppo_lr_controller']['contract']=AUTO_CONTRACT
    result['ppo_lr_controller']['low_ratio']=AUTO_CONTROLLER['low_ratio']
    result['ppo_lr_controller']['cut_divisor']=AUTO_CONTROLLER['cut_divisor']
    if result['ppo_lr_controller']['contract']==AUTO_CONTRACT:
        result.setdefault('il_kl_limit',copy.deepcopy(AUTO_IL_KL))
        result['il_kl_limit']=current_il_kl_config(result['il_kl_limit'])
    result.setdefault('rehearsal_floor',copy.deepcopy(DEFAULT_FLOOR))
    result.setdefault('rehearsal_sampling',copy.deepcopy(REHEARSAL_SAMPLING))
    result['advantage']=copy.deepcopy(ADVANTAGE)
    result['critic_data']=copy.deepcopy(CRITIC_DATA)
    result['seat_descriptors']=copy.deepcopy(SEAT_DESCRIPTORS)
    # Fresh generation starts from today's recipe, including when its input
    # config came from a run with a newer, strictly enabled PPG contract.
    result['value_phase']=dict(copy.deepcopy(VALUE_PHASE),learning_rate=.5*result['learning_rate'])
    result.setdefault('table_plan',copy.deepcopy(TABLE_PLAN))
    result.setdefault('opponent_pool',copy.deepcopy(OPPONENT_POOL))
    result.setdefault('rating',copy.deepcopy(RATING))
    result.pop('legacy_boost',None)
    result.setdefault('teacher_value',copy.deepcopy(TEACHER_VALUE))
    result.pop('champion_opponents',None)
    result['execution']['teacher_search_workers_per_turn']=TEACHER_SEARCH_WORKERS
    from .value_phase import refined_options,interval_options
    from .exploration import configure
    from .v4_share import configure as configure_v4_share
    from .policy_anchor import configure as configure_anchor
    from .value_phase import disabled_options
    from .ppg_config import configure as configure_ppg
    result=throughput_config(disabled_options(configure_ppg(configure_anchor(configure_v4_share(configure(interval_options(refined_options(insolvency_event_config(champion_mix_config(sampling_config(result)))))))))))
    from .exploration import high_branch_config
    from .opening_objective import configure as configure_opening,zero_exploration
    from .ppg_config import coverage_options
    result=vp_cap_config(coverage_options(configure_ppg(configure_opening(zero_exploration(high_branch_config(insolvency_020_config(insolvency_010_config(result))))))))
    result=insolvency_040_cap100_config(result)
    from .dcpg_config import configure as phasic_config,beta_options,sixteen_options,fast_options
    result=fast_options(sixteen_options(beta_options(phasic_config(result))))
    from .local_scoring_auxiliary import DEFAULT as LOCAL_SCORING
    result['local_scoring_auxiliary']=copy.deepcopy(LOCAL_SCORING)
    from .exploration import low_branch_config
    result=low_branch_config(result)
    from .ppo_kl_control import configure as exact_kl_config
    result=exact_kl_config(result)
    from .ppg_g210 import options as g210_options,linear_options,short_options
    from .training_revision_g850 import configure as g850_config
    result=short_options(linear_options(g850_config(g210_options(result))))
    from .training_revision_g1120 import configure_kl32 as g1120_config
    result=g1120_config(result)
    from .training_revision_g1320 import configure as g1320_config
    result=g1320_config(result)
    from .training_revision_g1322 import configure as g1322_config
    result=g1322_config(result)
    from .training_revision_g1324 import configure as g1324_config
    result=g1324_config(result)
    from .exploration import fixed_010_config
    result=fixed_010_config(result)
    from .teacher_phase_config import adopt as adopt_teacher_phase
    if 'teacher_phase' in result:
        # Fresh generation traverses historical reward builders. Rebind only
        # their reward-dependent teacher field before validating today's recipe.
        from .utility import reward_spec
        result['teacher_phase']['search']['reward']=reward_spec(result)
    result=adopt_teacher_phase(result)
    from .training_revision_g1340 import recipe as g1340_recipe
    result=g1340_recipe(result)
    from .policy_observations import configure as policy_observations_config
    result=policy_observations_config(result)
    from .neutral_training import configure as neutral_config
    result=neutral_config(result)
    from .ppo_kl_control import configure_sparse
    result=configure_sparse(result)
    from .throughput_config import configure as configure_throughput
    result=configure_throughput(result)
    return validate_config(result)


def champion_mix_config(config):
    """Reviewed upgrade of the preceding default; keep custom reward recipes."""
    result=copy.deepcopy(config)
    if not latest_model_recipe(result) and result.get('champion',{}).get('enabled'):
        result.setdefault('champion_opponents',copy.deepcopy(CHAMPION_OPPONENTS))
    if result.get('insolvency')==dict(event_cost=.005,max_cost=.025):
        # Preserve the exact historical cap-only migration. A separate,
        # explicitly reviewed transition changes the per-event coefficient.
        upgraded=dict(event_cost=.005,max_cost=.075)
        old=result.get('search',{}).get('reward')
        if old is not None:
            require(old['insolvency']==result['insolvency'],'Search/learner insolvency differs')
            old['insolvency']=copy.deepcopy(upgraded)
        result['insolvency']=copy.deepcopy(upgraded)
    return result


def positive(value, name, integer=False):
    require(type(value) is int if integer else type(value) in (int, float), 'Invalid '+name)
    require(math.isfinite(value) and value > 0, 'Invalid '+name)


def bounded_fields(config, default, name):
    allowed=[set(default)]
    if name=='retention':allowed.append(set(default)-{'history_reports'})
    if name=='retention':
        # Operational cadence is optional in old signed recipes; no identity
        # rewrite on load. Five committed iterations is the runtime default.
        allowed += [fields|{'every_iterations'} for fields in list(allowed)]
    require(type(config) is dict and set(config) in allowed,'Invalid '+name+' fields')
    for key,value in config.items():
        if name=='insolvency' and key=='event_cost' and type(value) in (int,float) and value==0:continue
        if name=='retention' and key=='every_iterations':
            require(type(value) is int and 1<=value<=20,'Invalid retention.every_iterations');continue
        expected=default[key]
        if type(expected) is bool: require(type(value) is bool,'Invalid '+name+'.'+key)
        elif name=='retention' and key=='quarantine_hours':
            require(type(value) is int and value>=0,'Invalid retention.quarantine_hours')
        elif name=='legacy_opponents' and key=='search_free_until_games':
            require(type(value) is int and value>=0,'Invalid legacy_opponents.search_free_until_games')
        elif type(expected) in (int,float): positive(value,name+'.'+key,integer=type(expected) is int)
        else: require(type(value) is str and value,'Invalid '+name+'.'+key)
    return config


def legacy_budget_config(config):
    bounded_fields(config,LEGACY_BUDGET,'legacy_budget')
    require(config['role'] in ('lab','laptop','reference'),'Unknown budget role')
    require(config['seconds']==1.0,'Training/evaluation v3 allowance must be exactly one second')
    require(config['search_workers']<=4 and config['work_multiplier']<=16,'Invalid legacy CPU allowance')
    return config


def champion_config(config):
    """Keep archived single-stage evidence readable; new recipes opt in explicitly."""
    staged='protocol' in config
    bounded_fields(config,CHAMPION if staged else CHAMPION_LEGACY,'champion')
    require(config['setups']>=8 and .5<config['min_win_share']<1,
            'Champion gate requires at least eight independent setups and a winning majority')
    if staged:
        require(config['protocol']==CHAMPION_PROTOCOL,'Unknown champion protocol')
        require(config['setups']==8 and config['confirmation_setups']==64,
                'Two-stage champion gate requires 8 screening and 64 new confirmation setups')
        require(.5<config['screen_min_win_share']<1 and 0<config['min_ci_lower']<1,
                'Invalid champion screening/confidence thresholds')
    return config


def search_workers_per_turn(config,*,teacher=False):
    ordinary=config.get('search_workers_per_turn',1)
    return config.get('teacher_search_workers_per_turn',ordinary) if teacher else ordinary


def execution_config(config):
    from .collector_runtime import RUNTIME_KEYS,validate as validate_collector
    validate_collector(config)
    optional={'shared_slot_bytes','inference_routing','replica_backlog','teacher_search_workers_per_turn','padding_ratio','model_cohorts'} | RUNTIME_KEYS
    require(set(config)-optional in (set(EXECUTION),set(EXECUTION_V21)), 'Unknown/missing execution field')
    for key in set(config)-{'feature_cache','shared_slot_bytes','inference_routing','padding_ratio','model_cohorts'}-RUNTIME_KEYS:
        positive(config[key], key, integer=key != 'flush_ms')
    if 'shared_slot_bytes' in config:
        require(type(config['shared_slot_bytes']) is int and (config['shared_slot_bytes']==0 or 65536<=config['shared_slot_bytes']<=16777216),'Invalid shared slot capacity')
    if 'inference_routing' in config:require(config['inference_routing'] in ('demand','round_robin'),'Invalid inference routing')
    if 'feature_cache' in config: require(type(config['feature_cache']) is bool,'Invalid feature cache flag')
    if 'model_cohorts' in config:require(type(config['model_cohorts']) is bool,'Invalid model cohort flag')
    if 'padding_ratio' in config:require(type(config['padding_ratio']) in (int,float) and 1<=config['padding_ratio']<=4,'Invalid inference padding ratio')
    require(config['flush_ms'] <= 50, 'Excessive inference queue delay')
    if 'cpu_budget' in config:
        require(config['cpu_reserve']<config['cpu_budget'],'CPU reserve exceeds allocation')
    if 'teacher_search_workers_per_turn' in config:
        require(config['teacher_search_workers_per_turn']<=16,'Teacher root forest supports at most 16 workers')
        if 'cpu_budget' in config:
            require(config['teacher_search_workers_per_turn']<=config['cpu_budget']-config['cpu_reserve'],
                    'Teacher search group exceeds queued CPU admission allowance')
    return config


def update_config(config):
    require(set(config)-{'preparation_workers','opening_objective','value_gradient','kl_control','fixed_entropy','entropy_schedule'} in (set(UPDATE),set(UPDATE_V21)), 'Unknown/missing update field')
    if 'entropy_schedule' in config:
        from .entropy_schedule import validate_update
        validate_update(config)
    if 'fixed_entropy' in config:
        from .exploration import validate_fixed_entropy
        validate_fixed_entropy(config['fixed_entropy'])
    if 'kl_control' in config:
        from .ppo_kl_control import validate
        validate(config)
    if 'value_gradient' in config:
        from .ppg_phasic import validate_gradient
        validate_gradient(config['value_gradient'])
        require(config.get('actor_nonforced'),'Detached critic requires the nonforced actor path')
    if 'opening_objective' in config:
        from .opening_objective import validate
        validate(config['opening_objective'])
        require(config.get('actor_nonforced') is True,'Decoupled opening PPO requires the nonforced actor')
    if 'preparation_workers' in config:
        require(type(config['preparation_workers']) is int and config['preparation_workers'] in (0,4,8),
            'PPO preparation_workers must be 0, 4 or 8')
    if 'actor_nonforced' in config:
        require(type(config['actor_nonforced']) is bool,'Invalid actor sampling flag')
        for key in ('critic_batch_size','kl_probe_rows'): positive(config[key],key,integer=True)
    for key in ('effective_batch_size', 'microbatch_size', 'max_candidate_cells', 'epochs'):
        positive(config[key], key, integer=True)
    for key in ('clip', 'target_kl', 'grad_clip'):
        positive(config[key], key)
    for key in ('entropy_weight', 'value_weight'):
        require(type(config[key]) in (int,float) and math.isfinite(config[key]) and config[key] >= 0, 'Invalid '+key)
    require(0 < config['clip'] < 1 and config['target_kl'] <= .1, 'Invalid PPO guard')
    require(type(config['normalize_advantages']) is bool and type(config['bucket']) is bool, 'Invalid update boolean')
    require(config['precision'] in ('fp32','bf16'), 'Unsupported precision')
    return config


def curriculum_config(stages):
    require(isinstance(stages,list) and stages, 'Missing curriculum')
    previous=0
    for i, stage in enumerate(stages):
        require(set(stage)=={'until','selfplay','historical','legacy'}, 'Invalid curriculum fields')
        require(all(type(stage[k]) is int and 0 <= stage[k] <= 100 for k in ('selfplay','historical','legacy')), 'Invalid table quota')
        require(sum(stage[k] for k in ('selfplay','historical','legacy'))==100, 'Quotas must sum to 100')
        require(all(stage[k]%5==0 for k in ('selfplay','historical','legacy')), 'Twenty-table quotas must use multiples of five')
        if i == len(stages)-1:
            require(stage['until'] is None, 'Mature curriculum must have no end')
        else:
            require(type(stage['until']) is int and stage['until'] > previous, 'Unordered curriculum')
            previous=stage['until']
    return stages


def validate_config(config):
    if 'diversity' in config:
        from .domino_config import validate as validate_diversity
        validate_diversity(config['diversity'],config)
    fields={'format','players','model_size','host','games_per_iteration','threads','learning_rate',
        'weight_decay','exploration','seed','execution','update','curriculum','search',
        'search_ready_games','search_every_games','search_games','distill_steps','distill_weight',
        'rehearsal_manifest','rehearsal_weight','rehearsal_until','profile_steps'}
    version=config.get('format')
    if 'utility_hidden' in config:
        fields.add('utility_hidden')
        require(type(config['utility_hidden']) is int and config['utility_hidden'] in (32,256)
            and 'reward' in config,'Invalid utility hidden width')
    if 'trained_startup' in config:
        from .trained_startup import validate as validate_startup
        fields.add('trained_startup');validate_startup(config)
    if 'seat_contexts' in config:
        from .neutral_training import validate as validate_neutral
        fields.add('seat_contexts');validate_neutral(config)
    if 'fresh_selfplay_seed' in config:
        from .fresh_selfplay import validate_config as validate_seed
        fields.add('fresh_selfplay_seed');validate_seed(config)
    if 'teacher_phase' in config:
        from .teacher_phase_config import validate as validate_teacher_phase
        fields.add('teacher_phase');validate_teacher_phase(config)
    if 'local_scoring_auxiliary' in config:
        from .local_scoring_auxiliary import validate_config as validate_local,accepted_warmup
        fields.add('local_scoring_auxiliary');validate_local(config['local_scoring_auxiliary'])
        require(config.get('architecture')=='brass-four-seat-mlp-resnet/11.2.0' and 'critic_data' in config,
                'Local scoring requires the v11.2 descriptor critic')
        from .local_scoring_auxiliary import era_heads
        if accepted_warmup(config['local_scoring_auxiliary']) or era_heads(config['local_scoring_auxiliary']):
            from .dcpg_config import enabled as preserves_values
            require(preserves_values(config['update']) and config['value_phase']['enabled'],
                'Fresh auxiliary warmup requires PPO output preservation and PPG target fitting')
    if 'diversity' in config:fields.add('diversity')
    from .training_revision_g3140 import KEY as VALUE_REVISION,validate as validate_value_revision
    if VALUE_REVISION in config:
        fields.add(VALUE_REVISION);validate_value_revision(config[VALUE_REVISION])
        require('value_phase' in config and config['value_phase'].get('enabled'),'The g3140 value revision needs the value phase')
    from .rating_cadence import KEY as RATING_CADENCE,validate as validate_rating_cadence
    if RATING_CADENCE in config:
        require(config.get('rating',{}).get('enabled') is True,'A rating cadence needs strength ratings')
        fields.add(RATING_CADENCE);validate_rating_cadence(config[RATING_CADENCE],config['rating'])
    from .training_revision_g3270 import KEY as TEACHER_REVISION,validate as validate_teacher_revision
    if TEACHER_REVISION in config:
        require('teacher_phase' in config,'The g3270 teacher revision needs the teacher phase')
        fields.add(TEACHER_REVISION);validate_teacher_revision(config[TEACHER_REVISION])
    from .training_revision_g3423 import KEY as SOFT_POLICY,validate as validate_soft_policy
    if SOFT_POLICY in config:
        require(TEACHER_REVISION in config,'The g3423 soft policy head needs the g3270 teacher revision')
        fields.add(SOFT_POLICY);validate_soft_policy(config[SOFT_POLICY])
    from .training_revision_g4138 import KEY as TEACHER_SEARCH,validate as validate_teacher_search
    if TEACHER_SEARCH in config:
        require(TEACHER_REVISION in config,'The g4138 teacher search revision needs the g3270 teacher revision')
        fields.add(TEACHER_SEARCH);validate_teacher_search(config[TEACHER_SEARCH])
    from .training_revision_g4475 import KEY as TEACHER_TRAINING,validate as validate_teacher_training
    if TEACHER_TRAINING in config:
        require(TEACHER_REVISION in config,'The g4475 teacher training revision needs the g3270 teacher revision')
        fields.add(TEACHER_TRAINING);validate_teacher_training(config[TEACHER_TRAINING])
    from .training_revision_g4551 import KEY as TABLE_REVISION,validate as validate_table_revision
    if TABLE_REVISION in config:
        require(TEACHER_SEARCH in config and TEACHER_TRAINING in config,
                'The g4551 table revision needs the g4138 and g4475 teacher revisions')
        fields.add(TABLE_REVISION);validate_table_revision(config[TABLE_REVISION])
    from .training_revision_g4770 import KEY as ERA_HEAD_REVISION,validate as validate_era_head_revision
    from .local_scoring_v3 import rail_end_restored
    # The restored Rail-end heads and the revision come together: PPO keeps no outputs of theirs for returns.
    require((ERA_HEAD_REVISION in config)==rail_end_restored(config.get('local_scoring_auxiliary')),
            'The restored Rail-end heads come with the g4770 era-head revision')
    if ERA_HEAD_REVISION in config:
        require('value_revision' in config,'The g4770 era-head revision needs the g3140 value revision')
        fields.add(ERA_HEAD_REVISION);validate_era_head_revision(config[ERA_HEAD_REVISION])
    from .training_revision_g5402 import KEY as OPTIMIZER_REVISION,validate as validate_optimizer_revision
    if OPTIMIZER_REVISION in config:
        # g5402: the recipe holds the adopted PPO clip, base LR and floor multiplier the block records.
        block=validate_optimizer_revision(config[OPTIMIZER_REVISION])
        from .training_revision_g5685 import KEY as CLIP_REVISION
        # g5685: the clip revision moves the PPO clip on from g5402's 5.83 (its block is validated below).
        ppo_clip=config[CLIP_REVISION]['ppo_grad_clip'] if CLIP_REVISION in config else block['ppo_grad_clip']
        # g7119: the restart moves it on to 5.9 (its block is validated below).
        from .training_revision_g7119 import ppo_grad_clip as restart_ppo_clip
        ppo_clip=restart_ppo_clip(config) or ppo_clip
        require('ppo_lr_controller' in config and config['update']['grad_clip']==ppo_clip and
                config['learning_rate']==block['after']['learning_rate'] and
                config['ppo_lr_controller']['min_multiplier']==block['after']['min_multiplier'],
                'The g5402 optimizer revision differs from the PPO clip/LR it adopted')
        fields.add(OPTIMIZER_REVISION)
    from .training_revision_g5466 import KEY as AUXILIARY_REVISION,validate as validate_auxiliary_revision
    if AUXILIARY_REVISION in config:
        # g5466: Rail-end preserved in PPO, PPG clip 2.2 with a one-time PPG Adam rescale, era heads on the PPO rate.
        require(OPTIMIZER_REVISION in config and ERA_HEAD_REVISION in config,
                'The g5466 auxiliary revision needs the g4770 era-head and g5402 optimizer revisions')
        fields.add(AUXILIARY_REVISION);validate_auxiliary_revision(config[AUXILIARY_REVISION])
    from .training_revision_g5685 import KEY as CLIP_REVISION,validate as validate_clip_revision
    if CLIP_REVISION in config:
        # g5685: PPO clip 6.5 and PPG clip 2.4, each with a one-time Adam rescale.
        block=validate_clip_revision(config[CLIP_REVISION])
        from .training_revision_g7119 import ppo_grad_clip as restart_ppo_clip
        require(AUXILIARY_REVISION in config and config['update']['grad_clip']==(restart_ppo_clip(config) or block['ppo_grad_clip']),
                'The g5685 clip revision needs the g5466 auxiliary revision and holds the PPO clip it adopted')
        fields.add(CLIP_REVISION)
    from .training_revision_g6230 import KEY as SOFT_HEAD_REVISION,validate as validate_soft_head_revision
    if SOFT_HEAD_REVISION in config:
        # g6230: visited-only soft targets, after-PPO soft check, soft rate 1e-4 x 100, PPG clip 2.5.
        require(CLIP_REVISION in config and 'soft_policy' in config,
                'The g6230 soft-head revision needs the g5685 clip revision and the g3423 soft policy head')
        fields.add(SOFT_HEAD_REVISION);validate_soft_head_revision(config[SOFT_HEAD_REVISION])
    from .training_revision_g6670 import KEY as G6670_REVISION,validate as validate_g6670_revision
    if G6670_REVISION in config:
        # g6670: search-value head cut, PL on the latest 64 checkpoints and 40,960 games, PPG floor .25, PPG clip 3.0.
        block=validate_g6670_revision(config[G6670_REVISION])
        from .training_revision_g6806 import KEY as G6806_FLOOR,validate as validate_g6806_floor
        # g6806: the PPG floor back down to .125 (beta set to .125 at the first resume).
        floor=validate_g6806_floor(config[G6806_FLOOR]) if G6806_FLOOR in config else None
        # g7010: the PPG floor back up to .25 (beta set to .25 at the first resume), after g6806.
        from .training_revision_g7010 import KEY as G7010_FLOOR,validate as validate_g7010_floor
        quarter=validate_g7010_floor(config[G7010_FLOOR]) if G7010_FLOOR in config else None
        require(quarter is None or floor is not None,'The g7010 PPG floor revision needs the g6806 PPG floor revision')
        # g7770: the PPG floor back down to .125 (beta set to .125 at the first resume) and PPG clip 2.4, after g7010.
        from .training_revision_g7770 import KEY as G7770_PPG,validate as validate_g7770_ppg
        again=validate_g7770_ppg(config[G7770_PPG]) if G7770_PPG in config else None
        require(again is None or quarter is not None,'The g7770 PPG revision needs the g7010 PPG floor revision')
        # g7979: the PPG floor up to .1875 (beta set to .1875 at the first resume), after g7770.
        from .training_revision_g7979 import KEY as G7979_FLOOR,validate as validate_g7979_floor
        sixteenths=validate_g7979_floor(config[G7979_FLOOR]) if G7979_FLOOR in config else None
        require(sixteenths is None or again is not None,'The g7979 PPG floor revision needs the g7770 PPG revision')
        # g8031 restart (from generation-007570): the PPG floor .25 again, after g7979 (its block is validated below).
        from .training_revision_g8031 import KEY as G8031_RESTART
        rebased=config[G8031_RESTART] if G8031_RESTART in config else None
        require(rebased is None or sixteenths is not None,'The g8031 restart follows the g7979 PPG floor revision')
        require(SOFT_HEAD_REVISION in config and
                config['value_phase']['beta_clone_min']==(rebased or sixteenths or again or quarter or floor or block)['ppg_beta_floor'],
                'The g6670 revision needs the g6230 soft-head revision and holds the PPG floor it adopted')
        fields.add(G6670_REVISION)
        if floor is not None:fields.add(G6806_FLOOR)
        if quarter is not None:fields.add(G7010_FLOOR)
        if again is not None:fields.add(G7770_PPG)
        if sixteenths is not None:fields.add(G7979_FLOOR)
    else:
        from .training_revision_g6806 import KEY as G6806_FLOOR
        from .training_revision_g7010 import KEY as G7010_FLOOR
        from .training_revision_g7770 import KEY as G7770_PPG
        from .training_revision_g7979 import KEY as G7979_FLOOR
        require(G6806_FLOOR not in config and G7010_FLOOR not in config and G7770_PPG not in config
                and G7979_FLOOR not in config,'The g6806 PPG floor revision needs the g6670 revision')
    from .training_revision_g6190 import KEY as G6190_RESTART,validate as validate_g6190_restart,soft_block_at
    if G6190_RESTART in config:
        # g6190 restart: the soft head at weight 8 over all legal actions again (g6230's mask and g6547's weight off);
        # a later reviewed weight change is recorded in the soft block as usual.
        block=validate_g6190_restart(config[G6190_RESTART])
        require(G6670_REVISION in config and 'soft_policy' in config
                and soft_block_at(config['soft_policy'],block['from_generation'])['weight']==block['soft_policy']['weight'],
                'The g6190 restart needs the g6670 revision and the soft weight 8 at its restart generation')
        from .training_revision_g6370 import KEY as G6370_POOL,POOL_SCORED as G6370_SCORED
        from .training_revision_g6430 import KEY as G6430_POOL,POOL_SCORED as G6430_SCORED
        from .training_revision_g6690 import KEY as G6690_POOL,POOL_SCORED as G6690_SCORED
        from .training_revision_g7119 import KEY as G7119_RESTART,POOL_SCORED as G7119_SCORED
        require(config['opponent_pool']['max_scored_members'][-1]['max']==(
                    G7119_SCORED if G7119_RESTART in config else
                    G6690_SCORED if G6690_POOL in config else
                    G6430_SCORED if G6430_POOL in config else
                    G6370_SCORED if G6370_POOL in config else block['pool_hotfix']['max_scored_members']),
                'The g6190 restart holds the 24-member PFSP pool of its g6630 hot fix (25 without IL from g6370, 18 from g6430, 24 from g6690)')
        fields.add(G6190_RESTART)
    from .training_revision_g6370 import KEY as G6370_POOL,validate as validate_g6370_pool
    if G6370_POOL in config:
        # g6370: history-pool admission by self-play distinctness and PL strength; no IL member; 25 scored members.
        block=validate_g6370_pool(config[G6370_POOL]);pool=config.get('opponent_pool') or {}
        from .training_revision_g6430 import KEY as G6430_POOL,validate as validate_g6430_pool
        trim=validate_g6430_pool(config[G6430_POOL]) if G6430_POOL in config else None
        from .training_revision_g6690 import KEY as G6690_POOL,validate as validate_g6690_pool
        grow=validate_g6690_pool(config[G6690_POOL]) if G6690_POOL in config else None
        require(grow is None or trim is not None,'The g6690 pool revision needs the g6430 pool revision')
        # g7119 restart: 16 scored members (population 2 + 14) and PFSP power 3 (its block is validated below).
        from .training_revision_g7119 import KEY as G7119_RESTART
        restart=config[G7119_RESTART]['opponent_pool'] if G7119_RESTART in config else None
        require(G6670_REVISION in config and pool.get('distinctness')==block['distinctness'] and pool['pinned']==[]
                and pool['max_scored_members'][-1]['max']==(restart or grow or trim or block)['max_scored_members'],
                'The g6370 pool revision needs the g6670 revision and holds the pool settings it adopted')
        fields.add(G6370_POOL)
        if trim is not None:
            # g6430: v4 out of the pool, 18 scored members (population 2 + 16), the PL top-3 members never evicted.
            # g6690: the cap back up to 24 (population 2 + 22); the pool grows by admission.
            later=restart or grow or trim
            require(pool['max_scored_members'][-1]['max']==later['max_scored_members']
                    and pool['evict'].get('protect_top_rated')==trim['protect_top_rated']
                    and config.get('population')==later['population'] and 'v4_history' in config,
                    'The g6430 pool revision holds the pool capacity, PL protection and population it adopted')
            fields.add(G6430_POOL)
            if grow is not None:fields.add(G6690_POOL)
    else:
        from .training_revision_g6430 import KEY as G6430_POOL
        from .training_revision_g6690 import KEY as G6690_POOL
        require(G6430_POOL not in config and G6690_POOL not in config,'The g6430 pool revision needs the g6370 pool revision')
    from .training_revision_g7119 import KEY as G7119_RESTART,validate as validate_g7119_restart
    if G7119_RESTART in config:
        # g7119 restart (from source g6890): its soft head (weight 4, visited-only again), teacher cotton 1 in 10 at
        # .15, PPO clip 5.9 (checked with g5402/g5685 above), 16 scored members and PFSP power 3.
        block=validate_g7119_restart(config[G7119_RESTART])
        from .training_revision_g6690 import KEY as G6690_POOL
        pool=config.get('opponent_pool') or {}
        require(G6190_RESTART in config and G6690_POOL in config and SOFT_HEAD_REVISION in config
                and soft_block_at(config['soft_policy'],block['from_generation'])['weight']==block['soft_policy']['weight']
                and all(row['max']==block['opponent_pool']['max_scored_members'] for row in pool['max_scored_members'])
                and pool['weighting']['power']==block['opponent_pool']['weighting_power'],
                'The g7119 restart follows the g6190 run and holds its soft weight 4, 16-member pool and PFSP power 3')
        fields.add(G7119_RESTART)
    from .training_revision_g7272 import KEY as G7272_COTTON,validate as validate_g7272_cotton
    if G7272_COTTON in config:
        # g7272: no teacher cotton tables, training or held-out, after the g7119 restart's 1 in 10.
        validate_g7272_cotton(config[G7272_COTTON])
        require(G7119_RESTART in config,"The g7272 teacher cotton revision turns off the g7119 restart's cotton tables")
        fields.add(G7272_COTTON)
    from .training_revision_g8031 import KEY as G8031_RESTART,validate as validate_g8031_restart
    if G8031_RESTART in config:
        # g8031 restart (from generation-007570): PPG floor .25 (checked with g6670 above) and the teacher beta warm-up.
        validate_g8031_restart(config[G8031_RESTART])
        require(G7119_RESTART in config,'The g8031 restart follows the g7119 restart line')
        fields.add(G8031_RESTART)
    from .training_revision_g8136 import KEY as G8136_RESTART,validate as validate_g8136_restart
    if G8136_RESTART in config:
        # g8136 restart (from generation-007570 again): PPG clip 3.1 (in the block), soft weight 3 from g8136 and the
        # teacher beta warm-up .024/.030; the pool swap lives in the run state.
        block=validate_g8136_restart(config[G8136_RESTART])
        from .training_revision_g7770 import KEY as G7770_PPG
        require(G8031_RESTART in config and G7770_PPG in config and SOFT_HEAD_REVISION in config
                and soft_block_at(config['soft_policy'],block['from_generation'])['weight']==block['soft_weight'],
                'The g8136 restart follows the g8031 restart and holds its soft weight 3')
        fields.add(G8136_RESTART)
    from .training_revision_g8564 import KEY as G8564_REVISION,validate as validate_g8564,entropy_change
    if G8564_REVISION in config:
        # g8564: PPG clip 3.0 (in the block) and the PPO entropy weight .0008 from the next generation, after g8136.
        block=validate_g8564(config[G8564_REVISION])
        from .entropy_schedule import KEY as ENTROPY_SCHEDULE,CHANGE as ENTROPY_CHANGE
        from .training_revision_g8994 import KEY as G8994_REVISION
        # g8994 appends a second step to this change; its own field check is below.
        require(G8136_RESTART in config and (G8994_REVISION in config or
                config['update'].get(ENTROPY_SCHEDULE,{}).get(ENTROPY_CHANGE)==entropy_change(block)),
                'The g8564 revision follows the g8136 restart and holds its entropy change')
        fields.add(G8564_REVISION)
    from .training_revision_g8994 import KEY as G8994_REVISION,validate as validate_g8994,entropy_change as g8994_change
    if G8994_REVISION in config:
        # g8994: the pool's strength route readmits evicted top-3 checkpoints (in the block), and the PPO entropy weight
        # .00064 from the next generation as a second step after g8564's.
        block=validate_g8994(config[G8994_REVISION])
        from .entropy_schedule import KEY as ENTROPY_SCHEDULE,CHANGE as ENTROPY_CHANGE
        from .pool_distinctness import configured as distinctness_pool
        from .training_revision_g9403 import KEY as G9403_REVISION
        # g9403 appends a third step to this change; its own field check is below.
        require(G8564_REVISION in config and distinctness_pool(config.get('opponent_pool')) and (G9403_REVISION in config or
                config['update'].get(ENTROPY_SCHEDULE,{}).get(ENTROPY_CHANGE)==g8994_change(config,block)),
                'The g8994 revision follows the g8564 revision on a distinctness pool and holds its entropy step')
        fields.add(G8994_REVISION)
    from .training_revision_g9403 import KEY as G9403_REVISION,validate as validate_g9403,entropy_change as g9403_change
    if G9403_REVISION in config:
        # g9403: the PPO entropy weight .0005 from the next generation as a third step after g8994's.
        block=validate_g9403(config[G9403_REVISION])
        from .entropy_schedule import KEY as ENTROPY_SCHEDULE,CHANGE as ENTROPY_CHANGE
        require(G8994_REVISION in config and
                config['update'].get(ENTROPY_SCHEDULE,{}).get(ENTROPY_CHANGE)==g9403_change(config,block),
                'The g9403 revision follows the g8994 revision and holds its entropy step')
        fields.add(G9403_REVISION)
    from .training_revision_g9680 import KEY as G9680_REVISION,validate as validate_g9680
    if G9680_REVISION in config:
        # g9680: the PL rating keeps the latest 80 rated checkpoints (g6670's 64 before), plays 192 main games against
        # 12 history opponents per slot (the reviewed 32 setups and 8 opponents stay in config['rating']) and fits the
        # latest 61,440 games (g6670's 40,960).
        validate_g9680(config[G9680_REVISION])
        from .rating_coverage import G1290_BASELINE
        require(G9403_REVISION in config and G6670_REVISION in config and config['rating']['enabled']
                and config['rating']['setups']==32 and config['rating']['nearest_opponents']==8
                and config.get('rating_coverage')==G1290_BASELINE,
                'The g9680 revision follows the g9403 revision on the g6670 PL window with the g1290-baseline rating '
                'of 32 setups and 8 opponents enabled')
        fields.add(G9680_REVISION)
    from .training_revision_g9966 import KEY as G9966_REVISION,validate as validate_g9966
    if G9966_REVISION in config:
        # g9966: the adaptive teacher beta's step .1 -> .05 (teacher_phase.adaptive_beta keeps the reviewed controller).
        validate_g9966(config[G9966_REVISION])
        from .adaptive_teacher_beta import KEY as ADAPTIVE_BETA,settings as adaptive_settings
        phase=config.get('teacher_phase') or {}
        require(G9680_REVISION in config and phase.get('mode')=='on' and phase.get(ADAPTIVE_BETA)==adaptive_settings(),
                'The g9966 revision follows the g9680 revision with the teacher on under the adaptive teacher beta')
        fields.add(G9966_REVISION)
    from .training_revision_g10336 import KEY as G10336_REVISION,validate as validate_g10336
    if G10336_REVISION in config:
        # g10336: the adaptive teacher beta's norm averages keep .95 (was .9), over g9966's step; the g9966 check above
        # holds the teacher-on recipe and the reviewed controller.
        validate_g10336(config[G10336_REVISION])
        require(G9966_REVISION in config,'The g10336 revision follows the g9966 revision')
        fields.add(G10336_REVISION)
    if 'context_evaluation' in config:
        from .context_evaluation_config import validate as validate_context_evaluation
        fields.add('context_evaluation');validate_context_evaluation(config['context_evaluation'],config)
    from .exploration import validate as validate_exploration,BLOCKS
    validate_exploration(config)
    if 'v4_history' in config:
        from .v4_history import validate as validate_v4_history
        fields.add('v4_history');validate_v4_history(config['v4_history'])
        require('trained_startup' in config,'V4 history requires the qualified trained-start recipe')
    if 'opening_objective' in config.get('update',{}):
        from .opening_objective import opening_spec
        expected=opening_spec(config['update']['opening_objective'])
        require(config.get('opening')==expected,'Decoupled PPO opening collection differs')
    if 'rating_compute' in config:
        from .plackett_luce import validate_compute
        fields.add('rating_compute');validate_compute(config['rating_compute'])
        require(config['rating_compute']['workers']<=config['audit_workers'],
            'Rating processes exceed the existing CPU reader budget')
        require(config['rating_compute']['workers']<=config['execution']['cpu_budget']-config['execution']['cpu_reserve'],
            'Rating processes exceed the available CPU budget')
    fields.update(k for k in BLOCKS if k in config)
    require(('critic_data' in config)==('seat_descriptors' in config),'Critic/descriptor blocks must be supplied together')
    if 'critic_data' in config:
        from .critic_data import validate_config as validate_critic
        from brass_ai.learning.seat_descriptors import validate_config as validate_descriptors
        from brass_ai.learning.model import ARCHITECTURE
        fields.update(('critic_data','seat_descriptors'))
        validate_critic(config['critic_data']);validate_descriptors(config['seat_descriptors'])
        require(config.get('architecture')==ARCHITECTURE and quality_selfplay_recipe(config)
            and 'value_phase' in config and 'il_kl_limit' in config,
            'Opponent critic rows require fresh v11.2 quality-pool training and fixed IL probe')
        require(config['value_phase']['holdout_fraction']==config['critic_data']['holdout_fraction']
            and config.get('advantage',{}).get('table_gate') is not None,'Critic holdout/GAE table contract differs')
    if 'advantage' in config:
        from .gae import validate as validate_advantage
        fields.add('advantage');validate_advantage(config['advantage'],combined='reward' in config)
        require(config['update'].get('actor_nonforced'),'GAE requires the nonforced actor recipe')
    if 'value_phase' in config:
        from .value_phase import validate as validate_value_phase
        fields.add('value_phase');value=validate_value_phase(config['value_phase'])
        require('advantage' in config and 'reward' in config and config['update'].get('actor_nonforced'),
                'Value phase requires GAE plumbing and combined-return critic')
        from .value_phase import stratified
        from .ppg_config import linked
        from . import dcpg_config
        from . import ppg_g210
        if ppg_g210.active(value):
            require(value['enabled'],'g210 PPG must remain enabled')
        elif dcpg_config.active(value):
            require(value['enabled'] and config['update'].get('value_gradient')==dcpg_config.GRADIENT,
                'Delayed critic requires enabled auxiliary fitting and preservation objective')
        elif linked(value):
            from .ppg_phasic import detached
            require(detached(config['update']),'Linked PPG requires the reviewed PPO critic detachment')
        elif stratified(value):
            require(value['learning_rate']<=config['learning_rate'],'Value phase LR must not exceed the base PPO learning rate')
        else:require(value['learning_rate']==config['learning_rate'],'Value phase must use the base PPO learning rate')
        if value['enabled'] and value['buffer_iterations']==2:
            require(type(config.get('retention',{}).get('replay_rounds')) is int and
                    config['retention']['replay_rounds']>=2,'Two-iteration PPG requires at least 2 replay rounds')
    require(('advantage' in config)==('value_phase' in config),'GAE/value configuration blocks must be supplied together')
    from . import dcpg_config
    if dcpg_config.enabled(config['update']):
        from .ppg_g210 import active as restored
        require((dcpg_config.active(config.get('value_phase',{})) or restored(config.get('value_phase',{}))) and config['value_phase']['enabled'],
            'Value preservation requires the delayed-critic value phase')
    if config.get('advantage',{}).get('gate',{}).get('mode')=='auto':
        require('il_kl_limit' in config and config.get('rating',{}).get('enabled'),
                'Automatic GAE requires critic holdout diagnostics, calibrated health and scheduled ratings')
    if 'v4_search_enabled' in config:
        fields.add('v4_search_enabled');v4_search_enabled(config)
    if 'learning_rate_warmup' in config:
        from .learning_rate import validate_warmup
        fields.add('learning_rate_warmup');validate_warmup(config['learning_rate_warmup'])
    if 'ppo_lr_controller' in config:
        from .lr_controller import validate_config as validate_controller
        fields.add('ppo_lr_controller');validate_controller(config['ppo_lr_controller'],config['update'])
        require('learning_rate_warmup' in config,'PPO LR controller requires persisted warmup state')
    if 'rehearsal_floor' in config:
        from .rehearsal import validate as validate_floor
        fields.add('rehearsal_floor');validate_floor(config['rehearsal_floor'])
    if 'rehearsal_sampling' in config:
        from .rehearsal_window import validate as validate_sampling
        fields.add('rehearsal_sampling');validate_sampling(config['rehearsal_sampling'])
    from .lr_controller import AUTO_CONTRACT,ECONOMIC_CONTRACT
    economic=config.get('ppo_lr_controller',{}).get('contract')==ECONOMIC_CONTRACT
    auto=config.get('ppo_lr_controller',{}).get('contract') in (AUTO_CONTRACT,ECONOMIC_CONTRACT)
    if economic or 'policy_observations' in config:
        from .policy_observations import validate as validate_observations
        fields.add('policy_observations');validate_observations(config)
    require(auto==('il_kl_limit' in config),'Calibrated/economic LR requires the persisted health/probe block')
    if auto:
        from .il_kl_limit import validate as validate_limit
        fields.add('il_kl_limit');limit=validate_limit(config['il_kl_limit']);controller=config['ppo_lr_controller']
        require(economic or (controller['anchor_kl_budget']==limit['initial_limit'] and
                controller['anchor_group_kl_budget']==limit['group_factor']*limit['initial_limit'] and
                controller['anchor_group_min_positions']==limit['group_min_positions']),
                'Initial overall/group IL-KL settings must match the calibrated limits')
        require(fixed_selfplay_recipe(config) and config.get('teacher_enabled') is False,
                'Auto IL-KL requires latest-model self-play with the legacy teacher disabled; teacher_phase stays inside PPO')
    quality=quality_selfplay_recipe(config)
    if 'policy_anchor' in config or 'rating_coverage' in config:
        from .policy_anchor import validate as validate_anchor
        fields|={'policy_anchor','rating_coverage'}
        validate_anchor(config)
    if 'panel_gates' in config:
        from .panel_gates import validate as validate_panels
        from .v4_share import CURRENT_CONTRACT
        fields.add('panel_gates');validate_panels(config['panel_gates'])
        require(quality and config.get('rating',{}).get('enabled') is True and
            config.get('opponent_pool',{}).get('contract')=='pfsp-pool/1.0.0' and
            config.get('v4_share_gate',{}).get('contract')==CURRENT_CONTRACT and
            config.get('entropy_control',{}).get('deployment_temperature_check',{}).get('enabled') is False,
            'Panel retirement requires PFSP, the 90% v4 share gate and disabled temperature comparisons')
    if 'v4_share_gate' in config:
        from .v4_share import validate as validate_share
        fields.add('v4_share_gate');validate_share(config['v4_share_gate'])
        require(quality and config.get('rating',{}).get('enabled') and config.get('v4_search_enabled') is False,
            'V4 share gate requires fixed 50/45/5 and scheduled search-free v4 ratings')
    require(quality==all(k in config for k in ('table_plan','opponent_pool','rating')) and
            (quality or not any(k in config for k in ('table_plan','opponent_pool','rating'))),
            'Table plan, quality pool and ratings require the fresh 3.0 recipe together')
    if quality:
        from .quality_config import TABLE_PLAN,validate_pool,validate_rating,maximum_members
        fields|={'table_plan','opponent_pool','rating'}
        from .training_revision_g1041 import mixed,validate_mix
        if mixed(config):validate_mix(config)
        else:require(config['table_plan']==TABLE_PLAN,'Quality recipe requires a versioned table plan and six seat pairs')
        validate_pool(config['opponent_pool']);validate_rating(config['rating'])
        require(auto and sum(config['population'].values())==maximum_members(config['opponent_pool']),
                'Quality pool requires calibrated health and matching population capacity')
    if 'teacher_enabled' in config:
        fields.add('teacher_enabled');require(type(config['teacher_enabled']) is bool,'Invalid teacher enabled flag')
    if 'teacher_value' in config:
        fields.add('teacher_value')
        auxiliary=teacher_value_config(config['teacher_value'])
        require(not auxiliary['enabled'] or ('reward' in config and config['update'].get('actor_nonforced')),
                'Teacher value requires the current combined-return critic')
    if 'selfplay_recipe' in config:
        fields|={'selfplay_recipe','imitation_checkpoint'}
        require(latest_model_recipe(config),'Unknown self-play recipe')
        require(config.get('champion',{}).get('enabled') is False and 'champion_opponents' not in config,
                'Latest-model self-play forbids champion gates and mixing')
        if fixed_selfplay_recipe(config):
            expected_curriculum=(config['curriculum'] if quality and mixed(config) else CURRICULUM if quality else PREVIOUS_FIXED_CURRICULUM)
            require(config['curriculum']==expected_curriculum and 'legacy_boost' not in config and
                    config['legacy_opponents']==dict(search_free_until_games=0),
                    'Fixed self-play curriculum differs from its versioned recipe')
        else:
            require(config['curriculum']==ARCHIVED_CURRICULUM and config.get('legacy_boost')==LEGACY_BOOST,
                    'Archived latest-model curriculum and v4 window must agree at 20000/100000 games')
        require(config.get('search_wall_fraction') is None,'Latest-model recipe disables the cumulative teacher wall limit')
        origin=config.get('imitation_checkpoint')
        require(type(origin) is dict and set(origin)=={'bc_run','path','sha256','model_id','manifest','manifest_sha256','bc_signature'},
                'Pin the completed imitation checkpoint and lineage')
        require(all(type(v) is str and v for v in origin.values()),'Invalid imitation checkpoint identity')
        require(all(len(origin[k])==64 and all(c in '0123456789abcdef' for c in origin[k])
                    for k in ('sha256','model_id','manifest_sha256','bc_signature')),'Invalid imitation checkpoint hashes')
    if 'legacy_opponent_work_budget' in config:
        fields.add('legacy_opponent_work_budget')
        legacy_work=legacy_opponent_work_budget_config(config['legacy_opponent_work_budget'])
        if legacy_work is not None and not time_budget(legacy_work):
            workers=config['legacy_budget']['search_workers']
            count=legacy_work['simulations_per_turn']
            require(type(workers) is int and 1<=workers<=4,'Invalid legacy work worker count')
            require(count%workers==0 and count//workers>=4,
                    'Legacy work budget must retain a four-attempt paired block per worker')
    if 'teacher_work_budget' in config:
        fields.add('teacher_work_budget')
        work=teacher_work_budget_config(config['teacher_work_budget'])
        if work is not None and not time_budget(work):
            search=teacher_search_config(config['search'])
            workers=search_workers_per_turn(config['execution'],teacher=True)
            require(all(workers*search.minimum_plan_visits<=n<=workers*search.simulations
                        for n in work['simulations_per_phase'].values()),
                    'Teacher work budget cannot support workers or exceeds simulation cap')
    if 'champion' in config:
        fields.add('champion')
        champion_config(config['champion'])
    if 'champion_opponents' in config:
        fields.add('champion_opponents')
        mix=config['champion_opponents']
        require(set(mix)==set(CHAMPION_OPPONENTS) and mix['contract']==CHAMPION_OPPONENTS['contract'],
                'Invalid champion opponent mixture')
        require(type(mix['stage_iterations']) is int and mix['stage_iterations']>0 and
                type(mix['max_champion_opponents']) is int and mix['max_champion_opponents'] in (1,2),
                'Champion rollout requires positive stages and a one/two opponent limit')
        require(config.get('champion',{}).get('enabled'),'Champion mixture needs champion selection')
    if 'reward' in config:
        fields.add('reward')
        from .utility import reward_spec
        spec=reward_spec(config)
        require(config['search'].get('reward')==spec and config['search'].get('contract')=='masked-ismcts/1.2.0',
                'PPO/search reward contracts must match')
    if 'insolvency' in config:
        fields.add('insolvency')
        bounded_fields(config['insolvency'],INSOLVENCY,'insolvency')
        from brass_ai.learning.reward import MAX_INSOLVENCY_COST
        require(config['insolvency']['event_cost']<=config['insolvency']['max_cost']<=MAX_INSOLVENCY_COST,
                'Insolvency costs exceed the supported budget')
    if 'legacy_boost' in config:
        fields.add('legacy_boost')
        boost=config['legacy_boost']
        require(type(boost) is dict and set(boost)=={'stages'} and type(boost['stages']) is list and
                1<=len(boost['stages'])<=2,'Invalid searched-v4 stages')
        for stage in boost['stages']:
            require(type(stage) is dict and set(stage)=={'games','selfplay','historical','legacy'},
                    'Invalid searched-v4 stage fields')
            positive(stage['games'],'legacy_boost.games',integer=True)
            require(stage['games']%20==0 and
                    all(type(stage[k]) is int and 0<=stage[k]<=100 and stage[k]%5==0
                        for k in ('selfplay','historical','legacy')) and
                    sum(stage[k] for k in ('selfplay','historical','legacy'))==100,
                    'Invalid bounded searched-v4 quota window')
        require(sum(s['games'] for s in boost['stages'])<=100000,'Excessive searched-v4 recovery duration')
    if 'search_collections_per_iteration' in config:
        fields.add('search_collections_per_iteration')
        require(type(config['search_collections_per_iteration']) is int and
                1<=config['search_collections_per_iteration']<=4,'Invalid teacher collection limit')
    if 'distillation' in config:
        fields.add('distillation')
        bounded_fields(config['distillation'],DISTILLATION,'distillation')
    if version=='step5-training/2.2.0':
        fields|={'retention','population','evaluation_schedule','legacy_budget','audit_workers',
                 'overlap_pools','search_wall_fraction','initialization','architecture','parameter_limit','imitation','legacy_opponents'}
        from brass_ai.learning.model import ARCHITECTURE,PARAMETER_LIMIT
        require(config['initialization']=='random' and (config['architecture'],config['parameter_limit']) in
                ((ARCHITECTURE,PARAMETER_LIMIT),('brass-four-seat-mlp-resnet/5.0.0',3000000),
                 ('brass-four-seat-mlp-resnet/4.0.0',3000000),
                 ('brass-four-seat-mlp-resnet/3.0.0',3000000),
                 ('brass-four-seat-mlp-resnet/2.0.0',3000000),
                 ('brass-four-seat-mlp-resnet/1.0.0',2000000)),
                'Fresh versioned residual-model contract required')
        require(type(config['imitation']) is dict and set(config['imitation'])==set(IMITATION),'Invalid imitation fields')
        imitation=config['imitation']
        require(imitation['manifest'] is None or type(imitation['manifest']) is str,'Invalid imitation manifest')
        for key in ('epochs','patience','min_epochs'):positive(imitation[key],key,integer=True)
        positive(imitation['learning_rate'],'imitation.learning_rate')
        require(imitation['epochs']>=imitation['min_epochs'],'Imitation minimum exceeds epochs')
        for key,default in [('retention',RETENTION),('population',POPULATION),('evaluation_schedule',EVALUATION_SCHEDULE),('legacy_budget',LEGACY_BUDGET)]:
            bounded_fields(config[key],default,key)
        legacy_budget_config(config['legacy_budget'])
        bounded_fields(config['legacy_opponents'],LEGACY_OPPONENTS,'legacy_opponents')
        available=config['execution']['cpu_budget']-config['execution']['cpu_reserve']
        require(config['legacy_budget']['global_workers']==available and
                max(config['legacy_budget']['search_workers'],config['execution']['search_workers_per_turn'])<=available,
                'Search group exceeds queued CPU admission allowance')
        positive(config['audit_workers'],'audit_workers',integer=True)
        # Historical configs remain readable; active entry points explicitly
        # migrate the cumulative cap before signing/resuming the run.
        require(type(config['overlap_pools']) is bool,'Invalid overlap flag')
        search_wall_fraction(config['search_wall_fraction'])
        require(config['execution']['max_models']>=sum(config['population'].values())+3,
                'Model cache must cover frozen population plus learner/teacher versions')
        require(set(config['update'])-{'preparation_workers','opening_objective','value_gradient','kl_control','fixed_entropy','entropy_schedule'}==set(UPDATE_V21) and
                set(config['execution'])-{'shared_slot_bytes','inference_routing','replica_backlog','teacher_search_workers_per_turn','padding_ratio','model_cohorts','collector_validation','replay_bindings','native_inference'}==set(EXECUTION_V21),
                '2.1 requires revised update/execution')
        require(config['update'].get('preparation_workers',0)<=available,'PPO preparation exceeds CPU budget')
    require(set(config)==fields and version=='step5-training/2.2.0' and config['players']==4,
        'Use the fresh four-player Masked ISMCTS 2.2 recipe; historical runs cannot migrate in place')
    require(config['model_size'] in ('small','medium'), 'Unknown residual model preset')
    for key in ('games_per_iteration','threads','search_games','distill_steps','rehearsal_until'):
        positive(config[key],key,integer=True)
    for key in ('search_ready_games','search_every_games','seed','profile_steps'):
        require(type(config[key]) is int and 0 <= config[key] < 2**31, 'Invalid '+key)
    positive(config['learning_rate'],'learning_rate')
    for key in ('weight_decay','exploration','rehearsal_weight'):
        require(type(config[key]) in (int,float) and math.isfinite(config[key]) and 0 <= config[key] <= .5,'Invalid '+key)
    require(0 < config['distill_weight'] <= 1,'Invalid distillation weight')
    require(config['rehearsal_manifest'] is None or isinstance(config['rehearsal_manifest'],str),'Invalid rehearsal manifest')
    execution_config(config['execution']); update_config(config['update'])
    curriculum_config(config['curriculum']); SearchConfig(**config['search']).validate()
    return config


def table_kind(index, stages):
    stage = next(s for s in stages if s['until'] is None or index < s['until'])
    # Twenty evenly spaced quota points, interleaved across tables.
    point = (index * 35) % 100
    if point < stage['selfplay']: return 'selfplay'
    if point < stage['selfplay']+stage['historical']: return 'historical'
    return 'legacy'


def table_rotation(index):
    """Rotate each 20-table quota position through all four physical seats.

    index % 4 aliases the quota period: at five percent legacy tables the
    learner otherwise always occupies the same seat. This stays resumable from
    the absolute game counter and changes no quota or setup-seed allocation.
    """
    return (index + index // 20) % 4
