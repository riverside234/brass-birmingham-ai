"""Committed-health entropy annealing and versioned reward boundaries."""
import copy
import math

from brass_ai.learning.contracts import digest, require

KEY='entropy_schedule'
CONTRACT='entropy-anneal-schedule/1.1.0'
EXTENDED_CONTRACT='entropy-anneal-schedule/1.2.0'
AUTO_CONTRACT='entropy-anneal-schedule/1.3.0'
AUTO_MIGRATION='automatic-insolvency-stages/1.0.0'
STATE='entropy-anneal-state/1.0.0'
MIGRATION='entropy-anneal-adoption/1.0.0'
GROUPS=('canal_action','canal_other','rail_action','rail_other')
DEFAULT=dict(contract=CONTRACT,mode='off',start_generation=None,reset_generation=None,
    start=dict.fromkeys(GROUPS,.005),final=dict.fromkeys(GROUPS,.001),ramp_iterations=100,
    shape='linear',advance_on='healthy-entropy-update',measure_every=5,
    insolvency_start=dict(event_cost=.02,max_cost=.075),insolvency_steps=[
        dict(at_progress=0,insolvency=dict(event_cost=.01,max_cost=.075)),
        dict(at_progress=50,insolvency=dict(event_cost=.005,max_cost=.05))])
EXTENDED_STEPS=copy.deepcopy(DEFAULT['insolvency_steps'])+[
    dict(at_progress=100,insolvency=dict(event_cost=.0025,max_cost=.025))]
# Optional field: a single linear rise in the PPO entropy weight after the anneal.
RAISE='one_time_raise'
RAISE_CONTRACT='entropy-one-time-raise/1.0.0'
RAISE_FROM=.001
RAISE_TARGET=.005
RAISE_ITERATIONS=100
# Optional field: one step change in the PPO entropy weight of every group, from a generation after the completed
# anneal (g8564: .001 -> .0008, training_revision_g8564).
CHANGE='coefficient_change'
CHANGE_CONTRACT='entropy-coefficient-change/1.0.0'
# g8994: the same field as a list of such steps, oldest first; a later step is appended prospectively and the earlier
# ones stay (g8994: .0008 -> .00064, training_revision_g8994).
STEPS_CONTRACT='entropy-coefficient-changes/2.0.0'


def extended(c):
    """Append one prospective boundary; retain the original entropy clock."""
    require(c['contract'] in (CONTRACT,EXTENDED_CONTRACT) and c['ramp_iterations']==100 and
        c['insolvency_steps']==(EXTENDED_STEPS if c['contract']==EXTENDED_CONTRACT else DEFAULT['insolvency_steps']),
        'Third insolvency step requires the original 100-healthy-iteration schedule')
    return dict(copy.deepcopy(c),contract=EXTENDED_CONTRACT,insolvency_steps=copy.deepcopy(EXTENDED_STEPS))


def extend_config(config):
    result=copy.deepcopy(config);validate(result)
    result['update'][KEY]=extended(result['update'][KEY])
    validate(result)
    return result


def validate_raise(c):
    r=c[RAISE]
    require(type(r) is dict and set(r)=={'contract','start_generation','ramp_iterations','final'} and
        r['contract']==RAISE_CONTRACT and type(r['start_generation']) is int and r['start_generation']>=1 and
        type(r['ramp_iterations']) is int and r['ramp_iterations']==RAISE_ITERATIONS and
        r['final']==dict.fromkeys(GROUPS,RAISE_TARGET) and c['final']==dict.fromkeys(GROUPS,RAISE_FROM) and
        c['contract']==AUTO_CONTRACT and c['mode']=='on','Invalid one-time entropy raise')


def _step_ok(r,c):
    return (type(r['start_generation']) is int and r['start_generation']>=1 and type(r['final']) is dict and
        set(r['final'])==set(GROUPS) and all(type(v) is float and math.isfinite(v) and 0<v<=c['start'][g]
                                             for g,v in r['final'].items()))


def change_steps(r):
    """The coefficient change's steps, oldest first, as dict(start_generation, final) (one for the 1.0.0 field)."""
    if r['contract']==CHANGE_CONTRACT:return [dict(start_generation=r['start_generation'],final=r['final'])]
    return r['steps']


def validate_change(c):
    r=c[CHANGE]
    if type(r) is dict and r.get('contract')==STEPS_CONTRACT:
        steps=r.get('steps')
        require(set(r)=={'contract','steps'} and type(steps) is list and len(steps)>=2 and
            all(type(s) is dict and set(s)=={'start_generation','final'} and _step_ok(s,c) for s in steps) and
            all(a['start_generation']<b['start_generation'] for a,b in zip(steps,steps[1:])) and c['mode']=='on',
            'Invalid entropy coefficient changes')
        return
    require(type(r) is dict and set(r)=={'contract','start_generation','final'} and r['contract']==CHANGE_CONTRACT and
        _step_ok(r,c) and c['mode']=='on','Invalid entropy coefficient change')


def coefficient_change(start_generation,value):
    """The field that sets every group's PPO entropy weight to `value` from generation `start_generation` (the first
    iteration trained under it)."""
    return dict(contract=CHANGE_CONTRACT,start_generation=start_generation,final=dict.fromkeys(GROUPS,float(value)))


def later_change(r,start_generation,value):
    """Change `r` with one more step: every group's weight `value` from generation `start_generation`, after its last
    step (the 2.0.0 list; the earlier steps unchanged)."""
    steps=copy.deepcopy(change_steps(r))
    require(start_generation>steps[-1]['start_generation'],'A later entropy coefficient step starts after the last one')
    return dict(contract=STEPS_CONTRACT,steps=steps+[dict(start_generation=start_generation,
                                                          final=dict.fromkeys(GROUPS,float(value)))])


def validate_update(update):
    c=update[KEY]
    require(type(c) is dict and set(c)==set(DEFAULT)|({RAISE} if RAISE in c else set())|({CHANGE} if CHANGE in c else set())
        and c['contract'] in (CONTRACT,EXTENDED_CONTRACT,AUTO_CONTRACT),
        'Invalid entropy anneal contract/fields')
    if RAISE in c:validate_raise(c)
    if CHANGE in c:validate_change(c)
    if c['contract']==EXTENDED_CONTRACT:extended(c)
    if c['contract']==AUTO_CONTRACT:extended(dict(c,contract=EXTENDED_CONTRACT))
    require(c['mode'] in ('off','on') and c['shape']=='linear' and c['advance_on']=='healthy-entropy-update',
        'Invalid entropy anneal mode/shape/health rule')
    require((c['start_generation'] is None if c['mode']=='off' else
        type(c['start_generation']) is int and c['start_generation']>=1) and
        (c['reset_generation'] is None or type(c['reset_generation']) is int and c['reset_generation']>=0),
        'Invalid entropy anneal start/reset generation')
    for key in ('ramp_iterations','measure_every'):
        require(type(c[key]) is int and c[key]>=1,'Invalid entropy anneal '+key)
    for name in ('start','final'):
        require(type(c[name]) is dict and set(c[name])==set(GROUPS) and all(
            type(v) in (float,int) and math.isfinite(v) and v>0 for v in c[name].values()),
            'Invalid entropy anneal '+name)
    require(c['start']==update['fixed_entropy']['weights'] and all(c['final'][g]<=c['start'][g] for g in GROUPS)
        and all(v==update['entropy_weight'] for v in c['start'].values()),
        'Entropy anneal start must match its fixed preset; final cannot exceed start')
    from .utility import event_cost_upgrade
    from brass_ai.learning.reward import specification
    before=specification(insolvency=c['insolvency_start']);previous=-1
    require(type(c['insolvency_steps']) is list and c['insolvency_steps'],'Missing planned insolvency steps')
    for i,step in enumerate(c['insolvency_steps']):
        require(type(step) is dict and set(step)=={'at_progress','insolvency'} and
            type(step['at_progress']) is int and previous<step['at_progress']<=c['ramp_iterations'] and
            (i!=0 or step['at_progress']==0),'Invalid insolvency step boundary')
        after=specification(insolvency=step['insolvency'])
        require(event_cost_upgrade(before,after),'Unreviewed planned insolvency transition')
        before=after;previous=step['at_progress']
    return c


def post_transfer_cost(c,cost):
    from brass_ai.learning.post_transfer_reward import OLD_COST,ZERO_COST
    return (c['contract'] in (EXTENDED_CONTRACT,AUTO_CONTRACT) and
        c['insolvency_steps'][-1]['insolvency']==OLD_COST and cost==ZERO_COST)


def step_count(c,cost):
    specs=[c['insolvency_start']]+[s['insolvency'] for s in c['insolvency_steps']]
    # Zero charge follows the completed schedule; it does not add a boundary,
    # change the entropy clock or replay the old insolvency annealing.
    if post_transfer_cost(c,cost):return len(specs)-1
    require(cost in specs,'Applied insolvency is outside the entropy schedule')
    return specs.index(cost)


def validate(config):
    c=validate_update(config['update'])
    require(config['entropy_control']['mode']=='off' and
        config['entropy_control']['alpha_base']==config['update']['entropy_weight'],
        'Annealing requires adaptive entropy off and the unchanged start preset')
    n=step_count(c,config['insolvency'])
    if post_transfer_cost(c,config['insolvency']):
        from brass_ai.learning.post_transfer_reward import is_revised
        require(is_revised(config),'Zero charge requires the exact post-transfer reward recipe')
    require(c['mode']=='off' or n>=1,'Enable annealing together with insolvency step one')
    from .utility import reward_spec
    reward=reward_spec(config)
    require(config['search']['reward']==reward and
        ('teacher_phase' not in config or config['teacher_phase']['search']['reward']==reward),
        'Scheduled learner/search/teacher rewards differ')
    # Legacy teacher_value is dormant when teacher_enabled=false; preserve its
    # saved options instead of changing an unrelated, unreachable recipe.
    from brass_ai.rust_backend.lab_teacher_activation import is_on
    require(config.get('teacher_enabled') is False and
        (config.get('teacher_phase',{}).get('mode','off') in ('off','shadow') or is_on(config)),
        'Keep teacher fitting off during the entropy anneal experiment')
    return c


def raise_step(c,generation):
    """Steps of the one-time raise reached by this generation; the clock is the generation."""
    r=c.get(RAISE)
    return 0 if r is None else max(0,min(r['ramp_iterations'],generation-r['start_generation']+1))


def weights(c,k,generation):
    if c['mode']=='off' or generation<c['start_generation']:return copy.deepcopy(c['start'])
    change=c.get(CHANGE)
    if change is not None:
        active=[s for s in change_steps(change) if generation>=s['start_generation']]
        if active:return copy.deepcopy(active[-1]['final'])
    fraction=min(1.,k/c['ramp_iterations'])
    annealed={g:c['final'][g] if fraction==1 else c['start'][g]+(c['final'][g]-c['start'][g])*fraction for g in GROUPS}
    step=raise_step(c,generation)
    if not step:return annealed
    r=c[RAISE]
    if step==r['ramp_iterations']:return copy.deepcopy(r['final'])
    return {g:annealed[g]+(r['final'][g]-annealed[g])*step/r['ramp_iterations'] for g in GROUPS}


def waiting(s):
    c=s['config'];n=s['insolvency_steps_applied']
    return bool(c['mode']=='on' and n<len(c['insolvency_steps']) and
        s['progress']>=c['insolvency_steps'][n]['at_progress'])


def seal(s):
    s['waiting_for_insolvency_step']=waiting(s)
    s['applied']=weights(s['config'],s['progress'],s['last_generation']+1)
    return s


def validate_state(s,generation):
    require(type(s) is dict and set(s)=={'contract','config','started_at','progress','held','last_generation',
        'applied','insolvency','insolvency_steps_applied','waiting_for_insolvency_step','reset_count'} and
        s['contract']==STATE and s['last_generation']==generation,'Invalid committed entropy schedule state')
    c=s['config']
    validate_update(dict(entropy_schedule=c,fixed_entropy=dict(weights=c['start']),entropy_weight=next(iter(c['start'].values()))))
    require(all(type(s[k]) is int and s[k]>=0 for k in ('progress','held','last_generation','insolvency_steps_applied','reset_count'))
        and s['progress']<=c['ramp_iterations'] and (s['started_at'] is None or type(s['started_at']) is int and s['started_at']>=1),
        'Invalid entropy schedule counters')
    require(s['insolvency_steps_applied']==step_count(c,s['insolvency']) and
        (c['mode']=='off' or s['insolvency_steps_applied']>=1 and s['started_at'] is not None) and
        s['applied']==weights(c,s['progress'],generation+1) and s['waiting_for_insolvency_step']==waiting(s),
        'Entropy schedule coefficients/reward receipt differ')
    require(not post_transfer_cost(c,s['insolvency']) or s['progress']==c['ramp_iterations'],
        'Post-transfer reward requires the completed entropy clock')
    return s


def restore(config,saved,generation):
    """Pure, repeatable adoption from the checkpoint-bound exploration state.

    Until a new iteration commits, state.json and the checkpoint keep the old
    schedule. The signed config transition is replayed without advancing k.
    """
    if KEY not in config['update']:
        require(saved is None,'Cannot silently drop a committed entropy schedule; use off')
        return None
    c=validate(config);n=step_count(c,config['insolvency'])
    if saved is None:
        require(c['reset_generation'] is None and (c['mode']=='off' and n==0 or
            c['mode']=='on' and c['start_generation']>=generation+1 and n==1),
            'Initial entropy schedule must start prospectively with its first reward step')
        return seal(dict(contract=STATE,config=copy.deepcopy(c),started_at=c['start_generation'],progress=0,held=0,
            last_generation=generation,insolvency=copy.deepcopy(config['insolvency']),insolvency_steps_applied=n,reset_count=0))
    s=copy.deepcopy(validate_state(saved,generation));old=s['config'];previous=s['insolvency_steps_applied']
    immutable=lambda x:{k:v for k,v in x.items() if k not in ('mode','start_generation','reset_generation')}
    same=immutable(old)==immutable(c)
    if not same and old['contract']==CONTRACT and c['contract']==EXTENDED_CONTRACT:
        same=extended(old)==c
    if not same and old['contract']==EXTENDED_CONTRACT and c['contract']==AUTO_CONTRACT:
        same=dict(old,contract=AUTO_CONTRACT)==c
    if not same and RAISE in c and RAISE not in old:
        same=immutable(old)==immutable({k:v for k,v in c.items() if k!=RAISE})
        require(not same or (s['progress']==c['ramp_iterations'] and not waiting(s) and c[RAISE]['start_generation']>generation),
            'The one-time entropy raise starts prospectively, after the completed anneal')
    if not same and CHANGE in c and CHANGE not in old:
        same=immutable(old)==immutable({k:v for k,v in c.items() if k!=CHANGE})
        require(not same or (s['progress']==c['ramp_iterations'] and not waiting(s) and
                             all(x['start_generation']>generation for x in change_steps(c[CHANGE]))),
            'The entropy coefficient change starts prospectively, after the completed anneal')
    if not same and CHANGE in c and CHANGE in old:
        # g8994: later steps appended to an adopted change; its own steps stay exactly as they were.
        a,b=change_steps(old[CHANGE]),change_steps(c[CHANGE])
        same=(immutable({k:v for k,v in old.items() if k!=CHANGE})==immutable({k:v for k,v in c.items() if k!=CHANGE})
              and len(b)>len(a) and b[:len(a)]==a)
        require(not same or (s['progress']==c['ramp_iterations'] and not waiting(s) and
                             all(x['start_generation']>generation for x in b[len(a):])),
            'A later entropy coefficient step starts prospectively, after the completed anneal')
    require(same,'Cannot silently alter an adopted entropy ramp or reward plan')
    reset=c['reset_generation']!=old['reset_generation']
    if reset:
        require(c['mode']=='on' and c['reset_generation']==generation and c['start_generation']>=generation+1
            and n<=1,'Explicit entropy reset requires a prospective start before the second reward step')
        s.update(progress=0,held=0,started_at=c['start_generation'],reset_count=s['reset_count']+1)
    elif c['mode']=='on' and (old['mode']=='off' or c['start_generation']!=old['start_generation']):
        require(old['mode']=='off' and c['start_generation']>=generation+1,'Entropy start is in the past or already active')
        if s['started_at'] is None:s['started_at']=c['start_generation']
    if n!=previous:
        from .utility import event_cost_upgrade,reward_spec
        before=copy.deepcopy(config);before['insolvency']=s['insolvency']
        require(abs(n-previous)==1 and event_cost_upgrade(reward_spec(before),reward_spec(config)),
            'Entropy reward receipt requires one reviewed step')
        if n>previous:require(s['progress']>=c['insolvency_steps'][n-1]['at_progress'],'Insolvency step is not due')
    elif config['insolvency']!=s['insolvency']:
        require(post_transfer_cost(c,config['insolvency']) and
            s['insolvency']==c['insolvency_steps'][-1]['insolvency'] and
            s['progress']==c['ramp_iterations'] and not reset,
            'Only the reviewed completed-clock post-transfer charge removal is allowed')
    s.update(config=copy.deepcopy(c),insolvency=copy.deepcopy(config['insolvency']),insolvency_steps_applied=n)
    return seal(s)


def restore_run(config,state):
    """Replay signed boundary changes if a restart preceded the next PPO commit.

    In particular, on -> off or reset -> off before any collection must keep
    the already applied reward and reset receipt. Never invent a starting step
    just because an edited config names a lower cost.
    """
    saved=(state.get('exploration') or {}).get(KEY);generation=state['iteration']
    if 'signature' in state:
        known={digest(state['signature']):state['signature']};tail=digest(state['signature']);chain=[]
        for transition in reversed(state.get('source_transitions',[])):
            if transition['iteration']==generation and transition['checkpoint']==state['history'][-1] and transition['to_signature']==tail:
                chain.append(transition);origin=transition['from_signature'];tail=digest(origin);known[tail]=origin
        for transition in reversed(chain):
            target=known[transition['to_signature']]['config']
            saved=restore(target,saved,generation)
    return restore(config,saved,generation)


def effective(config,state):
    s=validate_state(state[KEY],state['generation']);c=validate(config)
    require(c==s['config'] and config['insolvency']==s['insolvency'],'Entropy schedule has not adopted the current config')
    return copy.deepcopy(s['applied'])


def raise_config(config,generation):
    """Add the one-time raise, beginning with the next committed generation."""
    result=copy.deepcopy(config);c=validate_update(result['update'])
    if RAISE in c:return result
    c[RAISE]=dict(contract=RAISE_CONTRACT,start_generation=generation+1,ramp_iterations=RAISE_ITERATIONS,
        final=dict.fromkeys(GROUPS,RAISE_TARGET))
    validate_update(result['update'])
    return result


def without_raise(config):
    result=copy.deepcopy(config);result['update'][KEY].pop(RAISE,None)
    return result


def without_change(config):
    result=copy.deepcopy(config);result['update'][KEY].pop(CHANGE,None)
    return result


def receipt(config,state):
    s=state[KEY]
    return dict(contract=s['config']['contract'],config_id=digest(config['update'][KEY]),generation=state['generation']+1,
        progress=s['progress'],alphas=effective(config,state))


def behavior_weights(update,behavior):
    c=validate_update(update);r=getattr(behavior,KEY,None)
    require(type(r) is dict and set(r)=={'contract','config_id','generation','progress','alphas'} and
        r['contract']==c['contract'] and r['config_id']==digest(c) and type(r['generation']) is int and r['generation']>=1
        and type(r['progress']) is int and 0<=r['progress']<=c['ramp_iterations'],
        'Missing/incompatible collected entropy schedule receipt')
    expected=weights(c,r['progress'],r['generation'])
    require(r['alphas']==expected and behavior.entropy_alphas==expected,'Collected/PPO scheduled entropy coefficients differ')
    return expected


def advance(s,config,*,generation,healthy):
    s=copy.deepcopy(validate_state(s,generation-1));validate(config)
    require(s['config']==config['update'][KEY] and s['insolvency']==config['insolvency'],'Unadopted entropy schedule')
    applied=copy.deepcopy(s['applied']);before=s['progress'];c=s['config']
    if c['mode']=='off':reason='disabled'
    elif generation<c['start_generation']:reason='before_start'
    elif waiting(s):reason='waiting_for_insolvency_step';s['held']+=1
    elif before>=c['ramp_iterations']:reason='complete'
    elif healthy:s['progress']+=1;reason='healthy_commit'
    else:s['held']+=1;reason='unhealthy'
    s['last_generation']=generation;seal(s)
    report=dict(contract=c['contract'],mode=c['mode'],generation=generation,started_at=s['started_at'],
        progress_before=before,progress=s['progress'],ramp_iterations=c['ramp_iterations'],held=s['held'],
        healthy=bool(healthy),reason=reason,effective_alpha=applied,next_alpha=copy.deepcopy(s['applied']),
        insolvency=copy.deepcopy(s['insolvency']),insolvency_steps_applied=s['insolvency_steps_applied'],
        waiting_for_insolvency_step=s['waiting_for_insolvency_step'],
        next_insolvency_step=copy.deepcopy(c['insolvency_steps'][s['insolvency_steps_applied']])
            if s['insolvency_steps_applied']<len(c['insolvency_steps']) else None,
        **({RAISE:dict(contract=c[RAISE]['contract'],start_generation=c[RAISE]['start_generation'],
            step=raise_step(c,generation),next_step=raise_step(c,generation+1),ramp_iterations=c[RAISE]['ramp_iterations'],
            scope='Counts committed iterations, healthy or not; the anneal itself is complete')} if RAISE in c else {}),
        **({CHANGE:change_report(c[CHANGE],generation)} if CHANGE in c else {}),
        scope=('Loss coefficients used this iteration; progress commits with the checkpoint. Due reward stages apply automatically before the next collection, with incompatible replay retired.'
            if automatic(config) else 'Loss coefficients used this iteration; progress commits with the checkpoint. Reward changes require a reviewed restart, never a live automatic edit.'))
    return s,report


def change_report(r,generation):
    """The step in force at `generation` (else the first one), whether one is, and for the 2.0.0 list every step."""
    steps=change_steps(r);active=[s for s in steps if generation>=s['start_generation']]
    step=active[-1] if active else steps[0]
    return dict(contract=r['contract'],start_generation=step['start_generation'],final=copy.deepcopy(step['final']),
        active=bool(active),**({'steps':copy.deepcopy(steps)} if r['contract']==STEPS_CONTRACT else {}))


def measurement_due(config,generation):
    c=config['update'].get(KEY)
    return bool(c and c['mode']=='on' and generation>=c['start_generation'] and
        (generation-c['start_generation']+1)%c['measure_every']==0)


def _reward(config,cost):
    from .utility import reward_spec
    config['insolvency']=copy.deepcopy(cost);config['search']['reward']=reward_spec(config)
    if 'teacher_phase' in config:config['teacher_phase']['search']['reward']=reward_spec(config)


def automatic(config):
    return config.get('update',{}).get(KEY,{}).get('contract')==AUTO_CONTRACT


def automatic_config(config):
    """Opt in without changing the clock, applied reward, or unrelated recipe."""
    result=copy.deepcopy(config);c=validate(result)
    require(c['contract'] in (EXTENDED_CONTRACT,AUTO_CONTRACT),'Automatic stages require the extended reward plan')
    c['contract']=AUTO_CONTRACT;validate(result)
    return result


def follow_committed(config,state):
    """An original launch config follows its own durable automatic stages.

    Only the three synchronized reward fields may differ. Never silently
    overwrite a different plan, unrelated config edit, or source identity.
    """
    if not automatic(config):return config
    saved=state['signature']['config']
    if not automatic(saved):return config
    validate(config);validate(saved)
    if config==saved:return config
    c=config['update'][KEY]
    if step_count(c,config['insolvency'])>=step_count(c,saved['insolvency']):return config
    expected=copy.deepcopy(config);_reward(expected,saved['insolvency'])
    require(expected==saved,'Automatic reward resume cannot replace unrelated configuration changes')
    restore_run(saved,state)  # Verify the checkpoint-bound transition chain.
    return copy.deepcopy(saved)


def automatic_next(config,state):
    """One due stage, only from committed evidence, before any new collection."""
    if not automatic(config):return config
    current=restore_run(config,state)
    if not waiting(current):return config
    return configure(config,state,'insolvency-step')


def automatic_receipt(config,state):
    if not automatic(config) or config['insolvency']==state['signature']['config']['insolvency']:return None
    from brass_ai.learning.post_transfer_reward import transition
    # This exact externally authorized change follows the completed clock;
    # it is not an automatically due annealing boundary.
    if transition(state['signature']['config'],config):return None
    before=automatic_config(state['signature']['config'])
    current=restore_run(before,state)
    require(automatic_next(before,state)==config,'Automatic reward receipt differs from the next committed boundary')
    return dict(contract=AUTO_MIGRATION,generation=state['iteration'],progress=current['progress'],
        step_before=current['insolvency_steps_applied'],step_after=current['insolvency_steps_applied']+1,
        before=copy.deepcopy(current['insolvency']),after=copy.deepcopy(config['insolvency']),
        first_collection_generation=state['iteration']+1,
        scope='Automatic committed boundary; preserve weights/Adam/RNG/progress; retire incompatible PPG targets after durable adoption')


def configure(config,state,command,*,start=None,reset=False,reverse=False):
    result=copy.deepcopy(config);update=result['update'];g=state['iteration']
    update.setdefault(KEY,copy.deepcopy(DEFAULT));c=validate_update(update)
    # Adoption may have committed its signature but not its first new checkpoint.
    current=restore_run(result,state)
    if command=='on':
        require(not reverse,'Reverse is only valid for an insolvency step')
        requested=g+1 if start in (None,'next') else int(start)
        if c['mode']=='on' and not reset:
            require(start in (None,'next') or requested==c['start_generation'],'Schedule already on; use an explicit reset')
        else:
            require(requested>=g+1,'Entropy start generation is in the past')
            c.update(mode='on',start_generation=requested)
        if reset:c['reset_generation']=g
        if current['insolvency_steps_applied']==0:_reward(result,c['insolvency_steps'][0]['insolvency'])
    elif command=='off':
        require(not reset and not reverse and start is None,'Invalid off options')
        c.update(mode='off',start_generation=None)
    elif command=='insolvency-step':
        require(not reset and start is None and KEY in config['update'],'Start the entropy schedule before its reward steps')
        n=current['insolvency_steps_applied'];target=n-1 if reverse else n+1
        require(1<=target<=len(c['insolvency_steps']),'No listed reward step in that direction')
        if not reverse:
            require(c['mode']=='on','Turn the entropy schedule on before applying its next reward step')
            require(current['progress']>=c['insolvency_steps'][target-1]['at_progress'],'Insolvency step not due')
        _reward(result,c['insolvency_steps'][target-1]['insolvency'])
    else:raise ValueError('Unknown entropy schedule command')
    validate(result);restore(result,current,g)
    return result


def reviewed_config(config,state,target):
    """Only exact helper transformations, for the pinned source-review handler."""
    c=target['update'].get(KEY);require(c is not None,'Use off instead of removing the schedule')
    previous=config['update'].get(KEY)
    command=('on' if c['mode']=='on' else 'off')
    if previous is not None and c==previous and config['insolvency']!=target['insolvency']:command='insolvency-step'
    reset=c.get('reset_generation') is not None and c.get('reset_generation')!=(previous or {}).get('reset_generation')
    result=configure(config,state,command,start=c['start_generation'] if command=='on' else None,reset=reset,
        reverse=command=='insolvency-step' and step_count(c,target['insolvency'])<step_count(c,config['insolvency']))
    require(result==target,'Unrelated settings changed with the entropy schedule')
    return result
