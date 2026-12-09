"""Qualified, balanced strong-checkpoint lineups; the PL estimator is unchanged."""
import copy
from collections import Counter

from brass_ai.learning.contracts import digest, require
from .plackett_luce import IL, V4

CONTRACT='competitive-rating-coverage/1.0.0'
DEFAULT=dict(contract=CONTRACT,win_share_above=.8,reference_setups_each=4,
    competitive_setups=24,selection='nearest-balanced-distinct')
SEED='trained-start-baseline'
WITH_SEED=dict(DEFAULT,contract='competitive-rating-coverage/2.0.0',reference_setups_each=2,
    seed_reference=dict(agent=SEED,source_generation=1290,setups=4,source='bound-fresh-run-seed'))
G1290_BASELINE=dict(WITH_SEED,contract='competitive-rating-coverage/3.0.0',reference_setups_each=0,
    seed_reference=dict(WITH_SEED['seed_reference'],setups=8))


IMPORTED='source-'  # g6190: the restart source's rated checkpoints from after the restart generation


def imported(name):
    """g6190: a rated checkpoint carried over from the restart's source run, rated there after the restart generation
    (named 'source-generation-NNNNNN'). An opponent and a fit parameter, never this run's previous rated checkpoint."""
    return name.startswith(IMPORTED)


def zero_agent(config):
    return SEED if config.get('rating_coverage')==G1290_BASELINE else IL


def previous(config):
    """Project the new rating-only settings to the reviewed training recipe."""
    return dict(config,rating_coverage=WITH_SEED) if zero_agent(config)==SEED else config


def validate(config, rating):
    require(type(config) is dict and config in (DEFAULT,WITH_SEED,G1290_BASELINE) and rating['setups']==32 and
        rating['seat_rotations']==4 and rating['nearest_opponents']>=3,
        'Competitive rating coverage requires the versioned 32-setup protocol')
    return config


def prepare(root, state, config):
    if 'rating_coverage' not in config:return None
    validate(config['rating_coverage'],config['rating'])
    from . import panel_gates
    saved=copy.deepcopy(state['ratings'].get('coverage',dict(contract=CONTRACT,activated=None)))
    require(set(saved)=={'contract','activated'} and saved['contract']==CONTRACT,'Invalid rating-coverage state')
    active=saved['activated']
    if active is not None:
        if 'manual_override' in active:
            from .trained_startup import verify_gates
            require(active==dict(generation=0,manual_override=verify_gates(state,config)),
                'Competitive PL override differs from authorized startup')
            return saved
        require(set(active)=={'generation','panels'} and type(active['generation']) is int and
            0<=active['generation']<=state['iteration'] and set(active['panels'])==set(panel_gates.NAMES),
            'Invalid competitive rating activation')
        for name, evidence in active['panels'].items():
            require(evidence['generation']<=active['generation'] and evidence['win_share']>.8,
                'Competitive rating gate requires both panel win shares above 80%')
            panel_gates.verify_evidence(root,state['ratings'],name,evidence)
        return saved
    evidence=panel_gates.latest_evidence(root,state,config)
    if all(evidence[n] is not None and evidence[n]['win_share']>.8 for n in panel_gates.NAMES):
        saved['activated']=dict(generation=state['iteration'],panels=evidence)
    return saved


def lineups(rating, agents, candidate, scores, generation, anchor=None,coverage_config=None,slot=None,seeds=None,nearest=None):
    """One balanced list per setup, rotated identically through all four seats. g9680: `seeds` (48, the reviewed 32
    first) and `nearest` (12 opponents) when the revision supplies them, else rating['seeds'] and the config's count."""
    c=rating['config']; seeds=rating['seeds'] if seeds is None else seeds
    count=c['nearest_opponents'] if nearest is None else nearest
    g1290=coverage_config==G1290_BASELINE
    seeded=coverage_config in (WITH_SEED,G1290_BASELINE)
    require(not seeded or SEED in agents,'Missing trained-start PL reference')
    checkpoints=[a for a,e in agents.items() if a not in (IL,V4,SEED,candidate) and
        e['kind']=='model' and a in scores]
    own=[a for a in checkpoints if not imported(a)]  # g6190: the previous rated checkpoint is this run's own
    last=max(own,key=lambda a:(agents[a]['checkpoint']['generation'],a)) if own else None
    theta=scores[last]['theta'] if last else 0.
    ordered=sorted(checkpoints,key=lambda a:(abs(scores[a]['theta']-theta),a))
    # Checkpoint generations can share weights. A model identity gets one slot.
    excluded={agents[candidate]['checkpoint']['model_id'],agents[IL]['checkpoint']['model_id']}
    if seeded:excluded.add(agents[SEED]['checkpoint']['model_id'])
    available=[]; seen=set(excluded)
    required=list(dict.fromkeys(a for a in (last,anchor) if a in checkpoints))
    for a in required+ordered:
        identity=agents[a]['checkpoint']['model_id']
        if identity not in seen: available.append(a); seen.add(identity)
        if len(available)==count:break
    # Spread reference setups every four positions, and rotate that pattern
    # through all fixed seeds over successive slots, rather than pinning IL/v4.
    # `slot` counts rated generations (rating_cadence.ordinal); one step per slot, as before.
    offset=(generation//c['every_iterations'] if slot is None else slot)%len(seeds)
    if g1290:
        pattern=[SEED]*coverage_config['seed_reference']['setups']
        fallback_references=(SEED,)
    else:
        pattern=[IL,SEED,V4,SEED,IL,SEED,V4,SEED] if seeded else [IL,V4]*4
        fallback_references=(IL,V4,SEED) if seeded else (IL,V4)
    references={(offset+4*i)%len(seeds):a for i,a in enumerate(pattern)}
    counts=Counter(); rows=[]; fallback=Counter(); position_counts=Counter()
    for i,seed in enumerate(seeds):
        base=[candidate]; reference=references.get(i)
        if reference:base.append(reference)
        needed=4-len(base);chosen=[]
        for _ in range(min(needed,len(available))):
            options=[a for a in available if a not in chosen]
            a=min(options,key=lambda a:(counts[a],digest(dict(seed=c['seed'],slot=generation,setup=seed,agent=a))))
            chosen.append(a);counts[a]+=1
        base+=chosen
        # Explicit startup/duplicate-model fallback: unique references first;
        # only duplicate a seat when there are not enough frozen identities.
        for a in fallback_references:
            if len(base)<4 and a not in base:base.append(a);fallback[a]+=1
        while len(base)<4:
            options=available or ([SEED] if g1290 else [IL,V4])
            a=min(options,key=lambda a:(position_counts[a]+base.count(a),a))
            base.append(a);fallback[a]+=1
        position_counts.update(base[1:])
        for seat in range(4):rows.append(dict(seed=seed,seat=seat,kind='rating',agents=base))
    require(len(rows)==4*len(seeds) and seeds[:c['setups']]==rating['seeds'] and len(rows) in (128,192),
            'Competitive rating changed the game budget')
    estimated=theta-scores.get(SEED,{}).get('theta',0.) if g1290 and last else theta
    return rows,dict(contract=(coverage_config or DEFAULT)['contract'],active=True,estimated_theta=estimated,nearest=available,
        required_opponents=required,previous_rated_checkpoint=last,active_kl_reference=anchor,
        reference_setup_indices={str(i):a for i,a in sorted(references.items())},
        rated_setup_appearances=dict(counts),opponent_setup_appearances=dict(position_counts),
        startup_fallback_seats=dict(fallback),main_games=len(rows),
        rated_opponents_per_game=sum(counts.values())/len(seeds))


def seed_reference(root,state,config):
    """Reuse the immutable original seed; never call it a current-run generation."""
    if config.get('rating_coverage') not in (WITH_SEED,G1290_BASELINE):return None
    from brass_ai.bank import sha
    from brass_ai.learning.contracts import project_path
    origin=state['origin'];entry=copy.deepcopy(origin['seed_checkpoint'])
    require(origin['seed_generation']==1290 and entry['generation']==1290 and
        entry['model_id']==origin['parent_model_id'] and sha(project_path(root,entry['path']))==entry['sha256'],
        'Original trained-start baseline is missing/changed; never substitute a new-run g1290')
    # Zero here denotes an external baseline, not an IL or learner generation.
    entry['generation']=0
    result=dict(kind='model',checkpoint=entry,reference_role='trained-start-baseline',
        source_generation=1290,source_run=origin['source_run'],fixed=False)
    previous=state['ratings']['agents'].get(SEED)
    require(previous is None or previous==result,'Trained-start baseline association changed')
    return result
