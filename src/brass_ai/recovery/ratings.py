"""Immutable held-out rating slots; never PPO rows or PFSP sampling scores."""
import copy
import json
from pathlib import Path
import random
import re
import time
import numpy as np
import torch

from brass_ai.bank import read,sha
from brass_ai.learning.contracts import digest,project_path,require
from brass_ai.learning.replay import terminal_targets
from brass_ai.step5.league import seeds_for,write_json,implementation_id
from .plackett_luce import IL,V4,estimate,check_dependencies
from .quality_config import validate_rating
from .rating_coverage import SEED,zero_agent,imported

HISTORY_ITERATIONS=100
ARCHIVE_FORMAT='plackett-luce-history/1.0.0'


def archived_slot_directory(run,slot):
    """Old archives use canonical names; new source slots retain their path."""
    from .retention import safe
    name=f'generation-{slot["generation"]:06d}'
    parent=safe(run,run/'ratings'/'slots')
    require('directory' not in slot or (type(slot['directory']) is str and
        slot['directory'].startswith('ratings/slots/') and '..' not in slot['directory'].split('/')),
        'Invalid archived rating slot directory')
    directory=safe(run,run/slot['directory']) if 'directory' in slot else safe(run,parent/name)
    require(directory.parent==parent and re.fullmatch(re.escape(name)+r'(-source-[0-9a-f]{16})?',directory.name)
        and ('directory' not in slot or slot['directory']=='ratings/slots/'+directory.name),
        'Invalid archived rating slot directory')
    return directory


def archived_history(root,state):
    reference=state.get('archive')
    if reference is None:return dict(format=ARCHIVE_FORMAT,slots=[],games=[])
    path=project_path(root,reference['path'])
    require(sha(path)==reference['sha256'],'Archived rating evidence changed')
    data=read(path)
    require(set(data)=={'format','slots','games'} and data['format']==ARCHIVE_FORMAT and
            isinstance(data['slots'],list) and isinstance(data['games'],list),'Invalid rating history archive')
    generations=[s['generation'] for s in data['slots']]
    require(generations==sorted(set(generations)) and all(type(g) is int and g>0 for g in generations),
            'Invalid archived rating generations')
    require({g['slot'] for g in data['games']}==set(generations),'Archived rating games/slots differ')
    return data


def panel_history(root,state):
    return [s['panels'] for s in archived_history(root,state)['slots']]+[
        read(project_path(root,s['panels']['path'])) for s in state['slots']]


def compact_history(root,run,state):
    """Publish compact cumulative evidence before retiring full slot folders."""
    rating=state['ratings'];cutoff=state['iteration']-HISTORY_ITERATIONS
    # Keep the latest fit available even for a custom cadence over 100 rounds.
    expired=[s for s in rating['slots'] if s['generation']<=cutoff and s['report']!=rating['latest_report']]
    if not expired:return
    from .retention import owned,safe,active
    root,run=owned(root,run)
    require(not active(run,allow_owner=True),'Cannot compact ratings in another active run')
    # Live GAE rating evidence contains (generation, points) tuples. JSON
    # persists these as lists; compare the same representation we committed.
    # Retain the full-state stale-writer guard, not only an iteration check.
    persisted=json.loads(json.dumps(state,allow_nan=False))
    require(read(run/'state.json')==persisted,'Run advanced during rating compaction')
    archive=copy.deepcopy(archived_history(root,rating))
    for slot in expired:
        # Exact receipts remain mandatory before any source evidence is retired.
        for key in ('records','report','spec','panels','bootstrap'):
            path=safe(run,project_path(root,slot[key]['path']))
            require(sha(path)==slot[key]['sha256'],'Committed rating evidence changed')
        rows=[json.loads(line) for line in project_path(root,slot['records']['path']).read_text(encoding='utf-8').splitlines()]
        require(rows and all(r['slot']==slot['generation'] for r in rows),'Retired rating games/slot differ')
        archive['games'].extend(rows)
        directory=safe(run,project_path(root,slot['spec']['path']).parent)
        archived_slot=dict(generation=slot['generation'],directory=directory.relative_to(run).as_posix())
        archived_slot_directory(run,archived_slot)
        archive['slots'].append(dict(**archived_slot,
            panels=read(project_path(root,slot['panels']['path'])),
            original_sha256={k:slot[k]['sha256'] for k in ('records','report','spec','panels','bootstrap')}))
    require(len({g['game_id'] for g in archive['games']})==len(archive['games']),'Rating archive repeats a game')
    # Immutable content-addressed publication keeps the old state usable if the
    # process stops before the atomic state replacement. Cleanup runs afterward.
    path=safe(run,run/'ratings'/('history-'+digest(archive)+'.json'))
    write_once(path,archive)
    expired_generations={s['generation'] for s in expired}
    updated=copy.deepcopy(rating)
    updated.update(archive=receipt(root,path),slots=[s for s in rating['slots'] if s['generation'] not in expired_generations])
    committed=dict(state,ratings=updated)
    write_json(run/'state.json',committed)
    state['ratings']=updated


def stored_in(path):
    """The run directory that holds a rated checkpoint's weights (population/ and seed/ files sit one level down);
    a directory name, never a file path, so a retired entry pins nothing."""
    from pathlib import PurePosixPath
    parent=PurePosixPath(path).parent
    return (parent.parent if parent.name in ('population','seed') else parent).as_posix()


def retire_named(rating,names,**extra):
    """g6670: move the named rated checkpoints from rating['agents'] to rating['retired_agents'] as name ->
    dict(kind, generation, model_id, stored_in, **extra), without a weights path, so retention no longer pins their
    files. Names already retired or absent are skipped. Returns the names retired now."""
    agents=rating['agents'];retired=rating.setdefault('retired_agents',{});done=[]
    for a in names:
        if a not in agents:continue
        require(a not in (IL,V4,SEED) and agents[a]['kind']=='model','Only rated history checkpoints retire')
        require(a not in retired,'A rated checkpoint was retired twice')
        entry=agents.pop(a)['checkpoint']
        retired[a]=dict(kind='model',generation=entry['generation'],model_id=entry['model_id'],
                        stored_in=stored_in(entry['path']),**extra)
        done.append(a)
    return done


def retire_checkpoints(rating,keep):
    """g6670: keep the latest `keep` rated history checkpoints in rating['agents'] (generation-0, v4 and the
    trained-start baseline stay as references) and retire the older ones (retire_named). Returns the names retired
    now."""
    agents=rating['agents']
    rated=sorted((a for a,e in agents.items() if a not in (IL,V4,SEED) and e['kind']=='model'),
                 key=lambda a:(agents[a]['checkpoint']['generation'],a))
    return retire_named(rating,rated[:-keep] if len(rated)>keep else [])


def known_agents(rating):
    """g6670: the kept agents and the retired ones (generation and model id only), for the PL report's plot and
    alerts, which name every agent of the fitted games."""
    retired={a:dict(kind=e['kind'],checkpoint=dict(generation=e['generation'],model_id=e['model_id']))
             for a,e in rating.get('retired_agents',{}).items()}
    return dict(retired,**rating['agents'])


def latest_games(games,count):
    """g6670: the latest `count` rated games, in the PL encoding's order (slot, setup, candidate seat, game id)."""
    ordered=sorted(games,key=lambda g:(g['slot'],g['setup_id'],g['candidate_seat'],g['game_id']))
    return ordered[-count:]


def initialize(root,run,state,config):
    c=validate_rating(config['rating'])
    if c['enabled']:
        check_dependencies()
        try:import matplotlib
        except ImportError as error:raise ValueError('Strength plots need matplotlib; install requirements-step5.txt') from error
    from .legacy_search import legacy_spec
    # Bank admission "evaluation" means the reserved Pottery opponent, not a
    # held-out game. Balanced belongs to the training bank, as in existing
    # mixed-v4 panels; these jobs still carry evaluation provenance/splits.
    v4=legacy_spec(root,c['v4_profile'],config['legacy_budget'],purpose='training',search_free=True,
                   work_budget=config['legacy_opponent_work_budget'])
    from .quality_pool import reference
    anchor=next(m for m in state['population'] if m['generation']==0)
    seeds,_=seeds_for(c['seed'],c['setups'],'validation')
    return dict(contract=c['contract'],config=copy.deepcopy(c),seeds=seeds,slots=[],
        agents={IL:dict(kind='model',checkpoint=reference(anchor)),V4:dict(kind='v4',policy=v4)},
        latest_report=None,scope='Independent held-out evidence; never a sampling score')


def validate_state(root,state,config):
    require(state['contract']==config['contract'] and state['config']==config,'Rating config differs')
    seeds,_=seeds_for(config['seed'],config['setups'],'validation')
    require(state['seeds']==seeds and IL in state['agents'] and V4 in state['agents'],'Rating reference/setup identity differs')
    archived=archived_history(root,state)['slots']
    generations=[s['generation'] for s in archived+state['slots']]
    require(generations==sorted(set(generations)) and all(g%config['every_iterations']==0 for g in generations),
            'Invalid committed rating slots')
    for slot in state['slots']:
        for key in ('records','report','spec','panels','bootstrap'):
            receipt=slot[key];require(sha(project_path(root,receipt['path']))==receipt['sha256'],'Committed rating evidence changed')
    return state


def validate_frozen_reference(root,rating):
    """Fail at continuation startup, not after five more training iterations."""
    if not rating['config']['enabled']:return
    policy=rating['agents'][V4]['policy']
    if policy.get('search_runtime'):
        from .legacy_search import frozen_rating_runtime
        require(policy.get('search_free') is True,'Rating reference must remain search-free')
        frozen_rating_runtime(root,policy['search_runtime'],policy['parent'])


def write_once(path,data):
    """Slot files are immutable; retries must reproduce their exact contents."""
    raw=(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    if path.exists():require(path.read_bytes()==raw,'Immutable rating file changed: '+str(path));return
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_bytes(raw);temp.replace(path)


def receipt(root,path):return dict(path=path.relative_to(root).as_posix(),sha256=sha(path))


def append_games(path,rows):
    require(len({r['game_id'] for r in rows})==len(rows),'Duplicate rating game id')
    raw=''.join(json.dumps(r,sort_keys=True,allow_nan=False)+'\n' for r in sorted(rows,key=lambda r:r['game_id'])).encode()
    if path.exists():require(path.read_bytes()==raw,'Append-only rating slot differs');return
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.jsonl.tmp');temp.write_bytes(raw);temp.replace(path)


def read_games(root,state):
    result=list(archived_history(root,state)['games'])
    for slot in state['slots']:
        item=slot['records'];path=project_path(root,item['path'])
        require(sha(path)==item['sha256'],'Append-only rating games changed')
        result.extend(json.loads(line) for line in path.read_text(encoding='utf-8').splitlines())
    require(len({r['game_id'] for r in result})==len(result),'Rating store repeats a game')
    return result


def slot_spec(root,run,rating,entry,config,*,anchor_agent=None):
    generation=entry['generation'];agent=f'generation-{generation:06d}';c=config['rating']
    baseline=zero_agent(config)
    agents=copy.deepcopy(rating['agents']);agents[agent]=dict(kind='model',checkpoint=copy.deepcopy(entry))
    previous=read(project_path(root,rating['latest_report']['path'])) if rating['latest_report'] else None
    scores=previous['ratings'] if previous else {}
    coverage=None
    if 'rating_coverage' in config and (baseline==SEED or rating.get('coverage',{}).get('activated')):
        from .rating_coverage import lineups as competitive_lineups
        from .rating_cadence import ordinal
        from . import training_revision_g9680 as g9680  # g9680: 48 setups (192 games) and 12 opponents
        lineups,coverage=competitive_lineups(rating,agents,agent,scores,generation,anchor_agent,config['rating_coverage'],
                                             slot=ordinal(config,generation),seeds=g9680.rating_seeds(config,rating),
                                             nearest=g9680.nearest_opponents(config))
        nearest=coverage['nearest'];estimate_theta=coverage['estimated_theta']
    else:
        checkpoints=[a for a in agents if a not in (IL,V4,SEED,agent) and a in scores]
        own=[a for a in checkpoints if not imported(a)]  # g6190: this run's own previous rated checkpoint
        last=max(own,key=lambda a:agents[a]['checkpoint']['generation']) if own else None
        estimate_theta=scores[last]['theta'] if last else 0.
        nearest=sorted(checkpoints,key=lambda a:(abs(scores[a]['theta']-estimate_theta),a))[:c['nearest_opponents']]
        available=nearest or [IL,V4];lineups=[]
        for i,seed in enumerate(rating['seeds']):
            rng=random.Random(digest(dict(seed=c['seed'],setup=seed,slot=generation)))
            opponents=rng.sample(available,2) if len(available)>=2 else available*2
            base=[agent,IL if i%2==0 else V4]+opponents
            for seat in range(4):lineups.append(dict(seed=seed,seat=seat,kind='rating',agents=base))
    if baseline==IL:
        retired=rating.get('panel_gates',{}).get('retired',{}) if 'panel_gates' in config else {}
        for seed in rating['seeds'][:c['panel_setups']]:
            for seat in range(4):
                if not retired.get('v4-panel'):
                    lineups.append(dict(seed=seed,seat=seat,kind='v4-panel',agents=[agent,V4,V4,V4]))
                if not retired.get('il-panel'):
                    lineups.append(dict(seed=seed,seat=seat,kind='il-panel',agents=[agent,agent,IL,IL]))
    used={a for row in lineups for a in row['agents']}
    origin='IL zero' if baseline==IL else 'g1290 zero'
    return dict(format='plackett-luce-slot/1.0.0',generation=generation,candidate=agent,
        agents={a:agents[a] for a in sorted(used)},lineups=lineups,config=copy.deepcopy(c),
        estimated_theta=estimate_theta,estimate_scope=f'Latest rated checkpoint, or {origin} before the first slot',
        nearest=nearest,startup_reference_fallback=bool(coverage['startup_fallback_seats']) if coverage else not nearest,implementation=implementation_id(),
        **(dict(baseline=baseline) if baseline!=IL else {}),
        **({'coverage':coverage} if coverage is not None else {}),
        execution=copy.deepcopy(config['execution']),host=config['host'],partition='validation')


def jobs_for(spec,directory):
    from .execution import neural_spec
    jobs=[];spec_digest=digest(spec)
    for i,row in enumerate(spec['lineups']):
        policies=[]
        for agent in row['agents']:
            ref=spec['agents'][agent]
            policy=(neural_spec(ref['checkpoint']['model_id'],0.,'neutral',temperature=ref.get('temperature',1.)) if ref['kind']=='model' else
                    copy.deepcopy(ref['policy']))
            if ref['kind']=='v4' and policy.get('search_runtime'):
                policy['frozen_rating']=True
            policies.append(policy)
        provenance=dict(producer='plackett-luce-rating/1.0.0',purpose='evaluation',kind=row['kind'],
            seed=row['seed'],sampling_seed=row['seed']*7+row['seat'],rotation=row['seat'],spec=spec_digest)
        jobs.append(dict(index=i,seed=row['seed'],rotation=row['seat'],sampling_seed=provenance['sampling_seed'],
            policies=policies,path=str(directory/f'game-{i:06d}.jsonl.gz'),provenance=provenance))
    return jobs


def game_record(game,row,spec,*,spec_digest=None):
    targets=terminal_targets(game['result']);rng=random.Random(digest(dict(
        contract=spec['config']['contract'],seed=spec['config']['seed'],slot=spec['generation'],
        setup=game['setup_group'],seat=row['seat'],kind=row['kind'])))
    order=[]
    for rank in sorted(set(targets['placement'])):
        tied=[s for s in range(4) if targets['placement'][s]==rank];rng.shuffle(tied);order.extend(tied)
    agents=[row['agents'][(s-row['seat'])%4] for s in range(4)]
    return dict(game_id=game['game_id'],setup_id=game['setup_group'],setup_seed=row['seed'],slot=spec['generation'],
        candidate_seat=row['seat'],kind=row['kind'],agents=agents,order=order,
        official_placement=targets['placement'],vp=targets['vp'],win_share=targets['win_share'],
        spec_digest=digest(spec) if spec_digest is None else spec_digest)


def collect_slot(root,directory,spec,config,device,mono,inference_devices,*,context_sink=None,telemetry=None):
    from .inference import InferenceService
    from .execution import ActorPool
    from .ordinary import register_opponent
    from .replay import read_shards
    jobs=jobs_for(spec,directory);rows=[];started=time.perf_counter()
    metrics=telemetry if telemetry is not None else {}
    from .collector_runtime import effective_execution,native_inference
    execution=effective_execution(config['execution']);block=native_inference();cpu=None
    with InferenceService(execution,device,inference_devices=inference_devices) as service:
        for ref in spec['agents'].values():
            if ref['kind']=='model':
                e=ref['checkpoint'];path=project_path(root,e['path'])
                require(sha(path)==e['sha256'],'Rated checkpoint changed')
                register_opponent(root,service,e,path,lane='rating')
        metrics['model_registration_seconds']=time.perf_counter()-started
        if block is not None and block['rating']=='cpu-ort':
            from brass_ai.rust_backend.lab_cpu_runtime import rating_settings
            cpu=rating_settings(root,block,service,[r['checkpoint']['model_id'] for r in spec['agents'].values() if r['kind']=='model'])
            metrics['cpu_inference']=dict(contract=cpu['contract'],models=len(cpu['bundles']),exported_bundles=cpu['exported_bundles'],
                workers=execution['processes']*execution['hosts_per_process'])
        # Context extraction consumes complete games in the parent process. Its
        # existing serial path stays available; ordinary PL needs outcomes only.
        workers=min(config.get('audit_workers',1),execution['cpu_budget']-execution['cpu_reserve'])
        parallel=workers>1 and context_sink is None
        if parallel:
            from .ingress import reader_pool
            from .rating_ingress import RatingIngress
            began=time.perf_counter()
            with reader_pool(workers,admission=service.cpu) as readers:
                ingress=RatingIngress(readers,jobs,spec)
                with ActorPool(root,config['host'],service,execution,mono=mono,cpu_inference=cpu) as actors:
                    records=actors.collect(jobs,on_records=ingress.submit)
                metrics['games_seconds']=time.perf_counter()-began
                rows,metrics['replay_validation']=ingress.finish(records)
                joined=time.perf_counter()
            metrics['reader_shutdown_seconds']=time.perf_counter()-joined
        else:
            began=time.perf_counter()
            with ActorPool(root,config['host'],service,execution,mono=mono,cpu_inference=cpu) as actors:
                records=actors.collect(jobs)
            metrics['games_seconds']=time.perf_counter()-began
        require(len(records)==len(jobs) and {r['job'] for r in records}==set(range(len(jobs))),
                'Incomplete rating slot')
        loaded={};began=time.perf_counter()
        for record in ([] if parallel else records):
            job=jobs[record['job']];path=str(record['path'])
            binding=(record['sha256'],record.get('features'))
            if path not in loaded:
                games=read_shards([path],partition='validation',receipts={path:binding[1]},_expected_hashes={path:binding[0]})
                loaded[path]=(binding,{g['game_id']:g for g in games})
            saved,games=loaded[path]
            require(saved==binding,'Conflicting rating shard receipts')
            game=games[record['game_id']]
            expected=[job['policies'][(s-job['rotation'])%4]['policy_id'] for s in range(4)]
            require(game['opponents']==expected and game['setup_group']==digest(dict(rules='steam-brass-patch-1.1.0',setup_seed=job['seed'])),
                    'Rating game seat/setup identity differs')
            rows.append(game_record(game,spec['lineups'][record['job']],spec,spec_digest=job['provenance']['spec']))
            if context_sink is not None:context_sink(game,job,record)
        if not parallel:metrics['replay_validation']=dict(join_seconds=time.perf_counter()-began,
            scope='Serial full replay validation; context extraction when enabled')
        metrics.update(validation_workers=workers if parallel else 1,streaming_validation=parallel,
            inference=service.report())
    metrics['collection_seconds']=time.perf_counter()-started
    return rows


def panel_report(rows,candidate,health,seed,*,gates=None):
    from brass_ai.qualification import grouped_interval
    result={}
    for name in ('v4-panel','il-panel'):
        games=[r for r in rows if r['kind']==name];samples=[]
        if not games:
            trigger=(gates or {}).get('retired',{}).get(name)
            require(trigger is not None,'Missing active rating panel')
            result[name]=dict(games=0,setups=0,learner_win_share=None,win_share_setup_bootstrap_95=None,
                vp_per_learner_seat=None,qualified=None,status='retired',trigger=copy.deepcopy(trigger))
            continue
        for game in games:
            seats=[s for s,a in enumerate(game['agents']) if a==candidate]
            samples.append(dict(seed=game['setup_seed'],win=sum(game['win_share'][s] for s in seats),
                                vp=sum(game['vp'][s] for s in seats)/len(seats)))
        result[name]=dict(games=len(games),setups=len({r['setup_id'] for r in games}),
            learner_win_share=sum(r['win'] for r in samples)/len(samples),
            win_share_setup_bootstrap_95=grouped_interval(samples,'win',seed=seed),
            vp_per_learner_seat=sum(r['vp'] for r in samples)/len(samples),qualified=None)
    return dict(candidate=candidate,panels=result,all_learner_health=copy.deepcopy(health),
                qualified=None,reason='Deployment requires human review; no invented panel pass thresholds')


BOOTSTRAP_SWITCH='BRASS_RATING_BOOTSTRAP'
REPLAY_CHECK_SWITCH='BRASS_RATING_REPLAY_CHECKS'


def _switch(name):
    import os
    value=os.environ.get(name,'0')
    require(value in ('0','1'),name+' must be 0 or 1')
    return value=='1'


def rating_bootstrap():
    """g5466: the rating slots' 200 setup-bootstrap refits (43 s of a 102 s slot at g5450) are off;
    BRASS_RATING_BOOTSTRAP=1 restores them and their intervals."""
    return _switch(BOOTSTRAP_SWITCH)


def rating_replay_checks():
    """g5466: rating replays are read for their outcomes only (game identity, seats, setup, result), not
    replay-validated in full; BRASS_RATING_REPLAY_CHECKS=1 restores the full replay checks."""
    return _switch(REPLAY_CHECK_SWITCH)


def alerts(report,state,panels,previous_panels):
    checkpoints=[a for a in report['ratings'] if a not in (IL,V4,SEED)]
    # g6190: the candidate is this run's latest; checkpoints imported from a restart's source run are opponents only.
    latest=max((a for a in checkpoints if not imported(a)),key=lambda a:state['agents'][a]['checkpoint']['generation'])
    best=max(checkpoints,key=lambda a:report['ratings'][a]['points'])
    current=report['ratings'][latest];best_rating=report['ratings'][best]['points']
    series=[p['panels']['v4-panel']['learner_win_share'] for p in previous_panels+[panels]
        if p['panels']['v4-panel']['learner_win_share'] is not None]
    slipping=panels['panels']['v4-panel']['learner_win_share'] is not None and len(series)>=3 and series[-3]>series[-2]>series[-1]
    # g5466: without bootstrap intervals the regression alert reads the point estimate, and there is no lower bound.
    upper=current['points_ci95'][1] if current['points_ci95'] is not None else current['points']
    return dict(regression=bool(upper<best_rating-50),candidate=latest,best=best,
        regression_threshold_points=50,v4_watch=slipping,v4_recent_win_shares=series[-3:],
        v4_watch_action='Review three-slot decline; no automatic increase or rollback of the ordinary v4 share',
        highest_lower_bound=(max(checkpoints,key=lambda a:report['ratings'][a]['points_ci95'][0])
                             if current['points_ci95'] is not None else None),
        deployment_choice=None,deployment_status='Pending separate panel review; no automatic publication')


def plot_report(path,report,agents,run=None,state=None):
    # Keep automatic slots, offline refits and manual redraws on one renderer.
    from .rating_plot import render_progress
    render_progress(report,path,agents=agents,run=run,state=state,persist_vp=state is not None)


def schedule(root,run,state,config,*,device='cpu',mono=None,inference_devices=None):
    rating=validate_state(root,state['ratings'],config['rating']);c=config['rating']
    if not c['enabled']:return None
    # g6670: only the latest 64 rated history checkpoints (80 from g9680) are kept and used; the first trim is this pass.
    from .training_revision_g6670 import rating_window
    window=rating_window(config)
    if window is not None and retire_checkpoints(rating,window['checkpoints']):
        write_json(run/'state.json',state)
    from .rating_coverage import seed_reference
    baseline=seed_reference(root,state,config)
    if baseline is not None and SEED not in rating['agents']:
        rating['agents'][SEED]=baseline
        write_json(run/'state.json',state)
    from . import context_evaluation as contexts
    contexts.prepare(root,run,state,config)
    from . import panel_gates
    gates=panel_gates.prepare(root,state,config)
    if gates is not None and rating.get('panel_gates')!=gates:
        rating['panel_gates']=gates
        write_json(run/'state.json',state)
    from .rating_coverage import prepare as prepare_coverage
    coverage=prepare_coverage(root,state,config)
    if coverage is not None and rating.get('coverage')!=coverage:
        rating['coverage']=coverage
        write_json(run/'state.json',state)
    completed={s['generation'] for s in archived_history(root,rating)['slots']+rating['slots']}
    available={e['generation']:e for e in state['history']}
    last_report=None
    from .rating_cadence import due
    for generation in range(c['every_iterations'],state['iteration']+1,c['every_iterations']):
        if generation in completed or not due(config,generation):continue
        require(generation in available,'Missing checkpoint for uncommitted rating slot '+str(generation))
        began=time.perf_counter();entry=available[generation];timing={}
        from .resume import evidence_directory
        directory=evidence_directory(root,run,state,run/'ratings'/'slots'/f'generation-{generation:06d}')
        from .retention import slim_checkpoint
        retained=state['population']+[a['checkpoint'] for a in rating['agents'].values() if a['kind']=='model']
        previous=next((m for m in retained if m['model_id']==entry['model_id'] and m.get('weights_only')),None)
        entry=slim_checkpoint(root,run,entry,previous,
            **(dict(preserve_auxiliary=True) if 'local_scoring_auxiliary' in config else {}))
        anchor=(state.get('policy_anchor',{}).get('active') or {}).get('agent')
        spec=slot_spec(root,run,rating,entry,config,anchor_agent=anchor);write_once(directory/'spec.json',spec)
        contexts.seal(root,run,state,config,spec,directory/'spec.json')
        records_path=directory/'games.jsonl'
        manifest_path=directory/'games-manifest.json'
        timing['preparation_seconds']=time.perf_counter()-began
        phase=time.perf_counter()
        if records_path.exists() and manifest_path.exists():
            manifest=read(manifest_path)
            require(manifest==dict(spec_digest=digest(spec),records=receipt(root,records_path)),
                    'Uncommitted rating game receipt differs')
            rows=[json.loads(line) for line in records_path.read_text(encoding='utf-8').splitlines()]
            expected={(r['kind'],r['seed'],r['seat']) for r in spec['lineups']}
            require(len(rows)==len(expected) and {(r['kind'],r['setup_seed'],r['candidate_seat']) for r in rows}==expected
                    and all(r['slot']==generation and r['spec_digest']==digest(spec) for r in rows),'Incomplete cached rating games')
            timing['cached_games']=True
        else:
            sink=contexts.neutral_sink(root,run,state,spec)
            collection={}
            try:
                rows=collect_slot(root,directory,spec,config,device,mono,inference_devices,
                    telemetry=collection,
                    **(dict(context_sink=sink) if sink is not None else {}))
            finally:
                if sink is not None:sink.finish()
            append_games(records_path,rows)
            write_once(manifest_path,dict(spec_digest=digest(spec),records=receipt(root,records_path)))
            timing.update(cached_games=False,collection=collection)
        timing['games_and_validation_seconds']=time.perf_counter()-phase
        phase=time.perf_counter()
        working=copy.deepcopy(rating);working['agents'][spec['candidate']]=spec['agents'][spec['candidate']]
        # Only the main games (128; 192 from g9680) enter PL; diagnostic panels stay separate.
        main_games=sum(row['kind']=='rating' for row in spec['lineups'])
        all_rows=read_games(root,rating)+rows
        timing['history_read_seconds']=time.perf_counter()-phase
        compute=config.get('rating_compute')
        rated=[r for r in all_rows if r['kind']=='rating'];fit_agents=working['agents']
        retired='retired_agents' in working
        if window is None and retired:
            # g6670 cleanup of a parent run: every game still fitted, its retired agents included by name.
            fit_agents=sorted(known_agents(working))
        if window is not None:
            # g6670: the latest 40,960 rated games (61,440 from g9680); every agent in them (kept or retired) and the references.
            rated=latest_games(rated,window['games'])
            fit_agents=sorted({a for r in rated for a in r['agents']}|{IL,V4,spec.get('baseline',IL)})
            known=known_agents(working)
            require(all(a in known for a in fit_agents),'A fitted PL agent is neither kept nor retired')
            timing['fit_window']=dict(games=len(rated),first_slot=rated[0]['slot'],agents=len(fit_agents),
                                      kept_checkpoints=len(working['agents']))
        fitted,samples=estimate(rated,fit_agents,c,
            telemetry=timing,baseline=spec.get('baseline',IL),bootstrap=rating_bootstrap(),
            **(dict(compute=compute) if compute is not None else {}))
        shown=dict(working,agents=known_agents(working)) if window is not None or retired else working
        phase=time.perf_counter()
        recent=state.get('recent_training',[])
        health=next((r['il_kl_limit']['health'] for r in reversed(recent) if r.get('il_kl_limit') and r['iteration']+1==generation),None)
        panels=panel_report(rows,spec['candidate'],health,c['seed'],gates=rating.get('panel_gates'));write_once(directory/'panels.json',panels)
        previous_panels=panel_history(root,rating)
        fitted.update(generation=generation,candidate=spec['candidate'],alerts=alerts(fitted,shown,panels,previous_panels),
            protocol=dict(main_games=main_games,panel_games=sum(p['games'] for p in panels['panels'].values()),search=False,exploration=0.,focus='neutral'),
            spec=receipt(root,directory/'spec.json'),records=receipt(root,records_path),panels=receipt(root,directory/'panels.json'))
        if 'coverage' in spec:fitted['coverage']=copy.deepcopy(spec['coverage'])
        # Deterministic report bytes make an interrupted commit idempotent.
        write_once(directory/'report.json',fitted)
        samples_path=directory/'bootstrap.npz'
        if samples_path.exists():
            with np.load(samples_path,allow_pickle=False) as old:
                require(np.array_equal(old['theta'],samples) and old['agents'].tolist()==list(fitted['ratings']),
                        'Uncommitted rating bootstrap differs')
        else:
            temporary=samples_path.with_suffix('.tmp')
            with temporary.open('wb') as handle:np.savez(handle,theta=samples,agents=np.asarray(list(fitted['ratings'])))
            temporary.replace(samples_path)
        timing['report_publish_seconds']=time.perf_counter()-phase
        phase=time.perf_counter()
        plot_report(directory/'progress.svg',fitted,shown['agents'],run,state)
        timing['plot_seconds']=time.perf_counter()-phase
        phase=time.perf_counter()
        slot=dict(generation=generation,records=receipt(root,records_path),report=receipt(root,directory/'report.json'),
                  spec=receipt(root,directory/'spec.json'),panels=receipt(root,directory/'panels.json'),
                  bootstrap=receipt(root,samples_path))
        working['slots'].append(slot);working['latest_report']=slot['report'];rating=working;state['ratings']=rating
        if window is not None:retire_checkpoints(rating,window['checkpoints'])  # g6670: the new candidate is kept
        gates=panel_gates.prepare(root,state,config)
        if gates is not None:rating['panel_gates']=gates
        coverage=prepare_coverage(root,state,config)
        if coverage is not None:rating['coverage']=coverage
        write_json(run/'state.json',state)
        timing['state_commit_seconds']=time.perf_counter()-phase
        timing['slot_seconds']=time.perf_counter()-began
        # Timing is nondeterministic operational metadata, never a PL evidence
        # receipt. A cached retry may refresh it without changing fitted bytes.
        write_json(directory/'timing-report.json',dict(generation=generation,spec_digest=digest(spec),
            timing=timing,scope='Operational wall timings; not rating or qualification evidence'))
        units='PL points vs g1290' if spec.get('baseline')==SEED else 'PL points'
        print(f'Rating generation {generation}: {main_games} main +{sum(p["games"] for p in panels["panels"].values())} panel games; '
              f'{fitted["ratings"][spec["candidate"]]["points"]:.1f} {units}; '
              f'{fitted["bootstrap_refits"]} bootstrap refits; {timing["slot_seconds"]:.1f}s '
              f'(games+validate={timing["games_and_validation_seconds"]:.1f}s '
              f'fit={timing["full_fit_seconds"]:.1f}s bootstrap={timing["bootstrap_seconds"]:.1f}s)',flush=True)
        last_report=fitted
    contexts.run_pending(root,run,state,config,device=device,mono=mono,inference_devices=inference_devices)
    if config.get('retention',{}).get('enabled',True):compact_history(root,run,state)
    return last_report
