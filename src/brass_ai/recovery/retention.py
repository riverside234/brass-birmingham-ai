"""Owned-run retention with dependency pins, quarantine, and exact restore.

Only known generated artifacts are eligible. Dataset sources, active populations,
unfinished jobs and formal evaluation evidence are dependencies, not garbage.
"""
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path, PureWindowsPath
import socket
import stat
import time
import uuid

import torch

from brass_ai.bank import read,sha
from brass_ai.learning.contracts import project_path,require
from brass_ai.step5.league import write_json
from .config import RETENTION,POPULATION

# Journal a bounded group of file intents before touching any of its bytes.
# Crash recovery checks each path/hash independently, as with one-file receipts.
JOURNAL_BATCH=512
# g7536: a size-verified (automatic zero-hour) cleanup hashes nothing per batch, so its batches only bound how many
# journal rewrites (each the whole manifest, about 2 MB for 6.4k files) the move and the purge make.
SIZE_JOURNAL_BATCH=8192
AUTO_EVERY_ITERATIONS=5
# g7536: the trainer's cleanup reads only its own run (scope 'run'); what other runs and experiments pin inside it
# is read once per trainer process, at its first scheduled cleanup (scope 'outside'), into this receipt.
OUTSIDE_PINS='outside-pins.json'
OUTSIDE_CONTRACT='retention-outside-pins/1.0.0'
SCOPES=('all','run','outside')
# A JSON file whose text has none of these cannot name a file the scan pins or follows.
_PATH_ENDS=tuple(suffix.encode()+b'"' for suffix in ('.pt','.jsonl.gz','.jsonl','.npz','.json','.svg'))


def link(path):
    path=Path(path)
    try:info=path.lstat()
    except FileNotFoundError:return False
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info,'st_file_attributes',0)&0x400)


def owned(root,run):
    root=Path(root).resolve();base=root/'artifacts';original=Path(run) if Path(run).is_absolute() else root/run
    require(not any(link(p) for p in [original,*original.parents] if p.is_relative_to(base)),'Linked run root')
    run=project_path(root,run)
    require(run.is_relative_to(base) and run!=base,'Retention requires a specific owned artifacts run')
    require(not any(p.is_symlink() for p in [run,*run.parents] if p.is_relative_to(base)), 'Symlink run root')
    return root,run


def safe(run,path):
    original=Path(path)
    require(not link(original),'Linked retention target')
    resolved=original.resolve()
    require(resolved.is_relative_to(run) and resolved!=run,'Retention target escapes owned run')
    for parent in original.parents:
        if parent==run: break
        require(not link(parent),'Linked retention parent')
    return resolved


def active(run,allow_owner=False):
    file=Path(run)/'.active-run.json'
    if not file.exists(): return False
    data=read(file)
    if allow_owner and data['pid']==os.getpid() and data['host']==socket.gethostname(): return False
    if data['host']!=socket.gethostname(): return True
    if os.name=='nt':
        import ctypes
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.OpenProcess.restype=ctypes.c_void_p
        handle=kernel.OpenProcess(0x1000,False,data['pid'])
        if not handle: return ctypes.get_last_error()==5
        try:
            status=ctypes.c_ulong();return not kernel.GetExitCodeProcess(ctypes.c_void_p(handle),ctypes.byref(status)) or status.value==259
        finally: kernel.CloseHandle(ctypes.c_void_p(handle))
    try: os.kill(data['pid'],0);return True
    except ProcessLookupError: return False
    except PermissionError: return True


@contextmanager
def _run_guard(run):
    """Serialize marker replacement, including the stale-marker recovery gap.

    Keep the guard inode stable outside the run; unlinking a locked guard would
    let another contender lock a different inode. The OS releases it on crash.
    """
    from brass_ai.learning.contracts import digest
    directory=run.parent/'.run-locks'
    require(not link(directory),'Linked run guard directory')
    directory.mkdir(exist_ok=True)
    path=directory/(digest(os.path.normcase(str(run)))+'.lock')
    require(not link(path),'Linked run guard')
    with path.open('a+b') as handle:
        handle.seek(0)
        try:
            if os.name=='nt':
                import msvcrt
                msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError('Run is active in another process') from error
        try:yield
        finally:
            handle.seek(0)
            if os.name=='nt':msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
            else:fcntl.flock(handle.fileno(),fcntl.LOCK_UN)


@contextmanager
def run_lock(run):
    run=Path(run).resolve();run.mkdir(parents=True,exist_ok=True);path=run/'.active-run.json'
    with _run_guard(run):
        require(not active(run),'Run is active in another process')
        if path.exists(): path.unlink()
        token=uuid.uuid4().hex
        with path.open('x',encoding='utf-8') as f: json.dump(dict(pid=os.getpid(),host=socket.gethostname(),token=token),f)
        try: yield
        finally:
            if path.exists() and read(path).get('token')==token: path.unlink()


def strings(value):
    if isinstance(value,str): yield value
    elif isinstance(value,dict):
        for v in value.values(): yield from strings(v)
    elif isinstance(value,list):
        for v in value: yield from strings(v)


def controls(artifacts):
    # Dependency runtimes have tens of thousands of files and contain no run
    # controls. Avoid walking them at every training commit.
    result={k:[] for k in ('state.json','spec.json','pins.json')}
    excluded={'.retention-trash','patch-tools','node_modules','__pycache__','.git',
              'r2-pythondeps','r4-deps','r4-pythondeps','r0-pythonlibs','r0-validation-deps'}
    pending=[str(artifacts)]
    while pending:
        parent=pending.pop()
        # DirEntry reuses metadata from directory enumeration. Path.lstat for
        # every subdirectory added thousands of redundant Windows system calls.
        try:entries=os.scandir(parent)
        except FileNotFoundError:continue  # another owned run retired an empty directory
        with entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    if entry.name in excluded:continue
                    if os.name=='nt' and getattr(entry.stat(follow_symlinks=False),'st_file_attributes',0)&0x400:continue
                    pending.append(entry.path)
                elif entry.name in result:result[entry.name].append(Path(entry.path))
    return result


def feature_sidecars(path):
    """All admitted generations accompany the same authoritative raw replay."""
    return tuple(Path(str(path)+'.features'+version+'.'+ext)
        for version in ('','-v2','-v3','-v4') for ext in ('npz','json'))


def references(root,run,*,scope='all'):
    """Pins inside `run` from the control files of `scope` (g7536):

    - 'all': every control file under artifacts/ (every run's state.json, unfinished or formal specs, pins) and the
      dataset and model manifests, as before;
    - 'run': the control files inside the run, plus what other runs and experiments pinned inside it when this
      trainer process recorded them (the 'outside' receipt, .retention/outside-pins.json);
    - 'outside': the control files outside the run and the dataset and model manifests only.

    Each follows every manifest its control files name, wherever it is, so 'run' and 'outside' together pin what
    'all' pins. The trainer's own scheduled cleanup uses 'run': it no longer reads the other runs' state files and
    what they name (their rating archives among them) at every pass.
    """
    require(scope in SCOPES,'Unknown retention reference scope')
    # Other owned runs can retire their control directories after enumeration.
    # Rebuild the complete graph on that race instead of silently dropping an
    # unread dependency or aborting training after an otherwise valid commit.
    # Persistent missing inputs still fail closed; never delete from a partial
    # graph and never reuse an earlier pass's pins.
    for attempt in range(3):
        try:return _references(root,run,scope)
        except FileNotFoundError:
            if attempt==2:raise


def outside_pins_path(run):
    return Path(run)/'.retention'/OUTSIDE_PINS


# g7536: the runs whose outside pins this process has recorded (run -> summary of the record).
_recorded={}


def record_outside_pins(root,run):
    """g7536: once per trainer process, what other runs, experiments and dataset or model manifests pin inside this
    run (at its first scheduled cleanup, so a short run that never cleans up does not read them).

    The trainer's scheduled cleanups then read only their own run and this receipt. A run or experiment that starts
    using a file of this run while it trains is seen at the next trainer start; until then it should copy the file,
    or put a pins.json naming it inside this run (pins.json files inside the run are read at every cleanup).
    """
    root,run=owned(root,run);began=time.perf_counter()
    pins=references(root,run,scope='outside')
    path=safe(run,outside_pins_path(run))
    write_json(path,dict(format=OUTSIDE_CONTRACT,created=time.time(),pid=os.getpid(),
        pins={p.relative_to(run).as_posix():reason for p,reason in sorted(pins.items())},
        scope='Files inside this run pinned by control files outside it, read once per trainer process'),compact=True)
    _recorded[run]=dict(pins=len(pins),seconds=time.perf_counter()-began,receipt=path.relative_to(root).as_posix())
    return _recorded[run]


def _outside_pins(run):
    path=safe(run,outside_pins_path(run))
    data=read(path)
    require(data.get('format')==OUTSIDE_CONTRACT and type(data.get('pins')) is dict
            and data.get('pid')==os.getpid(),'Outside pins were not recorded by this trainer process')
    return {safe(run,run/relative):'outside: '+reason for relative,reason in data['pins'].items()}


def _scoped(scope):
    return {} if scope=='all' else dict(scope=scope)


def automatic_scope(run):
    """'run' once this process recorded the run's outside pins, else 'all' (g7536)."""
    return 'run' if Path(run) in _recorded else 'all'


def _read_manifest(source):
    """A referenced manifest's data, or None if its text names no file the scan pins or follows (g7536: the run's
    rating archive is a 60 MB JSON of game outcomes, parsed and walked at every cleanup for nothing)."""
    data=Path(source).read_bytes()
    if not any(end in data for end in _PATH_ENDS):
        # Still refuse a truncated file, as parsing it would.
        text=data.removeprefix(b'\xef\xbb\xbf').strip()
        require(text[:1] in (b'{',b'[') and text[-1:]==(b'}' if text[:1]==b'{' else b']'),
                'Unreadable retention manifest: '+str(source))
        return None
    return json.loads(data.decode('utf-8-sig'))


def _under(path,base):
    """pathlib's is_relative_to for absolute paths, as a string-prefix test (case-insensitive on Windows)."""
    path,base=(os.path.normcase(str(path)),os.path.normcase(str(base)))
    return path==base or path.startswith(base.rstrip(os.sep)+os.sep)


def _references(root,run,scope='all'):
    """Small control files only. Historical reports do not pin every old replay."""
    from brass_ai.learning.paths import PassResolver
    pins={};control=[];quarantined={};opaque=set()
    # Repeated manifests often name the same paths. Resolve once in this read
    # pass; never cache across cleanup passes or bypass safe() before deletion.
    # g5466: one PassResolver per pass checks the root, its relocation metadata and each directory once (the same
    # paths and refusals as project_path; the scan spent most of its 28 s re-checking shared parents).
    resolved_paths={};resolver=PassResolver(root)
    def resolve(path,base=None):
        # Absolute (including relocated Windows) references ignore a local base.
        # Reuse their checked resolution for both schema interpretations.
        key=(path,None if Path(path).is_absolute() or PureWindowsPath(path).is_absolute() else base)
        if key not in resolved_paths:resolved_paths[key]=resolver.resolve(path,base=base)
        return resolved_paths[key]
    for receipt in (run/'.retention').glob('cleanup-*.json'):
        for entry in read(receipt)['entries']:
            if entry['path'].endswith('.json') and entry.get('quarantine') and not (entry.get('deleted') or entry.get('restored')):
                original=safe(run,run/entry['path']);stored=safe(run,run/entry['quarantine'])
                if not original.exists() and stored.is_file():
                    require(matches(stored,entry),'Quarantined manifest changed')
                    quarantined[original]=stored
    if scope!='run':
        for directory in (root/'training/datasets',root/'training/models'):
            if directory.exists(): control.extend((p,read(p),'dataset or model manifest') for p in directory.rglob('*.json'))
    artifacts=root/'artifacts'
    # g7536: the run's own control files, or every other one (references()).
    inventory=controls(run) if scope=='run' else controls(artifacts)
    if scope=='outside':inventory={k:[p for p in v if not _under(p,run)] for k,v in inventory.items()}
    for p in inventory['state.json']:
        if '.retention-trash' in p.parts: continue
        d=read(p)
        if d.get('format') in ('step5-recovery-league/2.1.0','step5-recovery-league/2.2.0'):
            transfer=d.get('machine_transfer')
            if transfer is not None:
                # Retain exact reset evidence, without recursively treating the
                # archived whole state as a pin for every historical replay/model.
                for key in ('instruction','original_state'):
                    item=transfer[key];path=resolve(item['path'])
                    require(path.is_relative_to(p.parent) and path.is_file() and sha(path)==item['sha256'],
                        'Machine-transfer retention evidence changed')
                    if _under(path,run):pins[path]='machine-transfer evidence'
                    opaque.add(path)
            selected={k:d.get(k) for k in ('resume','population','origin','evaluation_anchor','pins','champion','champion_mix')}
            selected['il_kl_probe']=d.get('il_kl_limit',{}).get('probe')
            anchor=d.get('policy_anchor') or {}
            selected['policy_anchor']=anchor.get('active')
            selected['quality_members']=d.get('quality_pool',{}).get('members')
            distinct=d.get('quality_pool',{}).get('distinctness') or {}  # g6370: the probe's draws and pending draws
            selected['quality_distinctness']=dict(probe=distinct.get('probe'),pending=distinct.get('pending'))
            selected['ratings']=d.get('ratings')
            selected['temperature_ratings']=d.get('temperature_ratings')
            selected['context_evaluation']=d.get('context_evaluation',{}).get('pending')
            selected['accepted_gate']=d.get('champion_gate',{}).get('accepted_gate')
            selected['teacher_phase']=d.get('teacher_phase')
            selected['native_backend']=d.get('native_backend')
            cfg=d.get('signature',{}).get('config',{})
            selected['datasets']=[cfg.get('rehearsal_manifest'),cfg.get('imitation',{}).get('manifest')]
        elif 'best' in d and 'last' in d: selected={k:d.get(k) for k in ('best','last','signature')}
        else: selected=d
        control.append((p,selected,'active state'))
    for p in inventory['spec.json']:
        if '.retention-trash' in p.parts: continue
        report=p.parent/'report.json';d=read(p)
        if (d.get('contract')=='domino-context-evaluation/1.0.0' and
                p.parent.parent.name=='contexts' and p.parent.parent.parent.name=='ratings'):
            # Pending state above owns these dependencies. Failed diagnostic
            # specs intentionally have no report and must not pin weights forever.
            continue
        unfinished=not report.exists()
        cfg=d.get('config',{})
        formal=(cfg.get('panel')=='full' and cfg.get('setups',0)>=30) or (
            str(d.get('format','')).startswith('searchlab-paired') and cfg.get('workers')==1 and cfg.get('setups',0)>=30)
        if unfinished or formal: control.append((p,d,'unfinished or formal experiment'))
        if formal and report.exists(): control.append((report,read(report),'formal evidence'))
    for p in inventory['pins.json']:
        if '.retention-trash' not in p.parts: control.append((p,read(p),'explicit pin'))
    visited=set(opaque)
    for p,data,reason in control:
        visited.add(resolve(p))
        for value in dict.fromkeys(strings(data)):
            if not value.endswith(('.pt','.jsonl.gz','.jsonl','.npz','.json','.svg')): continue
            for resolved in dict.fromkeys((resolve(value),resolve(value,base=p.parent))):
                # Remember dependencies even while their original path is in
                # quarantine, so a new pin can rescue it before permanent purge.
                if _under(resolved,run): pins[resolved]=reason+' '+str(p.relative_to(root))
                if resolved.suffix=='.json' and resolved not in visited and _under(resolved,root):
                    source=resolved if resolved.is_file() else quarantined.get(resolved)
                    if source is not None:
                        visited.add(resolved);data=_read_manifest(source)
                        if data is not None:control.append((resolved,data,'referenced manifest'))
    # Derived caches travel with their authoritative dataset/evidence source.
    for path,reason in list(pins.items()):
        if str(path).endswith('.jsonl.gz'):
            for derived in feature_sidecars(path):
                pins[resolve(derived)]=reason
    if scope=='run':
        for path,reason in _outside_pins(run).items():pins.setdefault(path,reason)
    return pins


def population_entries(history,config=POPULATION):
    from .population import retain
    return retain(history,config)


def _same_payload(left,right):
    if type(left) is not type(right):return False
    if isinstance(left,torch.Tensor):
        return left.dtype==right.dtype and left.shape==right.shape and torch.equal(left,right)
    if isinstance(left,dict):
        return left.keys()==right.keys() and all(_same_payload(left[k],right[k]) for k in left)
    if isinstance(left,(list,tuple)):
        return len(left)==len(right) and all(_same_payload(a,b) for a,b in zip(left,right))
    return left==right


def slim_checkpoint(root,run,entry,existing=None,*,preserve_auxiliary=False):
    path=project_path(root,entry['path'])
    if existing is not None:
        cached_path=safe(run,project_path(root,existing['path']))
        require(existing['model_id']==entry['model_id'] and cached_path.parent==run/'population'
            and cached_path.is_file(),'Population cache receipt changed')
        if path==cached_path:
            # g3658: a member already in its population file keeps its receipt without two serial hashes of
            # the file at every commit (24 members, 48 reads). Pool planning hashes every member, in parallel,
            # before each collection (ordinary.verify_pool_checkpoints), so a changed file still stops the run.
            require(entry['sha256']==existing['sha256'],'Population cache receipt changed')
            return dict(existing)
        require(sha(cached_path)==existing['sha256'],'Population cache receipt changed')
    require(sha(path)==entry['sha256'],'Population checkpoint changed')
    if existing is not None:
        if not preserve_auxiliary and 'auxiliary_heads' not in entry and 'auxiliary_heads' not in existing:
            return dict(entry,path=existing['path'],sha256=existing['sha256'],weights_only=True)
    elif path.parent==run/'population' and entry.get('weights_only'):
        return dict(entry)
    raw=torch.load(path,map_location='cpu',weights_only=True);raw['optimizer']=None
    require(raw['model_id']==entry['model_id'],'Population main-model association differs')
    # The main state_dict already contains win/rank/final-VP/utility heads.
    # Keep the complete companion bundle (weights, identity and maturity).
    # Its own Adam metadata is small and retaining it avoids inventing a second
    # incompatible companion serialization format. This is not a resume file.
    companion=raw.get('training',{}).get('local_scoring_auxiliary')
    auxiliary={}
    if companion is not None:
        from .local_scoring_auxiliary import bundle_id,head_identity
        require(companion['identity']==bundle_id({k:v for k,v in companion.items() if k!='identity'})
            and companion['head_sha256']==head_identity(companion.get('contract')),'Population companion integrity differs')
        auxiliary=dict(auxiliary_heads=dict(contract='saved-companion-heads/1.0.0',
            identity=companion['identity'],generation=companion['generation'],model_id=raw['model_id'],
            head_sha256=companion['head_sha256']))
    # Main weights can be identical while companion fitting changes the heads.
    suffix='-aux-'+companion['identity'][:16] if companion else ''
    destination=run/'population'/('weights-'+entry['model_id']+suffix+'.pt')
    raw['training']={k:v for k,v in raw.get('training',{}).items()
        if k not in ('evidence','imitation','actor_value_phases')}
    if destination.exists():
        cached=torch.load(destination,map_location='cpu',weights_only=True)
        require(_same_payload(raw,cached),'Population cache content changed')
    else:
        destination.parent.mkdir(parents=True,exist_ok=True);temporary=destination.with_name(destination.name+'.tmp')
        torch.save(raw,temporary);temporary.replace(destination)
    return dict(entry,**auxiliary,path=destination.relative_to(root).as_posix(),sha256=sha(destination),weights_only=True)


def update_population(root,run,state,config=POPULATION):
    preserve_auxiliary='local_scoring_auxiliary' in state['signature']['config']
    if 'quality_pool' in state:
        from .quality_pool import reference
        from .v4_history import bot
        members=[]
        for member in state['quality_pool']['members']:
            if bot(member):members.append(member);continue
            previous=member if member.get('weights_only') else None
            frozen=slim_checkpoint(root,run,reference(member),previous,preserve_auxiliary=preserve_auxiliary)
            members.append(dict(member,**frozen))
        state['quality_pool']['members']=members
        state['population']=[reference(m) for m in members if not bot(m)]
        state['resume']=state['history'][-state['signature']['config'].get('retention',RETENTION)['resume_checkpoints']:]
        return state
    # Retired generations retain immutable metadata but are not candidates.
    committed={e['model_id']:e for e in state.get('population',[])}
    available=dict(committed)
    # A frozen champion may outlive the bounded population. Its cache receipt
    # remains authoritative if unchanged weights later re-enter the population.
    for champion in (state.get('champion'),state.get('champion_mix',{}).get('previous')):
        if champion and champion.get('weights_only'):committed.setdefault(champion['model_id'],champion)
    for e in state['history']:
        path=project_path(root,e['path'])
        if path.exists(): available[e['model_id']]=e
    # The active pool is ordered anchors + recent; reappearing full checkpoints
    # must not reorder it. Lineage order also survives a fresh recipe migration.
    order={e['model_id']:i for i,e in enumerate(state['history'])}
    selected=population_entries(sorted(available.values(),key=lambda e:order[e['model_id']]),config)
    state['population']=[slim_checkpoint(root,run,e,committed.get(e['model_id']),preserve_auxiliary=preserve_auxiliary) for e in selected]
    state['resume']=state['history'][-state['signature']['config'].get('retention',RETENTION)['resume_checkpoints']:]
    return state


def preserve_available_companions(root,run,state):
    """Upgrade references only when their own full generation still exists.

    Never overwrite immutable old slim files, synthesize missing heads, or use
    the same policy weights with a different generation's companion bundle.
    """
    from .quality_pool import REF_FIELDS
    from .v4_history import bot
    full={(e['generation'],e['model_id']):e for e in state['history']
        if not e.get('weights_only') and project_path(root,e['path']).is_file()}
    refs=list(state.get('population',[]))+[m for m in state.get('quality_pool',{}).get('members',[]) if not bot(m)]
    refs+=[a['checkpoint'] for a in state.get('ratings',{}).get('agents',{}).values()
        if a['kind']=='model' and not a.get('reference_role')]
    # Active anchor receipts are also bound inside the full checkpoint. Never
    # mutate those archived bindings here; future anchors use complete slims.
    upgraded={};inventory={}
    for ref in refs:
        key=(ref['generation'],ref['model_id'])
        if 'auxiliary_heads' not in ref and key in full:
            source=full[key]
            if key not in upgraded:upgraded[key]=slim_checkpoint(root,run,source)
            saved=upgraded[key]
            if 'auxiliary_heads' in saved:
                ref.update({k:saved[k] for k in REF_FIELDS if k in saved})
        inventory[ref['path']]=dict(generation=ref['generation'],model_id=ref['model_id'],
            status='preserved' if 'auxiliary_heads' in ref else 'legacy_no_companion_receipt',
            auxiliary_heads=ref.get('auxiliary_heads'))
    return dict(contract='saved-auxiliary-head-inventory/1.0.0',generation=state['iteration'],
        recovered=sum('auxiliary_heads' in v for v in upgraded.values()),entries=inventory,
        scope='All main state_dict heads retained. Exact companion bundles recovered only from available matching full generations; no fabricated historical weights. Old files remain immutable.')


def _key(name):
    return os.path.normcase(name)


def _listing(directory):
    """Every entry name directly in `directory`, of any kind (normcase on Windows)."""
    with os.scandir(directory) as entries:return {_key(entry.name) for entry in entries}


def _direct_child(path,prefix):
    """The file name of a project-relative path directly in the run (`prefix` is the run's path and '/'), else None."""
    if type(path) is not str or not path.startswith(prefix):return None
    name=path[len(prefix):]
    return name if name and name not in ('.','..') and '/' not in name and '\\' not in name else None


def matches(path,entry):
    """A journal entry's bytes: its sha256, or its size where an automatic zero-hour cleanup recorded only that (g3658)."""
    return sha(path)==entry['sha256'] if entry.get('sha256') is not None else Path(path).stat().st_size==entry['bytes']


def plan(root,run,config=RETENTION,*,_hash_entries=True,_observed=None,scope='all'):
    root,run=owned(root,run);require(run.exists(),'Run does not exist')
    require(not active(run,allow_owner=True),'Cannot prune an active run')
    began=time.perf_counter()
    # g7536: the scope keyword only when it is not the default, for callers that wrap references().
    pins=references(root,run,**_scoped(scope));state_path=run/'state.json';state=read(state_path) if state_path.exists() else {}
    # g3658: the caller's purge of this plan reuses these pins, and the report times the scan.
    if _observed is not None:
        _observed.update(pins=dict(pins),references_seconds=time.perf_counter()-began,reference_scope=scope)
    from .value_buffer import enabled as buffered_value
    require(not buffered_value(state.get('signature',{}).get('config',{})) or config['replay_rounds']>=2,
            'Two-iteration PPG requires at least 2 replay rounds, including manual cleanup')
    keep=set(pins);reasons=dict(pins);candidates={}
    def candidate(path,reason):
        path=safe(run,path)
        if path.is_file() and path not in keep: candidates[path]=reason
    if state.get('format') in ('step5-recovery-league/2.1.0','step5-recovery-league/2.2.0'):
        # Old full rating slots are retired only after their compact cumulative
        # outcomes/panels have been archived and committed in state.json.
        from .ratings import archived_history,archived_slot_directory,ARCHIVE_FORMAT
        archived=archived_history(root,state.get('ratings',{}))
        for slot in archived['slots']:
            directory=archived_slot_directory(run,slot)
            for name in ('spec.json','report.json','panels.json','progress.svg','progress_vp.svg','progress_teacher_vp.svg',
                         'bootstrap.npz','games.jsonl','games-manifest.json','timing-report.json'):
                candidate(directory/name,'retired strength-rating slot')
            for p in directory.glob('*.jsonl.gz*'):candidate(p,'retired strength-rating replay or features')
        # Only the active content-addressed archive stays pinned. Abandoned
        # pre-commit publications and superseded archives can be regenerated.
        for path in (run/'ratings').glob('history-*.json'):
            token=path.stem.removeprefix('history-')
            if len(token)==64 and all(c in '0123456789abcdef' for c in token) and path not in keep:
                require(read(safe(run,path)).get('format')==ARCHIVE_FORMAT,'Unknown rating archive')
                candidate(path,'superseded compact rating history')
        # Recent full actor replays are diagnostic samples, never future PPO
        # data or a fitting dependency.
        for slot in state.get('ratings',{}).get('slots',[]):
            directory=project_path(root,slot['report']['path']).parent
            for p in sorted(directory.glob('*.jsonl.gz'))[config['evaluation_samples']:]:
                candidate(p,'completed strength-rating replay')
                for derived in feature_sidecars(p):candidate(derived,'derived strength-rating features')
        for p in (run/'opponent-pool'/'probes').glob('*.npz'):
            candidate(p,'evicted or uncommitted quality-pool probabilities')
        # g6370: self-play distinctness draws and chunk probabilities the committed probe no longer uses.
        distinct=(state.get('quality_pool') or {}).get('distinctness') or {}
        chunks=(distinct.get('probe') or {}).get('chunks',[])
        used={Path(d['path']).parent.name for c in chunks for d in c['draws']}|{Path(d['path']).parent.name
            for d in distinct.get('pending',[])}|{'chunk-'+c['probe_hash'][:16] for c in chunks}
        for directory in (run/'opponent-pool'/'self-play-probe').glob('*'):
            if directory.is_dir() and directory.name not in used:
                for p in directory.rglob('*'):candidate(p,'superseded self-play distinctness probe')
        for e in state['history'][-config['resume_checkpoints']:]:
            path=project_path(root,e['path'])
            if path.is_relative_to(run): keep.add(path);reasons[path]='recent resume checkpoint'
        # g7536: the history names every generation's checkpoint (7.5k at g7536), almost all deleted long ago; one
        # listing of the run skips those directly in it that are not on disk (they could never be candidates).
        present=_listing(run);prefix=run.relative_to(root).as_posix()+'/'
        for e in state['history'][:-config['resume_checkpoints']]:
            name=_direct_child(e['path'],prefix)
            if name is not None and _key(name) not in present:continue
            if project_path(root,e['path']).is_relative_to(run): candidate(project_path(root,e['path']),'retired full checkpoint')
        for path in (run/'population').glob('*.pt'): candidate(path,'retired population weights')
        rounds=sorted((p for p in run.glob('iteration-*') if p.is_dir() and p.name[10:].isdigit() and (p/'report.json').exists()),
                      key=lambda p:int(p.name[10:]))
        if buffered_value(state.get('signature',{}).get('config',{})):
            # Pending reports must not push a committed cache's rebuild source
            # (or the prior full checkpoint's source) out of this window.
            rounds=[p for p in rounds if int(p.name[10:])<state['iteration']]
        for directory in rounds[:-config['replay_rounds']]:
            for p in directory.glob('*.jsonl.gz*'): candidate(p,'expired ordinary or unpinned teacher replay')
            for p in (directory/'native-ordinary'/'replay').glob('*.jsonl.gz*'):
                candidate(p,'expired native ordinary replay or derived receipt')
            for p in (directory/'native-ordinary'/'parts').glob('*.part.json.gz'):
                candidate(p,'unclaimed native part from an expired completed iteration')
            if int(directory.name.split('-')[-1])<state['iteration'] and str(read(directory/'report.json').get('format','')).startswith('step5-recovery-report/'):
                candidate(directory/'report.json','archived iteration report')
        # Keep two recent completed development screens per panel. Formal or
        # unfinished experiments and explicitly referenced files remain pinned.
        panels={}
        for directory in sorted((run/'evaluations').glob('*')):
            report=directory/'report.json'
            if not directory.is_dir() or not report.is_file():continue
            result=read(report)
            if result.get('format')=='four-player-champion/1.0.0':
                # Gate outcomes stay in the compact report. Completed raw games
                # never train PPO and are not kept for every promotion attempt.
                files=sorted(directory.glob('*.jsonl.gz'))
                for p in files[config['evaluation_samples']:]:
                    candidate(p,'completed champion selection game')
                    for derived in feature_sidecars(p):candidate(derived,'derived champion features')
                panels.setdefault('champion',[]).append(directory)
                continue
            if result.get('spec',{}).get('config',{}).get('panel')!='development':continue
            # A reviewed-source retry remains the same monitor/broader panel;
            # its immutable source suffix must not create an immortal group.
            panel_name=directory.name.split('-source-',1)[0].rsplit('-',1)[0]
            panels.setdefault(panel_name,[]).append(directory)
        for directories in panels.values():
            for directory in directories[:-2]:
                if any(p.is_relative_to(directory) for p in pins):continue
                for pattern in ('*.jsonl.gz*','spec.json','report.json','screen-report.json','confirmation-report.json'):
                    for p in directory.glob(pattern):candidate(p,'archived development screen')
                for p in (directory/'.retention').glob('cleanup-*.json'):
                    if settled(read(p)):candidate(p,'completed development cleanup receipt')
    elif 'best' in state and 'last' in state:
        for p in run.glob('epoch-*.pt'): candidate(p,'unused BC epoch')
    report_path=run/'report.json'
    if report_path.exists():
        report=read(report_path);spec=report.get('spec',{})
        formal=report.get('promotion_eligible',False) or spec.get('config',{}).get('panel')=='full' or (
            str(report.get('format','')).startswith('searchlab-paired') and spec.get('config',{}).get('workers')==1 and
            len(spec.get('seeds',[]))>=30)
        if not formal and any(k in str(report.get('format','')) for k in ('evaluation','searchlab-paired','searchlab-distill')):
            files=sorted(run.glob('*.jsonl.gz'))
            for p in files[config['evaluation_samples']:]:
                candidate(p,'completed development screen')
                for derived in feature_sidecars(p): candidate(derived,'derived development features')
    # Profiles are derived and not training data.
    profiles=sorted(p for p in run.rglob('*.pt.trace.json') if '.retention-trash' not in p.parts)
    for p in profiles[:-config['profile_traces']]: candidate(p,'old profiler trace')
    from .retention_digests import hash_batch
    selected=[(p,reason) for p,reason in sorted(candidates.items()) if p not in keep]
    entries=[dict(path=p.relative_to(run).as_posix(),bytes=p.stat().st_size,reason=reason) for p,reason in selected]
    if _hash_entries:
        checksums=hash_batch([p for p,_ in selected],sha)
        for entry,checksum in zip(entries,checksums,strict=True):entry['sha256']=checksum
    return dict(format='retention-plan/1.0.0',run=str(run),created=time.time(),
        generation=state.get('iteration',state.get('epoch',0)),entries=entries,
        reclaimable_bytes=sum(e['bytes'] for e in entries),
        protected=[dict(path=p.relative_to(run).as_posix(),reason=reasons.get(p,'dependency')) for p in sorted(keep) if p.exists()])


def prune(root,run,config=RETENTION,*,apply=False,defer_purge=False,automatic=False):
    """automatic (g3658): the trainer's scheduled zero-hour cleanup checks sizes, not hashes.

    With quarantine_hours 0 nothing is ever restored from quarantine, so the move and the
    purge only need to know that a file is the one the plan listed. The plan already reads
    the reference graph; its pins rescue dependencies in the purge of the same plan, which
    no longer reads the graph a second time. At g3655 the two hashes read 7.5 GB twice and
    the purge took 208 s beside the next iteration. Manual and delayed cleanups keep both.
    """
    from .retention_digests import PlanDigests,hash_batch
    # In apply mode, hash as part of the journaled move rather than reading
    # every candidate twice. Dry runs still return the complete digest plan.
    began=time.perf_counter();root,run=owned(root,run);observed={}
    sizes=automatic and apply and config['quarantine_hours']==0
    # g7536: the trainer's own cleanup reads its run, and the outside pins its process recorded at its first cleanup.
    scope='all';outside=None
    if automatic:
        if run not in _recorded:outside=record_outside_pins(root,run)
        scope='run'
    decision=(plan(root,run,config,_hash_entries=False,_observed=observed,**_scoped(scope)) if sizes
              else plan(root,run,config,_hash_entries=not apply,**_scoped(scope)))
    decision['reference_scope']=scope
    if outside is not None:decision['outside_pins']=outside
    planned=time.perf_counter()
    if not apply: return dict(decision,dry_run=True)
    digests=PlanDigests()
    from .history import compact_history
    archived=[e for e in decision['entries'] if e['path'].endswith('/report.json') and e['reason'].startswith('archived')]
    def archived_reports():
        for entry in archived:
            source=safe(run,run/entry['path'])
            data=source.read_bytes()
            require(len(data)==entry['bytes'], 'Artifact changed during cleanup')
            checksum=sha256(data).hexdigest()
            require(entry.setdefault('sha256',checksum)==checksum, 'Artifact changed during cleanup')
            yield entry['path'],checksum,json.loads(data.decode('utf-8-sig'))
    compact_history(run,archived_reports(),config.get('history_reports',128))
    archived_at=time.perf_counter()
    if not decision['entries']:
        result=purge(root,run,config,automatic=True)
        return dict(decision,dry_run=False,**result,timings=dict(plan_seconds=planned-began,
            archive_move_seconds=archived_at-planned,history_seconds=archived_at-planned,
            purge_seconds=time.perf_counter()-archived_at))
    # A single small history file retains learning/evaluation metrics, replacing
    # one large report directory per retired round. Archive before moving bytes.
    token=str(int(time.time()))+'-'+uuid.uuid4().hex[:8]
    manifest=run/'.retention'/('cleanup-'+token+'.json');trash=run/'.retention-trash'/token
    decision.update(dry_run=False,quarantine_hours=config['quarantine_hours'],status='moving')
    if sizes:decision['verification']='size'
    write_json(manifest,decision,compact=True)
    batch_size=SIZE_JOURNAL_BATCH if sizes else JOURNAL_BATCH
    for start in range(0,len(decision['entries']),batch_size):
        batch=decision['entries'][start:start+batch_size];paths=[]
        for entry in batch:
            source=safe(run,run/entry['path']);destination=safe(run,trash/entry['path'])
            require(not destination.exists(),'Quarantine would overwrite a file')
            paths.append((source,destination))
        measured=([(entry.get('sha256'),source.stat().st_size) for entry,(source,_) in zip(batch,paths,strict=True)] if sizes
                  else hash_batch([source for source,_ in paths],digests.measure))
        for entry,(_,destination),(checksum,size) in zip(batch,paths,measured,strict=True):
            require(size==entry['bytes'] and (sizes or checksum==entry.setdefault('sha256',checksum)),'Artifact changed during cleanup')
            entry['quarantine']=destination.relative_to(run).as_posix();entry['moving']=True
        # All intents reach disk before the first rename. An interrupted batch
        # may contain moved and unmoved entries; purge/restore handle both.
        write_json(manifest,decision,compact=True)
        for entry,(source,destination) in zip(batch,paths):
            destination.parent.mkdir(parents=True,exist_ok=True);source.replace(destination)
            entry['moved']=True;entry['moving']=False
        write_json(manifest,decision,compact=True)
    decision['status']='quarantined';write_json(manifest,decision,compact=True)
    report_path=run/'report.json'
    if report_path.exists() and any('development' in e['reason'] for e in decision['entries']):
        report=read(report_path);report.update(raw_records_pruned=True,promotion_eligible=False)
        report['retention_manifest']=manifest.relative_to(root).as_posix();write_json(report_path,report)
    moved=time.perf_counter()
    known=(manifest,observed['pins']) if sizes else None
    # g3140 step 1: the caller may run the final purge (rehash and delete) beside the next iteration.
    result=(dict(permanently_deleted_files=None,permanently_deleted_bytes=None,rescued_dependencies=None,purge='background')
            if defer_purge else purge(root,run,config,automatic=True,known=known))
    return dict(decision,manifest=str(manifest),**result,known_pins=known,
        hash_reuse=digests.report(archived_bytes=sum(e['bytes'] for e in archived),final_delete_rehash=not sizes),
        timings=dict(plan_seconds=planned-began,references_seconds=observed.get('references_seconds'),
        archive_move_seconds=moved-planned,history_seconds=archived_at-planned,purge_seconds=time.perf_counter()-moved))


def scheduled_prune(root,run,config=RETENTION,*,background=None):
    """General retention only; PPG cache expiry remains per-commit elsewhere.

    The small receipt survives process restarts. Publish only after successful
    cleanup so an interrupted due pass is retried, never silently skipped.
    """
    root,run=owned(root,run);state=read(run/'state.json');generation=state['iteration']
    interval=config.get('every_iterations',AUTO_EVERY_ITERATIONS)
    require(type(interval) is int and 1<=interval<=20,'Invalid retention.every_iterations')
    receipt=safe(run,run/'.retention/automatic.json')
    last=read(receipt)['generation'] if receipt.exists() else None
    require(last is None or type(last) is int and 0<=last<=generation,'Retention schedule ahead of committed progress')
    due=(generation%interval==0 if last is None else generation-last>=interval)
    result=dict(performed=False,every_iterations=interval,last_cleanup_generation=last,
        next_cleanup_generation=((generation//interval+1)*interval if last is None else last+interval),
        reason='not_due' if config['enabled'] else 'disabled')
    if not config['enabled'] or not due:return result
    cleanup=prune(root,run,config,apply=True,defer_purge=background is not None,automatic=True)
    write_json(receipt,dict(format='automatic-retention/1.0.0',generation=generation,every_iterations=interval))
    result['purge']=cleanup.get('purge','inline')
    if result['purge']=='background':background.start(root,run,config,generation,known=cleanup.get('known_pins'))
    result.update(performed=True,last_cleanup_generation=generation,next_cleanup_generation=generation+interval,reason='due')
    result.update({k:cleanup[k] for k in ('reclaimable_bytes','permanently_deleted_files','permanently_deleted_bytes','timings')})
    if 'hash_reuse' in cleanup:result['hash_reuse']=cleanup['hash_reuse']
    if cleanup.get('verification'):result['verification']=cleanup['verification']
    for key in ('reference_scope','outside_pins'):
        if cleanup.get(key) is not None:result[key]=cleanup[key]
    return result


class BackgroundPurge:
    """g3140 step 1: the final quarantine purge runs beside the next iteration.

    The purge keeps every check: a fresh reference scan (pins are rescued, never
    deleted) and a rehash of each quarantined file before it is unlinked. Only the
    timing moves. The trainer joins it before its next state commit, before the
    next cleanup, and before it releases the run lock. A purge interrupted by a
    crash resumes from its journal at the next cleanup, as before. A failure is
    raised at the join.
    """
    def __init__(self):
        self.thread=None;self.result=None;self.error=None

    def __enter__(self):return self

    def __exit__(self,kind,value,trace):
        try:self.join()
        except BaseException:
            if kind is None:raise
        return False

    def start(self,root,run,config,generation,*,known=None):
        require(self.thread is None,'A cleanup purge is already running')
        import threading
        def work():
            began=time.perf_counter()
            for attempt in range(3):
                try:
                    self.result=dict(purge(root,run,config,automatic=True,known=known),generation=generation,
                        attempts=attempt+1,seconds=time.perf_counter()-began)
                    return
                except (FileNotFoundError,json.JSONDecodeError) as error:
                    # A control file replaced mid-read: the journal makes a retry safe.
                    if attempt==2:self.error=error;return
                    time.sleep(2.)
                except BaseException as error:
                    self.error=error;return
        self.thread=threading.Thread(target=work,name='retention-purge',daemon=True)
        self.thread.start()

    def join(self):
        if self.thread is None:return None
        self.thread.join();self.thread=None
        error,self.error=self.error,None;result,self.result=self.result,None
        if error is not None:raise RuntimeError('Background cleanup purge failed; rerun to resume it from its journal') from error
        return result


def settled(data):
    return data.get('status')=='quarantined' and all(e.get('restored') or e.get('deleted') for e in data['entries'])


def remove_empty_parents(run,path):
    parent=Path(path).parent
    while parent!=run:
        safe(run,parent)
        try:parent.rmdir()
        except OSError:break
        parent=parent.parent


def purge(root,run,config=RETENTION,*,automatic=False,known=None):
    """known (g3658) = (manifest, pins) from the plan that wrote that manifest moments before:
    its entries are rescued by those pins without reading the reference graph again. Any other
    unsettled manifest, and pruning old receipts, still read it fresh."""
    from .retention_digests import hash_batch
    root,run=owned(root,run);require(not active(run,allow_owner=True),'Cannot purge an active run')
    state=read(run/'state.json') if (run/'state.json').exists() else {};generation=state.get('iteration',state.get('epoch',0))
    count=0;rescued=0;deleted_bytes=0;pins=None;completed=[]
    scope=automatic_scope(run) if automatic else 'all'  # g7536: as the trainer's cleanup plan
    known_manifest=Path(known[0]).resolve() if known is not None else None
    for manifest in sorted((run/'.retention').glob('cleanup-*.json')):
        data=read(manifest)
        if settled(data):
            completed.append((data['created'],manifest));continue
        if time.time()-data['created']<data['quarantine_hours']*3600: continue
        # Zero-hour mode is safe immediately AFTER a committed state. Delayed
        # quarantine keeps its previous-generation guard.
        if automatic and data['quarantine_hours'] and generation<=data['generation']: continue
        if known_manifest is not None and manifest.resolve()==known_manifest:pinned=known[1]
        else:
            if pins is None:pins=references(root,run,**_scoped(scope))
            pinned=pins
        batch_size=SIZE_JOURNAL_BATCH if data.get('verification')=='size' else JOURNAL_BATCH
        for start in range(0,len(data['entries']),batch_size):
            actions=[];empty_paths=[];changed=False
            for entry in data['entries'][start:start+batch_size]:
                if entry.get('restored') or entry.get('deleted'):continue
                origin=safe(run,run/entry['path'])
                if not entry.get('moved'):
                    if entry.get('moving'):
                        destination=safe(run,run/entry['quarantine'])
                        require(origin.exists()!=destination.exists(),'Ambiguous interrupted cleanup')
                        if destination.exists():
                            require(matches(destination,entry),'Interrupted quarantine changed')
                            entry.update(moved=True,moving=False);changed=True
                    if not entry.get('moved'):
                        # This file never left its original path. Release the
                        # aborted intent; a future fresh plan may retire it.
                        entry.update(restored=True,moving=False,unmoved=True);changed=True
                        continue
                path=safe(run,run/entry['quarantine'])
                if entry.get('restoring') and not path.exists() and origin.exists():
                    require(matches(origin,entry),'Restored dependency changed')
                    entry.update(restored=True,restoring=False);changed=True;empty_paths.append(path);continue
                if entry.get('deleting') and not path.exists():
                    entry.update(deleted=True,deleting=False);changed=True;empty_paths.extend((path,origin));continue
                require(path.exists(),'Quarantine changed')
                if origin in pinned:
                    require(not origin.exists(),'Restoring dependency would overwrite a file')
                    entry.update(restoring=True,deleting=False);action='restore'
                else:entry['deleting']=True;action='delete'
                actions.append((entry,path,origin,action));changed=True
            # Entries a size-only cleanup journaled (g3658) are checked by size; hashed entries are rehashed as before.
            hashed=[(entry,path) for entry,path,_,_ in actions if entry.get('sha256') is not None]
            checksums=hash_batch([path for _,path in hashed],sha)
            require(all(entry['sha256']==checksum for (entry,_),checksum in zip(hashed,checksums,strict=True)),
                    'Quarantine changed')
            require(all(path.stat().st_size==entry['bytes'] for entry,path,_,_ in actions if entry.get('sha256') is None),
                    'Quarantine changed')
            if changed:write_json(manifest,data,compact=True)  # durable intent BEFORE any delete/restore
            for entry,path,origin,action in actions:
                if action=='restore':
                    origin.parent.mkdir(parents=True,exist_ok=True);path.replace(origin)
                    entry.update(restored=True,restoring=False,deleting=False);rescued+=1
                    empty_paths.append(path)
                else:
                    path.unlink();entry.update(deleted=True,deleting=False);count+=1;deleted_bytes+=entry['bytes']
                    empty_paths.extend((path,origin))
            if actions:write_json(manifest,data,compact=True)
            # Sibling replay/feature files share parents. Walk each directory
            # once per journal batch instead of retrying it for every sibling.
            parents={path.parent:path for path in empty_paths}
            for parent in sorted(parents,key=lambda p:len(p.parts),reverse=True):
                remove_empty_parents(run,parents[parent])
        if data.get('status')!='quarantined':
            data['status']='quarantined';write_json(manifest,data,compact=True)
        if settled(data):completed.append((data['created'],manifest))
    # Bound the cleanup journal too; unsettled receipts remain recoverable.
    if len(completed)>2:
        if pins is None:pins=known[1] if known is not None else references(root,run,**_scoped(scope))
        unpinned=[(created,path) for created,path in completed if path.resolve() not in pins]
        for _,path in sorted(unpinned)[:-2]:safe(run,path).unlink()
    return dict(permanently_deleted_files=count,permanently_deleted_bytes=deleted_bytes,rescued_dependencies=rescued)


def restore(root,manifest):
    root=Path(root).resolve();manifest=project_path(root,manifest);data=read(manifest)
    _,run=owned(root,data['run']);safe(run,manifest);require(not active(run),'Cannot restore an active run')
    with run_lock(run):
        return _restore(run,manifest,read(manifest))


def _restore(run,manifest,data):
    count=0
    for entry in data['entries']:
        if not (entry.get('moved') or entry.get('moving')) or entry.get('restored') or entry.get('deleted'): continue
        source=safe(run,run/entry['quarantine']);destination=safe(run,run/entry['path'])
        # The rename and journal publication are separate durable operations.
        # Complete an interrupted restore only when its recorded intent and
        # exact destination bytes agree; never treat an arbitrary file as ours.
        if entry.get('restoring') and not source.exists() and destination.exists():
            require(matches(destination,entry),'Restored dependency changed')
            entry.update(restored=True,restoring=False)
            write_json(manifest,data);count+=1
            continue
        if entry.get('moving') and destination.exists() and not source.exists(): continue
        require(not destination.exists(),'Restore would overwrite a current artifact')
        require(matches(source,entry),'Quarantine changed')
        entry['restoring']=True;write_json(manifest,data)
        destination.parent.mkdir(parents=True,exist_ok=True);source.replace(destination)
        entry.update(restored=True,restoring=False)
        write_json(manifest,data);count+=1
    return dict(restored_files=count)
