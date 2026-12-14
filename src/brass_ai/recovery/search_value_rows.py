"""Teacher-only value rows, exact insolvency targets and sealed eight-age buffer."""
import copy
import gzip
import hashlib
import json
import re
from pathlib import Path
from functools import lru_cache

import numpy as np

from brass_ai.learning.contracts import digest, require
from brass_ai.learning.search_value import validate_binding
from brass_ai.learning.reward import terminal_utility
from brass_ai.step5.league import write_json
from .admitted_inputs import FrozenDict, FrozenList, _freeze

CONTRACT = 'search-value-buffer/1.0.0'
# g12002: how many generations a retired shard's receipt stays listed in the committed buffer. Every teacher table
# publishes one shard, which retires 16 (train) or 8 (held-out) generations later, 54 a generation; the list kept all
# of them (about 209,000 receipts at g12002, ~26 MB pickled in every checkpoint's training payload, ~10 s of each
# weights-only load of a checkpoint or of a pool member, rated opponent or population file made from one). The shards
# stay on disk; the directory check reads an older shard's generation from its name. 24 is above every window (train 16,
# held-out 20) and above the held-out ages search_head_refresh reads back from this list (under HELDOUT_ITERATIONS, 20).
RETIRED_GENERATIONS = 24
SHARD_NAME = re.compile(r'(\d{6,})-(?:train|heldout)(?:-[0-9a-f]{64})?\.json\.gz')


@lru_cache(maxsize=1)
def state_width():
    from brass_ai.learning.model import ModelConfig
    return ModelConfig.preset().state_dim


def validate_root(row, job):
    expected = job['expected']
    require(row['job'] == expected and all(row[k] == expected[k] for k in
            ('generation', 'model_id', 'reward_id', 'game_id')), 'Root value lineage differs')
    require(row['split'] == job['split'] and row['profile'] in ('full', 'fast') and
            row['phase'] in ('canal_early', 'canal_late', 'rail_early', 'rail_late'), 'Root profile/split differs')
    require(type(row['seat']) is int and 0 <= row['seat'] < 4 and
            row['mapping'] == [(s - row['seat']) % 4 for s in range(4)], 'Root seat mapping differs')
    value = job.get('seat_values', [job['search_value']] * 4)[row['seat']]
    require(row['search_value'] == value, 'Root value source differs')
    binding = row['search_value']
    validate_binding(dict(binding) if type(binding) is FrozenDict else binding)
    require(type(row['index']) is int and 1 <= row['index'] <= 64 and type(row['n']) is int and row['n'] >= 0,
            'Root watermark differs')
    require(all(type(n) is int and n >= 0 for n in row['counts']) and sum(row['counts']) == row['n'], 'Root counts differ')
    for k in ('r', 'v', 'spent', 'remaining'):
        a = np.asarray(row[k], dtype=float)
        require(a.shape == (4,) and np.isfinite(a).all(), 'Invalid root ' + k)
    state = np.asarray(row['state'], dtype=np.float32)
    require(state.shape == (state_width(),) and np.isfinite(state).all(), 'Root state dimensions differ')
    returns = np.asarray(row['returns'], dtype=float)
    require(returns.shape == (len(row['counts']), 4) and np.isfinite(returns).all(), 'Root returns differ')
    oracle = (np.asarray(row['v']) + returns.sum(0)) / (1 + row['n'])
    require(np.allclose(oracle, row['r'], atol=1e-12, rtol=1e-12), 'Native/Python root value differs')
    cap = job['search']['reward']['insolvency']['max_cost']
    require(np.min(row['spent']) >= 0 and np.max(row['spent']) <= cap + 1e-9 and
            np.allclose(np.asarray(row['spent']) + row['remaining'], cap, atol=1e-9), 'Root budget differs')
    return row


def freeze_root(row):
    """Detach the flat state vector in bulk and freeze the nested bindings."""
    values = row['state']
    if not set(map(type,values)) <= {float,int,str,bool,type(None)}:
        return _freeze(row)
    return FrozenDict((key, FrozenList(value) if key == 'state' else _freeze(value)) for key, value in row.items())


def targets(rows, result, final_spent, reward, lam):
    require(lam in (.5, .8, .95, 1.) and rows, 'Invalid lambda/empty value game')
    spent = np.asarray([r['spent'] for r in rows] + [final_spent], dtype=float)
    costs = np.diff(spent, axis=0)
    require(spent.shape == (len(rows) + 1, 4) and np.isfinite(spent).all() and
            np.min(costs) >= -1e-10 and np.min(spent) >= 0 and
            np.max(spent) <= reward['insolvency']['max_cost'] + 1e-9, 'Noncausal/uncapped insolvency costs')
    final = terminal_utility(result, reward)
    outcomes = final - (spent[-1] - spent[:-1])
    g = np.empty_like(outcomes)
    following = final
    for i in reversed(range(len(rows))):
        boot = final if i == len(rows) - 1 else np.asarray(rows[i + 1]['r'])
        following = -costs[i] + (1 - lam) * boot + lam * following
        g[i] = following
    return g, outcomes


def complete_game(rows, result, final_spent, job, *, lam=1.):
    for row in rows: validate_root(row, job)
    return complete_admitted_game(rows,result,final_spent,job,lam=lam)


def complete_admitted_game(rows, result, final_spent, job, *, lam=1.):
    """Finish game-level validation for roots verified at the live turn boundary."""
    require(len(rows) == 64 and [r['index'] for r in rows] == list(range(1, 65)), 'Incomplete all-seat value game')
    require(len({tuple(r['turn_key']) for r in rows}) == 64, 'Repeated value turn')
    require(sum(r['profile'] == 'full' for r in rows) == 16, 'Reserved full profile count differs')
    g, u = targets(rows, result, final_spent, job['search']['reward'], lam)
    from brass_ai.learning.reward_timing import teacher_payments
    payments=teacher_payments(rows,result,job['search']['reward'])
    output=[dict(copy_row(r), target=t.tolist(), u=v.tolist(), target_lambda=lam)
            for r, t, v in zip(rows, g, u, strict=True)]
    if payments:
        for row in output:
            credit=payments['canal'] if row['turn_key'][0]=='RailEra' else [0.]*4
            row.update(vp_paid=credit,future_u=(np.asarray(row['u'])-credit).tolist())
        output[0]['vp_payments']=payments
    return output


def copy_row(row):
    """Detach validated flat numeric tensors without per-number deepcopy work."""
    vectors = {'state','mapping','remaining','spent','r','v','counts','turn_key',
               'target','u','terminal_utility','vp_paid','future_u'}
    result = copy.deepcopy({k:v for k,v in row.items() if k not in vectors and k != 'returns'})
    result.update({k:list(v) for k,v in row.items() if k in vectors})
    if 'returns' in row: result['returns'] = [list(v) for v in row['returns']]
    return result


def compact(row):
    """A cached value row with its state as one read-only float32 array.

    Every reader converts states to float32 tensors, so the values it sees are identical;
    a 3,128-float Python list costs about 99 KB of memory and GC traversal, the array 12 KB.
    """
    if 'state' not in row: return row
    state = np.asarray(row['state'], dtype=np.float32)
    state.setflags(write=False)
    return dict(row, state=state)


class ValueBuffer:
    """Separate immutable JSON shards; state commit owns the receipt list.

    Retired shards stay on disk until the existing retention workflow commits.
    No ordinary replay reader sees these paths or records.
    """
    def __init__(self, directory, reward_id, *, receipts=(), retired=(), pending_files=(), pending_directory=None,
                 heldout_iterations=8, train_iterations=8):
        self.directory = Path(directory).resolve()
        self.reward_id = reward_id
        # g3270: a 16-iteration training window (was 8).
        require(train_iterations in (8, 16), 'Invalid search-value training window')
        self.windows = dict(train=train_iterations, heldout=heldout_iterations)
        self.receipts = copy.deepcopy(list(receipts))
        self.retired = copy.deepcopy(list(retired))
        self.cache = {}
        require(len({r['file'] for r in self.receipts}) == len(self.receipts), 'Duplicate value shard receipt')
        known = {r['file'] for r in self.receipts+self.retired}
        # g12002: a shard older than every listed receipt retired before the list's horizon (RETIRED_GENERATIONS).
        # An unfinished publication is never older than a committed receipt, so it is still refused.
        listed = [r['generation'] for r in self.receipts+self.retired]
        floor = min(listed) if listed else None
        def retired_before(name):
            match = SHARD_NAME.fullmatch(name)
            return floor is not None and match is not None and int(match.group(1)) < floor
        require(all(isinstance(name,str) and Path(name).name==name and name.endswith('.json.gz') for name in pending_files),
            'Invalid pending value shard names')
        staged=set(pending_files);partials={Path(name).with_suffix('.partial').name for name in staged}
        self.recovered_partials=[]
        if self.directory.exists():
            files=list(self.directory.iterdir());allowed=known|staged|(partials if pending_directory is not None else set())
            require(all(p.is_file() and not p.is_symlink() and (p.name in allowed or retired_before(p.name)) for p in files),
                'Unknown/uncommitted value files; recover the interrupted publication before resume')
            for p in files:
                if p.name in partials and pending_directory is not None:
                    from .retention import safe
                    import uuid
                    target=safe(self.directory.parent,Path(pending_directory));target.mkdir(parents=True,exist_ok=True)
                    destination=safe(self.directory.parent,target/(p.name+'-'+uuid.uuid4().hex))
                    safe(self.directory.parent,p).rename(destination);self.recovered_partials.append(str(destination))
        for r in self.receipts: self._read(r)

    def _path(self, receipt):
        path = (self.directory / receipt['file']).resolve()
        require(path.parent == self.directory and path.name.endswith('.json.gz'), 'Value shard path escaped')
        return path

    def _read(self, receipt):
        cached = self.cache.get(receipt['sha256'])
        if cached is not None:
            # g6120: rows read or published by this process are what every reader gets, so the file is not
            # re-read on each read (every shard of the window, every iteration).
            return cached
        # g6120: no content hash on a cold read either: the gzip shard's own CRC-32 catches a damaged file, and
        # every row is checked against the receipt below. The receipt's sha256 stays the shard's identity.
        data = self._path(receipt).read_bytes()
        if receipt['sha256'] not in self.cache:
            rows = json.loads(gzip.decompress(data))
            require(len(rows) == receipt['rows'] and all(r['generation'] == receipt['generation'] and
                    r['split'] == receipt['split'] and r['reward_id'] == receipt['reward_id'] for r in rows), 'Value shard identity differs')
            require('game_id' not in receipt or all(r['game_id'] == receipt['game_id'] for r in rows),
                    'Value shard game differs')
            self.cache[receipt['sha256']] = [compact(r) for r in rows]
        return self.cache[receipt['sha256']]

    def publish(self, generation, split, rows, *, game_id=None):
        require(split in ('train', 'heldout') and rows and all(r['generation'] == generation and r['split'] == split and
                r['reward_id'] == self.reward_id for r in rows), 'Value buffer attribution differs')
        # g3471: a table's extra rows (search_rows) are keyed by their decision's revision, its roots by turn.
        from .search_rows import row_key
        require(len({row_key(r) for r in rows}) == len(rows), 'Duplicate value row')
        require(game_id is None or all(r['game_id'] == game_id for r in rows), 'Value shard game differs')
        self.directory.mkdir(parents=True, exist_ok=True)
        data = gzip.compress(json.dumps(rows, separators=(',', ':'), allow_nan=False).encode(), mtime=0, compresslevel=1)
        suffix = '' if game_id is None else '-' + digest(game_id)
        receipt = dict(contract=CONTRACT, file=f'{generation:06d}-{split}{suffix}.json.gz', generation=generation,
                       split=split, reward_id=self.reward_id, rows=len(rows), sha256=hashlib.sha256(data).hexdigest())
        if game_id is not None: receipt['game_id'] = game_id
        path = self._path(receipt)
        require(not path.exists() or path.read_bytes() == data, 'Uncommitted value buffer differs')
        if not path.exists():
            partial = path.with_suffix('.partial')
            with partial.open('xb') as f: f.write(data)
            partial.replace(path)
        self.receipts = [r for r in self.receipts if r['file'] != receipt['file']] + [receipt]
        # We just encoded these admitted rows. Keep an independent cache copy
        # instead of immediately decompressing and parsing the same tensors.
        # _read still rehashes the actual file; cold restore still fully decodes.
        # g6120: the file holds exactly the bytes hashed above (an existing one was compared before), so it is not
        # read back and hashed again.
        self.cache[receipt['sha256']] = [compact(copy_row(r)) for r in rows]
        return receipt

    def rows(self, generation, split='train', *, stale_ages=()):
        # Caller supplies the *same* per-age label KL decision, not a second
        # expensive policy evaluation of every 8-age value tensor.
        require(split in ('train', 'heldout'), 'Invalid value split')
        self.retire(generation)
        return [row for r in self.receipts if r['reward_id'] == self.reward_id and r['split'] == split
                and (split == 'heldout' or generation-r['generation'] not in stale_ages)
                for row in self._read(r)]

    def retire(self, generation):
        """Retire the shards outside their split's window at `generation`; returns how many left the buffer."""
        keep = [r for r in self.receipts if r['reward_id'] == self.reward_id and
                0 <= generation-r['generation'] < self.windows[r['split']]]
        # g12002: only recently retired receipts stay listed (before the membership test below, which was 54 x the
        # whole list each generation).
        self.retired = [r for r in self.retired if generation - r['generation'] <= RETIRED_GENERATIONS]
        for r in self.receipts:
            if r not in keep:
                if r not in self.retired: self.retired.append(r)
                self.cache.pop(r['sha256'], None)
        left = len(self.receipts) - len(keep)
        self.receipts = keep
        return left

    def payload(self):
        return dict(contract=CONTRACT, reward_id=self.reward_id, receipts=copy.deepcopy(self.receipts), retired=copy.deepcopy(self.retired))
