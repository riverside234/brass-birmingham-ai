"""Shared inputs, native probes, and reports for the offline C_scale studies."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from functools import partial
import gzip
from itertools import islice, zip_longest
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'src'))
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np

from brass_ai.bank import sha
from brass_ai.learning.contracts import digest, project_path, read_json, require
from brass_ai.learning.search_value import binding
from brass_ai.recovery.teacher_phase import plan_jobs, readiness, reserved_rounds
from brass_ai.recovery.training_revision_g1491 import EXPLORATION, GAME_OPENING, _job_block
from brass_ai.rust_backend import lab_cpu_models, lab_cpu_runtime, lab_teacher
from brass_ai.rust_backend.lab_contract import native_fingerprint
from brass_ai.rust_backend.lab_paths import runtime_path
from brass_ai.step5.league import write_json

RUN = 'artifacts/step5/joint7-v11-2-g1190-restart-3'
DEFAULT_LANES = 60
STUDY_OPENING = dict(GAME_OPENING, temperature=1.3)
SOURCE_ITERATIONS = 3
K = 8
SHORT_N = 96
LONG_N = 640
REF_N = 3000
GROUPS = ('total', 'normal', 'cotton')
TARGETS = {'normal': 500, 'cotton': 100}


def generation_entry(state, generation):
    rows = [row for row in state['history'] if row['generation'] == generation]
    require(len(rows) == 1, f'Run history must identify exactly one g{generation}')
    return rows[0]


def model_checkpoint(state, generation):
    entry = generation_entry(state, generation)
    agent = state.get('ratings', {}).get('agents', {}).get(f'generation-{generation:06d}', {})
    # The full resume file can retire while the rated weights remain pinned.
    candidates = [entry, agent.get('checkpoint', {}), *state.get('quality_pool', {}).get('members', ())]
    for candidate in candidates:
        if (candidate.get('model_id') == entry['model_id'] and candidate.get('generation') == generation
                and project_path(ROOT, candidate['path']).is_file()):
            return candidate
    raise FileNotFoundError(f'Missing checkpoint g{generation} and matching retained weights: {entry["path"]}')


def checked_checkpoint(entry):
    path = project_path(ROOT, entry['path'])
    require(path.is_file() and sha(path) == entry['sha256'], f'Missing or changed checkpoint: {path}')
    return path


def value_receipts(saved):
    buffer = saved.get('buffer') or {}
    return buffer.get('receipts', ())


def source_collections(run, entries):
    archive = None
    for entry in entries:
        generation = entry['generation']
        directory = f'iteration-{generation:04d}'
        collection_path = run / directory / 'teacher-shadow/collection.json'
        if collection_path.is_file():
            yield read_json(collection_path)
            continue
        report_key = directory + '/report.json'
        if (run / report_key).is_file():
            report = read_json(run / report_key)
        else:
            if archive is None:
                archive_path = run / 'retention-history.json'
                compressed = archive_path.with_suffix('.json.gz')
                if archive_path.is_file():
                    archive = read_json(archive_path)
                elif compressed.is_file():
                    with gzip.open(compressed, 'rt', encoding='utf-8') as stream:
                        archive = json.load(stream)
                else:
                    archive = {}
            report = archive.get(report_key, {}).get('summary', {})
        collection = (report.get('teacher_phase') or {}).get('collection')
        require(collection, f'Missing source collection evidence for g{generation}: {collection_path}')
        yield collection


def source_roots(run, incoming, value_shards, reward_id, report):
    generation = incoming['generation']
    actions = report['teacher_actions']['per_table']
    metrics = report.get('collection_metrics') or []
    if metrics and 'job' in (metrics[0].get('cpu_inference') or {}).get('revision', {}):
        for table, metric in zip(actions, metrics, strict=True):
            exploration = metric['cpu_inference']['revision']['job']['exploration']
            require(table['cotton_exploration'] == ('cotton' in exploration), 'Teacher cotton assignment differs')
    tables = {}
    for job, table in zip(report['post_admission_per_table_seconds'], actions, strict=True):
        group = 'cotton' if table['cotton_exploration'] else 'normal'
        tables['teacher/' + job] = (table['split'], group)
    require(len(tables) == len(actions), 'Duplicate teacher table')

    receipts = [receipt for receipt in value_shards
                if receipt['generation'] == generation and receipt['reward_id'] == reward_id]
    require(receipts, f'The checkpoint needs retained g{generation} search-value shards for the selected reward')
    zero_spent = set()
    for receipt in receipts:
        file = run / 'search-values' / receipt['file']
        require(file.is_file() and sha(file) == receipt['sha256'], f'Missing or changed value shard: {file}')
        with gzip.open(file, 'rt', encoding='utf-8') as stream:
            zero_spent.update((row['game_id'], row['revision']) for row in json.load(stream)
                              if row['model_id'] == incoming['model_id'] and not any(row['spent']))

    groups = {group: [] for group in GROUPS[1:]}
    for split in ('train', 'heldout'):
        if not any(table_split == split for table_split, _ in tables.values()):
            continue
        file = run / 'teacher-labels' / f'generation-{generation:06d}-{split}.jsonl.gz'
        sidecar = file.with_name(file.name + '.receipt.json')
        require(file.is_file() and sidecar.is_file(), f'Missing source teacher labels or receipt: {file}')
        receipt = read_json(sidecar)
        require(receipt['generation'] == generation and receipt['split'] == split
                and receipt['model_id'] == incoming['model_id'] and receipt['reward_id'] == reward_id
                and sha(file) == receipt['sha256'], f'Changed teacher shard: {file}')
        with gzip.open(file, 'rt', encoding='utf-8') as stream:
            for line in stream:
                row = json.loads(line)
                label = row['teacher']
                if (label['kind'] == 'root' and len(label['legal_ids']) > 1
                        and label['model_id'] == incoming['model_id'] and label['export_hash'] == incoming['sha256']
                        and label['reward_id'] == reward_id and label['requested_k'] == K
                        and label['frozen_n'] == label['completed_trajectories'] == LONG_N
                        and (label['game_id'], label['revision']) in zero_spent):
                    table_split, group = tables[label['game_id']]
                    require(table_split == split, 'Teacher table split differs')
                    groups[group].append((group, row))

    rng = random.Random(generation)
    require(any(groups.values()), f'g{generation} has no eligible zero-spend roots')
    for rows in groups.values():
        rng.shuffle(rows)
    return groups


def pooled_roots(run, entries, value_shards, reward_id):
    groups = {group: [] for group in GROUPS[1:]}
    source_counts = {}
    for entry, report in zip(entries, source_collections(run, entries), strict=True):
        rows = source_roots(run, entry, value_shards, reward_id, report)
        source_counts[entry['generation']] = {group: len(values) for group, values in rows.items()}
        for group, values in rows.items():
            groups[group].extend(values)
    if len(entries) > 1:
        # Shuffle the whole pool so a filled quota does not favor the first age.
        rng = random.Random(digest(['policy-c-scale-sources', [entry['generation'] for entry in entries]]))
        for values in groups.values():
            rng.shuffle(values)
    return groups, source_counts


def interleave(groups):
    return (case for pair in zip_longest(*groups) for case in pair if case is not None)


def sample_targets(rows, limit, targets=TARGETS):
    targets = {group: target if rows[group] else 0 for group, target in targets.items()}
    if limit == 0:
        return {group: len(positions) if targets[group] else 0 for group, positions in rows.items()}
    if limit is None or limit >= sum(targets.values()):
        return targets.copy()
    # An explicit small smoke run sees both groups before either quota fills.
    groups = ([group] * target for group, target in targets.items())
    selected = Counter(islice(interleave(groups), limit))
    return {group: selected[group] for group in targets}


def prepare_origins(sampler, rows):
    from brass_ai.native.protocol import NativeWorker

    with NativeWorker(sampler, timeout=60) as native:
        for group, row in rows:
            view, label = row['view'], row['teacher']
            recall = [dict(revision=label['revision'], hand=view['own_hand'])]
            draws = native.simulation(0, 'prepare', view=view, recall=recall)['draw_count']
            sample = native.simulation(0, 'sample', random=dict(kind='recorded', indices=[0] * draws))
            handle, snapshot = sample['handle'], sample['snapshot']
            try:
                require(snapshot['information'][view['seat']]['observation']['view'] == view
                        and {choice['id'] for choice in snapshot['choices']} == set(label['legal_ids']),
                        'Reconstructed root differs from the archived position')
                state = native.simulation(0, 'export', handle=handle)['checkpoint']['world']['state']
            finally:
                native.simulation(0, 'release', handle=handle)
            yield group, row, dict(state=state, rail_keys=list(range(64)))


def completed_q(label):
    return np.where(np.asarray(label['counts']) > 0, label['mean_returns'], label['v_mix'])


def diagnostic_job(config, state, entry, saved, utility_calibration, *, weight):
    generation = entry['generation']
    jobs, _ = plan_jobs(config, dict(state, iteration=generation, search_value=saved),
                        model_id=entry['model_id'], export_hash=entry['sha256'], epoch=generation,
                        ready=True, native_source=lab_teacher.source_fingerprint())
    job = dict(next(j for j in jobs if not j.get('shadow_probe')), split='heldout', search_value=binding(weight))
    # The diagnostic binary uses the native visit sampler only inside game_opening.
    # All source groups use the same job recipe and an empty set of cotton seats.
    # Fractional blends travel in search_value, as they do during Stage B.
    override = int(weight) if weight in (0, 1) else None
    job['teacher_revision'] = _job_block(dict(EXPLORATION, game_opening=GAME_OPENING),
                                         short_labels=False, search_head_weight=override, seats=[])
    job['readiness'], _ = readiness(None, utility_calibration, job['expected']['reward_id'], skip=True)
    lab_teacher.validate_job(job)
    # Validate the training recipe first. Only the isolated probe worker accepts the study temperature.
    job['teacher_revision']['exploration']['game_opening'] = STUDY_OPENING.copy()
    return job


class DiagnosticTurn:
    def __init__(self, job, profile):
        self.job, self.profile = job, profile

    def verify(self, frame, _received, *, raw=None):
        require(frame['job'] == self.job and frame['diagnostic'] is True
                and frame['profile'] == self.profile, 'Mismatched diagnostic turn')


class Probes:
    def __init__(self, binary, core, job, inference, ref_scale, stop, *, reference_n=REF_N, fast_n=SHORT_N):
        self.binary, self.core, self.job, self.inference = binary, core, job, inference
        self.ref_scale, self.stop = ref_scale, stop
        self.reference_n, self.fast_n = reference_n, fast_n
        calibration = lab_teacher.count_calibration(core, job)
        self.timing = dict(estimate_ns=calibration['estimate_ns'], calibration_id=digest(calibration))

    def trial(self, label):
        token = digest(['policy-c-scale', self.job['expected']['model_id'], label['game_id'], label['revision']])
        seed = int(token[:16], 16)
        expected = dict(self.job['expected'], job_id=token, game_id='teacher/' + token)
        return dict(self.job, expected=expected, sampling_seed=seed, reservations={
            str(seat): reserved_rounds(self.job['seed'], seed, seat) for seat in range(4)
        })

    def run(self, trial, origin, row, n, scale, *, fast=False):
        require(not self.stop.is_set(), 'C_scale study cancelled')
        archived = row['teacher']
        profile = 'fast' if fast else 'full'
        budget = dict(mode='count', full=self.reference_n if fast else n, full_k=K,
                      fast=n if fast else self.fast_n, fast_k=K,
                      c_scale=self.ref_scale if fast else scale)
        if fast:
            budget['fast_c_scale'] = scale
        request = dict(contract=lab_teacher.CONTRACT, op='turn_probe', job=trial, origin=origin,
                       core_source=self.core, probe_profile=profile,
                       inference=dict(self.inference, budget=budget), **self.timing)
        expected = trial['expected']
        result = lab_teacher.Worker(self.binary, request, None, self.stop).collect(
            expected, self.core, verifier=DiagnosticTurn(expected, profile), turn_probe=True)
        revision = archived['revision']
        searches = [m for m in result['metrics']['searches'] if m['revision'] == revision]
        labels = [r for r in result['rows'] if r['teacher']['revision'] == revision]
        if not searches:
            return None
        require(len(searches) == 1 and searches[0]['profile'] == profile
                and searches[0]['frozen_n'] == n and searches[0]['c_scale'] == scale, 'Wrong search profile, quota or scale')
        if searches[0]['completed'] != n:
            return None
        require(len(labels) == 1, 'Complete diagnostic search did not export one root label')
        probe_row = labels[0]
        label = probe_row['teacher']
        require(probe_row['view'] == row['view'] and probe_row['diagnostic'] is True
                and label['legal_ids'] == archived['legal_ids'] and label['search_value'] == trial['search_value']
                and label['requested_k'] == K and label['frozen_n'] == label['completed_trajectories'] == n
                and label['c2'] == scale, 'Probe root or settings differ')
        context = row['view']['context']
        opening = context['era'] == 'CanalEra' and context['round'] <= 2
        require(label.get('explored', False) == opening
                and label.get('sampling_temperature') == (STUDY_OPENING['temperature'] if opening else None)
                and 'cotton_exploration' not in label, 'Probe opening sampling differs')
        return label


def build_binary(manifest, target, name, toolchain, *, teacher=False):
    print(f'Building isolated {name}', flush=True)
    command = ['cargo', '+' + toolchain, 'build', '--locked', '--release',
               '--manifest-path', str(manifest), '--target-dir', str(target), '--bin', name]
    if teacher:
        command.extend(('--features', 'teacher'))
    # Each build has an explicit output directory and uses the machine's host target.
    env = dict(os.environ)
    env.pop('CARGO_BUILD_TARGET', None)
    subprocess.run(command, cwd=ROOT, env=env, check=True)
    return target / 'release' / (name + ('.exe' if os.name == 'nt' else ''))


def study_worker(binary, scratch, toolchain, core):
    # The CPU preparation script puts target/<host>/release beside checkout.
    source = binary.parents[3] / 'checkout'
    require((source / 'lab-native/src/cpu_eval.rs').is_file() and native_fingerprint(source / 'native') == core,
            f'Expected the pinned CPU teacher checkout beside the build: {source}')
    destination = scratch / 'teacher-probe'
    for name in ('native', 'lab-native'):
        shutil.copytree(source / name, destination / name,
                        ignore=shutil.ignore_patterns('target', '.git', '__pycache__'))

    def patch(file, replacements, *, patterns=()):
        path = destination / 'lab-native/src' / file
        code = path.read_text(encoding='utf-8')
        for before, after in patterns:
            code, count = re.subn(before, after, code)
            require(count == 1, f'CPU teacher diagnostic edit did not match {path.name}: {before}')
        for before, after in replacements:
            require(code.count(before) == 1, f'CPU teacher diagnostic edit did not match {path.name}: {before}')
            code = code.replace(before, after, 1)
        path.write_text(code, encoding='utf-8', newline='\n')

    temperature = STUDY_OPENING['temperature']
    opening = f'opening == &json!({{"temperature":{temperature},"actions_per_seat":3}})'
    cpu_eval = (destination / 'lab-native/src/cpu_eval.rs').read_text(encoding='utf-8')
    if 'fn tempered_visits(' in cpu_eval:
        # The newer worker already computes and reports the configured temperature.
        # Its production T1.3 recipe disables normal sampling. The probe restricts
        # normal visit sampling to the opening via the window below.
        opening_edits = [
            ('(opening == &json!({"temperature":2.0,"actions_per_seat":3})\n'
             '            || opening == &json!({"temperature":1.3,"actions_per_seat":3}) && normal_sampling == Some(&json!(false)))',
             opening),
        ]
    else:
        opening_edits = [
            ('opening == &json!({"temperature":2.0,"actions_per_seat":3})', opening),
            ('(n as f64).sqrt()', f'(n as f64).powf(1.0 / {temperature})'),
            ('teacher["sampling_temperature"] = json!(2.0);',
             f'teacher["sampling_temperature"] = json!({temperature});'),
        ]
    patch('cpu_eval.rs', [
        ('        let index = state.action(actual.actor, c.era, c.round, c.actions_remaining);\n'
         '        let window = index <= revision.opening_actions || !fast && revision.long_search;',
         '        state.action(actual.actor, c.era, c.round, c.actions_remaining);\n'
         '        let window = revision.tempered_opening && game_opening(c.era, c.round);'),
        ('        check(!fast || revision.short_labels, "short-search label without short labels")?;\n', ''),
        *opening_edits,
    ], patterns=[(r'(?m)^        \[DEFAULT_C_SCALE,[^\r\n]*\]\.contains\(&c_scale\),$',
                   '        c_scale.is_finite() && c_scale > 0. && c_scale <= 1.,')])
    patch('teacher.rs', [
        ('    let job = &request["job"];',
         '    check(request["op"] == "turn_probe", "research worker only accepts turn probes")?;\n'
         '    let job = &request["job"];'),
        ('(!turn_work.fast || crate::cpu_eval::teacher_short_labels())',
         '(!turn_work.fast || probe || crate::cpu_eval::teacher_short_labels())'),
    ])
    return build_binary(destination / 'lab-native/Cargo.toml', destination / 'target',
                        'brass-lab-teacher', toolchain, teacher=True)


def print_and_save(kind, context, groups):
    lines = []
    for group, summary in groups.items():
        lines.extend(('', f"{group}: {summary['valid']}/{summary['requested']} valid positions "
                          f"({summary['roots']} attempted)", summary['header']))
        lines.extend(summary['lines'])
    table = '\n'.join(lines).lstrip() + '\n'
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    output = project_path(ROOT, f'results/policy-c-scale/g{context["generation"]}-{kind}-{stamp}')
    require(not output.is_relative_to(Path(context['run'])), 'Study output must be outside the training run')
    output.mkdir(parents=True, exist_ok=False)
    (output / 'table.txt').write_text(table, encoding='utf-8')
    write_json(output / 'summary.json', dict(context, kind=kind, groups={
        group: {key: value for key, value in summary.items() if key not in ('header', 'lines')}
        for group, summary in groups.items()
    }))
    print(table, end='')
    print(f'Results: {output}')


def compare_roots(sampler, rows, probes, targets, compare, scales, lanes):
    positions = {group: iter(values) for group, values in rows.items()}
    valid = {group: [] for group in rows}
    attempts = Counter()
    by_generation = Counter()
    with ThreadPoolExecutor(max_workers=lanes) as pool:
        while True:
            pending = [islice(positions[group], targets[group] - len(valid[group])) for group in rows]
            batch = list(interleave(pending))
            if not batch:
                break
            cases = list(prepare_origins(sampler, batch))
            work = {pool.submit(compare, probes, case, scales): index for index, case in enumerate(cases)}
            previous = sum(attempts.values())
            try:
                results = [None] * len(cases)
                for done, task in enumerate(as_completed(work), 1):
                    results[work[task]] = task.result()
                    if done == 1 or done % 25 == 0 or done == len(cases):
                        print(f'Finished {previous + done} positions', flush=True)
            except BaseException:
                probes.stop.set()
                for task in work:
                    task.cancel()
                raise
            for (group, row, _), result in zip(cases, results, strict=True):
                attempts[group] += 1
                if result is not None:
                    valid[group].append(result)
                    by_generation[row['teacher']['generation'], group] += 1
    return valid, attempts, by_generation


def main(kind, default_scales, compare, summarize, *, candidate_n, candidate_choices=None,
         default_targets=TARGETS, default_weight=1, default_run=RUN, reference_n=REF_N):
    parser = argparse.ArgumentParser(description=f'Offline {kind} search C_scale study with a K{K}/{reference_n} reference')
    parser.add_argument('--candidate-n', type=int, choices=candidate_choices, default=candidate_n,
                        help=f'Candidate search trajectories with requested K={K} (default: {candidate_n})')
    parser.add_argument('--run', default=default_run, help=f'Training run (default: {default_run})')
    parser.add_argument('--generation', type=int, default=os.getenv('GEN'),
                        help='Frozen checkpoint (default: GEN or the latest committed generation in the run)')
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument('--collected-generation', '--collected-generations', type=int, nargs='+',
                         help=f'Archived source generations to pool (default: the {SOURCE_ITERATIONS} iterations before the checkpoint)')
    sources.add_argument('--recent-iterations', type=int,
                         help='Pool positions from this many iterations before the run\'s latest commit')
    parser.add_argument('--lanes', type=int, default=int(os.getenv('LANES', str(DEFAULT_LANES))),
                        help=f'Concurrent CPU workers (default: {DEFAULT_LANES} or LANES)')
    parser.add_argument('--ref-scale', type=float, choices=(0.1, 1.0), default=float(os.getenv('REF_SCALE', '0.1')))
    weight_help = '1 if the checkpoint has a search head, otherwise 0' if default_weight is None else str(default_weight)
    parser.add_argument('--w', type=float, default=default_weight,
                        help=f'Search head weight from 0 to 1 in steps of 0.01, applied to both searches '
                             f'(default: {weight_help})')
    parser.add_argument('--normal-positions', type=int, default=default_targets['normal'],
                        help=f'Normal position target (default: {default_targets["normal"]})')
    parser.add_argument('--cotton-positions', type=int, default=default_targets['cotton'],
                        help=f'Cotton position target, or 0 to skip cotton (default: {default_targets["cotton"]})')
    parser.add_argument('--limit', type=int, default=os.getenv('LIMIT'),
                        help='Cap the combined normal/cotton position targets, or 0 for all available positions')
    parser.add_argument('--scales', type=float, nargs='+', default=default_scales)
    parser.add_argument('--sampler', default=os.getenv('BRASS_NATIVE_WORKER'))
    parser.add_argument('--toolchain', default='1.99.1')
    args = parser.parse_args()
    if args.w is not None:
        try:
            binding(args.w)
        except ValueError:
            parser.error('--w must be between 0 and 1 in steps of 0.01.')
    candidate_n = args.candidate_n
    if candidate_choices is None and not 8 <= candidate_n <= 4096:
        parser.error('--candidate-n must be between 8 and 4096.')
    compare = partial(compare, candidate_n=candidate_n)
    run = project_path(ROOT, args.run)
    state = read_json(run / 'state.json')
    if args.generation is None:
        args.generation = state['iteration']
    if args.recent_iterations is not None:
        if not 1 <= args.recent_iterations <= state['iteration']:
            parser.error('--recent-iterations must be positive and within the committed run.')
        referenced = list(range(state['iteration'] - args.recent_iterations, state['iteration']))
    elif args.collected_generation is not None:
        referenced = sorted(args.collected_generation)
    else:
        referenced = list(range(args.generation - SOURCE_ITERATIONS, args.generation))
    if not (0 <= args.generation <= state['iteration']
            and len(set(referenced)) == len(referenced) and all(0 <= g < state['iteration'] for g in referenced)
            and args.lanes > 0 and (args.limit is None or args.limit >= 0)
            and args.normal_positions > 0 and args.cotton_positions >= 0
            and args.ref_scale in (0.1, 1.0)
            and len(set(args.scales)) == len(args.scales) and all(0 < scale <= 1 for scale in args.scales)):
        parser.error('Use distinct committed source generations, valid lane/position counts, and distinct C_scale values in (0, 1].')

    import torch
    from brass_ai.learning.checkpoint import load_checkpoint

    entry = model_checkpoint(state, args.generation)
    incoming = [generation_entry(state, generation) for generation in referenced]
    torch.set_num_threads(2)
    model, raw = load_checkpoint(checked_checkpoint(entry))
    model.eval()
    require(raw['step'] == args.generation and raw['model_id'] == entry['model_id'],
            'Loaded checkpoint does not match the committed generation')
    has_search_head = hasattr(model, 'search_value_head')
    if args.w is None:
        args.w = float(has_search_head)
    if args.w > 0 and not has_search_head:
        parser.error('This checkpoint has no search value head. Use --w 0.')
    saved = raw['training'].get('search_value') or {}
    job = diagnostic_job(state['signature']['config'], state, entry, saved or state.get('search_value', {}),
                         raw['training'].get('utility_calibration'), weight=args.w)
    receipts = value_receipts(saved)
    if args.generation != state['iteration'] and not set(referenced).issubset(r['generation'] for r in receipts):
        # The latest resume checkpoint owns receipts for positions collected after
        # the tested weights. Map its tensors without loading a second model.
        latest = generation_entry(state, state['iteration'])
        latest_raw = torch.load(checked_checkpoint(latest), map_location='cpu', weights_only=True, mmap=True)
        receipts = [*receipts, *value_receipts(latest_raw['training'].get('search_value') or {})]
        receipts = list({receipt['file']: receipt for receipt in receipts}.values())
        del latest_raw
    rows, source_counts = pooled_roots(run, incoming, receipts, job['expected']['reward_id'])
    targets = sample_targets(rows, args.limit, dict(normal=args.normal_positions, cotton=args.cotton_positions))
    build = lab_cpu_runtime.resolve(ROOT)
    core = build['teacher_execution_core']
    lab_cpu_runtime.raise_open_file_limit()
    cap_seconds = max(reference_n, candidate_n) * lab_cpu_runtime.COUNT_CAP_PER_TRAJECTORY_NS / 1e9
    lab_teacher.COUNT_TURN_SECONDS = max(lab_teacher.COUNT_TURN_SECONDS, cap_seconds + 30)
    sources = ', '.join(f'g{generation}' for generation in referenced)
    print(f'g{args.generation} | {sources} positions | targets {targets} | '
          f'{args.lanes} lanes | w={args.w:g} | reference K{K}/{reference_n} C_scale={args.ref_scale:g} | '
          f'candidate K{K}/{candidate_n} | '
          f'opening T={STUDY_OPENING["temperature"]:g}',
          flush=True)

    with TemporaryDirectory(prefix='brass-policy-c-scale-', dir=ROOT / 'artifacts',
                            ignore_cleanup_errors=os.name == 'nt') as directory:
        scratch = Path(directory)
        sampler = Path(args.sampler).resolve() if args.sampler else ROOT / 'native/target/release' / (
            'brass-ai-worker.exe' if os.name == 'nt' else 'brass-ai-worker')
        if not sampler.is_file() and not args.sampler:
            sampler = build_binary(ROOT / 'native/Cargo.toml', scratch / 'sampler', 'brass-ai-worker', args.toolchain)
        require(sampler.is_file(), f'Missing native position sampler: {sampler}')
        bundle = lab_cpu_models.bundle_directory(lab_cpu_models.bundle_root(ROOT), entry['model_id'], has_search_head)
        manifest = bundle / 'manifest.json'
        if not manifest.is_file():
            manifest = scratch / 'model/manifest.json'
            lab_cpu_models.export_bundle(model, manifest.parent, search_delta=has_search_head)
        binary = study_worker(runtime_path(build['teacher']['path']), scratch, args.toolchain, core)
        inference = dict(contract=lab_cpu_runtime.CONTRACT,
                         runtime=dict(path=str(runtime_path(build['runtime']['path'])), sha256=build['runtime']['sha256']),
                         bundle=dict(manifest=str(manifest), sha256=sha(manifest)))
        del raw, model
        probes = Probes(binary, core, job, inference, args.ref_scale, Event(), reference_n=reference_n,
                        fast_n=candidate_n if kind == 'short' else SHORT_N)
        results, attempts, by_generation = compare_roots(sampler, rows, probes, targets, compare, args.scales, args.lanes)
        worker_sha = sha(binary)

    results['total'] = [*results['normal'], *results['cotton']]
    attempts['total'] = sum(attempts.values())
    targets['total'] = sum(targets.values())
    groups = {}
    sampled_groups = [group for group in GROUPS[1:] if targets[group]]
    for group in ('total', *sampled_groups):
        valid = results[group]
        groups[group] = dict(roots=attempts[group], valid=len(valid), requested=targets[group], **summarize(valid, args.scales))
        if len(valid) < targets[group]:
            print(f'{group}: {len(valid)}/{targets[group]} requested valid positions after exhausting the archived roots', flush=True)
    source_valid = {generation: {group: by_generation[generation, group] for group in sampled_groups}
                    for generation in referenced}
    print('Valid positions by source iteration')
    for generation, counts in source_valid.items():
        print(f'  {generation}  ' + ' '.join(f'{group}={count}' for group, count in counts.items()))
    source_context = dict(collected_generations=referenced, source_positions=source_counts,
                          source_valid_positions=source_valid)
    if len(referenced) == 1:
        source_context['collected_generation'] = referenced[0]
    print_and_save(kind, dict(run=str(run), generation=args.generation, **source_context,
                              checkpoint=entry, w=args.w, k=K, ref_scale=args.ref_scale, ref_n=reference_n,
                              candidate_n=candidate_n, method='native-scale-sweep', game_opening=STUDY_OPENING,
                              lanes=args.lanes, scales=args.scales, worker_sha256=worker_sha, core_sha256=core),
                   groups)
    require(groups['total']['valid'], 'No complete, supported reference pairs')
