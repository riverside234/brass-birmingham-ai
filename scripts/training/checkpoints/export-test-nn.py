"""Export NN test checkpoints, with read-only utility validation by default.

Checkpoint bytes travel as bounded Git-friendly parts. After pulling, --restore
verifies the bundle and rebuilds checkpoint.pt, which stays ignored by Git.
Settled buffer receipts (training.<name>.buffer.retired) are dropped from the
exported copy and replaced by their count; see slim_bundle.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import tempfile
import zipfile


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_RUN = 'artifacts/step5/joint7-v11-2-grouped-lr-critic'
DEFAULT_IL_RUN = 'artifacts/step5/features4-v11-2-batch7-il'
FORMAT = 'migration-test-nn/1.0.0'
POINTER = 'migration-test-nn-selection/1.0.0'
SLIMMED = 'test-nn-retired-receipts-dropped/1.0.0'
CHUNK = 1024 * 1024
RATED_GENERATION = re.compile(r'generation-([0-9]{6,})')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def normalize_selection(value):
    if value in ('latest', 'best', 'both', 'IL') or RATED_GENERATION.fullmatch(value):
        return value
    if match := re.fullmatch(r'g([0-9]{1,6})', value):
        return f'generation-{int(match[1]):06d}'
    raise ValueError('choose latest, best, both, IL, gNNNN or generation-NNNNNN')


def below(root, name):
    root = Path(root).resolve()
    path = Path(name)
    require('..' not in path.parts, f'Parent traversal is not allowed: {name}')
    path = path if path.is_absolute() else root / path
    require(path != root and path.is_relative_to(root), f'Path outside root: {name}')
    for item in (path, *path.parents):
        if item == root:
            break
        try:
            info = item.lstat()
        except FileNotFoundError:
            continue
        require(not stat.S_ISLNK(info.st_mode) and not getattr(info, 'st_file_attributes', 0) & 0x400,
                f'Linked paths are not supported: {item}')
    require(path.resolve().is_relative_to(root), f'Resolved path outside root: {name}')
    return path


def encode(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')


def read(path):
    return json.loads(Path(path).read_bytes().decode('utf-8-sig'))


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def receipt(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(CHUNK):
            checksum.update(block)
    return dict(bytes=Path(path).stat().st_size, sha256=checksum.hexdigest())


def git_info(root):
    def command(*args):
        try:
            result = subprocess.run(['git', '-C', str(root), *args], capture_output=True,
                                    text=True, encoding='utf-8', errors='replace', timeout=15)
            return result.stdout.strip() if result.returncode == 0 else None
        except (OSError, subprocess.TimeoutExpired):
            return None
    return dict(commit=command('rev-parse', 'HEAD'),
                tracked_changes=command('status', '--porcelain=v1', '--untracked-files=no'),
                scope='Exporter checkout; checkpoint source identity remains in state.signature')


def find_run(root, name=None, *, choice='latest'):
    if choice == 'IL':
        return below(root, name or DEFAULT_IL_RUN)
    if name:
        return below(root, name)
    rated = RATED_GENERATION.fullmatch(choice) is not None
    preferred = below(root, DEFAULT_RUN)
    if not rated and (preferred / 'state.json').is_file():
        return preferred
    candidates = []
    for path in sorted((root / 'artifacts/step5').glob('*/state.json')):
        state = read(below(root, path))
        if rated:
            matches = state.get('ratings', {}).get('agents', {}).get(choice, {}).get('kind') == 'model'
        else:
            matches = state.get('history') or state.get('last')
        if matches:
            candidates.append(path.parent)
    if rated:
        require(candidates, f'No run records {choice} as a committed rated checkpoint. Check --run.')
    require(len(candidates) == 1,
            'Cannot choose a unique run; pass --run. Candidates: ' +
            ', '.join(str(p.relative_to(root)) for p in candidates))
    return below(root, candidates[0])


def selections(state, choice):
    choice = normalize_selection(choice)
    labels = ('latest', 'best') if choice == 'both' else (choice,)
    result = {}
    for label in labels:
        if label == 'IL':
            if state.get('contract') == 'completed-il-critic-upgrade/1.0.0':
                entry, reason = state.get('candidate'), 'recorded upgraded IL candidate'
            else:
                require(str(state.get('signature', {}).get('format', '')).startswith('bc-training/'),
                        'IL selection requires an imitation run or a completed IL critic upgrade')
                entry, reason = state.get('best'), 'recorded IL best (validation loss)'
        elif label == 'latest':
            history = state.get('history')
            entry = history[-1] if history else state.get('last')
            reason = 'committed history[-1]' if history else 'committed last'
        elif match := RATED_GENERATION.fullmatch(label):
            agent = state.get('ratings', {}).get('agents', {}).get(label, {})
            entry = agent.get('checkpoint')
            require(agent.get('kind') == 'model' and isinstance(entry, dict),
                    f'No committed rated checkpoint for {label} in the selected run')
            require(entry.get('generation') == int(match[1]),
                    f'{label}: checkpoint generation differs from rating registry')
            reason = f'committed rating checkpoint {label}'
        elif state.get('best'):
            entry, reason = state['best'], 'recorded best'
        elif state.get('champion'):
            entry, reason = state['champion'], 'accepted champion'
        else:
            active = (state.get('policy_anchor') or {}).get('active') or {}
            entry, reason = active.get('checkpoint'), 'qualified policy anchor (not a global best claim)'
        require(isinstance(entry, dict),
                'No committed IL candidate/best checkpoint.' if label == 'IL' else
                f'No committed {label} checkpoint. Use --select latest if no best/anchor exists.')
        require(isinstance(entry.get('path'), str) and entry['path'].endswith('.pt'),
                f'{label}: checkpoint must be a recorded .pt file, not a temporary file')
        require(isinstance(entry.get('sha256'), str) and
                re.fullmatch('[0-9a-fA-F]{64}', entry['sha256']), f'{label}: missing checkpoint SHA-256')
        if label == 'latest' and state.get('history') and 'iteration' in state:
            require(entry.get('generation') == state['iteration'],
                    'Latest checkpoint generation differs from committed state.iteration')
        result[label] = dict(entry=entry, reason=reason)
    return result


def checkpoint_path(root, run, entry):
    name = Path(entry['path'])
    # Self-play receipts are project-relative; IL best/last are run-relative.
    base = root if name.is_absolute() or (name.parts and name.parts[0] == 'artifacts') else run
    path = below(root, base / name)
    require(path.is_relative_to(run), 'Checkpoint must belong to the selected run')
    require(path.is_file(), f'Committed checkpoint missing: {path}')
    return path


def verify_bundle(bundle):
    bundle = Path(bundle).resolve()
    manifest = read(below(bundle, 'manifest.json'))
    require(manifest.get('format') == FORMAT, f'Unknown bundle format: {bundle}')
    require(manifest['checkpoint']['path'] == 'checkpoint.pt', 'Unexpected restored filename')
    checksum = hashlib.sha256()
    size = 0
    names = set()
    require(manifest.get('parts'), 'Bundle has no checkpoint parts')
    for part in manifest['parts']:
        require(part['path'] not in names and
                re.fullmatch(r'checkpoint\.pt\.part\d{4,}', part['path']), 'Invalid/duplicate part name')
        names.add(part['path'])
        path = below(bundle, part['path'])
        individual = hashlib.sha256()
        count = 0
        with path.open('rb') as stream:
            while block := stream.read(CHUNK):
                individual.update(block)
                checksum.update(block)
                count += len(block)
        require(count == part['bytes'] and individual.hexdigest() == part['sha256'],
                f'Checkpoint part missing/changed: {path}')
        size += count
    require(size == manifest['checkpoint']['bytes'] and
            checksum.hexdigest() == manifest['checkpoint']['sha256'], 'Combined checkpoint hash differs')
    for item in manifest['metadata']:
        path = below(bundle, item['path'])
        require(receipt(path) == {k: item[k] for k in ('bytes', 'sha256')},
                f'Metadata hash differs: {path}')
    require(digest((bundle / 'state.json').read_bytes()) == manifest['state_sha256'], 'State snapshot differs')
    # A validated bundle's parent is the recorded checkpoint, or its slimmed copy.
    parent = manifest['recorded_checkpoint']['sha256'].lower()
    if 'slimmed' in manifest:
        slim = manifest['slimmed']
        require(slim.get('contract') == SLIMMED and slim['source_checkpoint_sha256'] == parent and
                manifest['derived_checkpoint']['model_id'] == manifest['recorded_checkpoint'].get('model_id'),
                'Slimmed checkpoint source differs')
        parent = slim['checkpoint_sha256']
        if 'calibration' not in manifest:
            require(manifest['derived_checkpoint']['sha256'] == parent == manifest['checkpoint']['sha256'],
                    'Slimmed checkpoint identity differs')
    if 'calibration' in manifest:
        proof = manifest['calibration']
        report = read(below(bundle, 'calibration.json'))
        require(proof.get('ready') is True and report.get('ready') is True and
                report['calibration_receipt'].get('ready') is True,
                'Calibrated bundle does not have a passed utility receipt')
        require(proof['request_id'] == report['request_id'] and
                proof['source_checkpoint_sha256'] == report['source_checkpoint_sha256'] == parent,
                'Calibration parent/request differs')
        require(manifest['derived_checkpoint']['sha256'] == manifest['checkpoint']['sha256'] and
                manifest['derived_checkpoint']['model_id'] == report['exported_model_id'],
                'Calibrated checkpoint identity differs')
        if proof.get('mode') == 'read-only-validation':
            require(report['completed'] is True and proof['weights_unchanged'] is True and
                    report['calibration_receipt']['steps'] == 0 and
                    report['calibration_receipt']['mode'] == 'read-only-validation' and
                    report['checks']['weights_unchanged'] is True and
                    report['source_model_id'] == report['exported_model_id'] ==
                    manifest['recorded_checkpoint']['model_id'], 'Read-only validation identity differs')
    return manifest


def make_bundle(root, output, run, raw_state, state, entry, source, part_bytes, *,
                extra_files=None, provenance=None, config=None):
    run_name = re.sub('[^A-Za-z0-9_.-]', '-', run.name)[:64]
    run_ref = run.relative_to(root).as_posix()
    state_hash = digest(raw_state)
    generation = entry.get('generation', entry.get('epoch', state.get('epoch', 'unknown')))
    name = f'{run_name}-{digest(run_ref.encode())[:8]}-g{generation}-{entry["sha256"][:12]}-{state_hash[:12]}'
    bundle = below(output, name)
    if bundle.exists():
        manifest = verify_bundle(bundle)
        require(manifest['source_run'] == run_ref and manifest['state_sha256'] == state_hash and
                manifest['checkpoint']['sha256'] == entry['sha256'].lower(), 'Existing bundle identity differs')
        if provenance:
            require(all(manifest.get(k) == value for k, value in provenance.items()),
                    'Existing calibrated bundle provenance differs')
        return bundle
    stage = Path(tempfile.mkdtemp(prefix='.staging-', dir=output))
    try:
        parts, checksum, total = [], hashlib.sha256(), 0
        with source.open('rb') as stream:
            while True:
                block = stream.read(min(CHUNK, part_bytes))
                if not block:
                    break
                part = stage / f'checkpoint.pt.part{len(parts) + 1:04d}'
                part_hash, count = hashlib.sha256(), 0
                with part.open('xb') as target:
                    while block:
                        target.write(block)
                        part_hash.update(block)
                        checksum.update(block)
                        count += len(block)
                        total += len(block)
                        if count == part_bytes:
                            break
                        block = stream.read(min(CHUNK, part_bytes - count))
                parts.append(dict(path=part.name, bytes=count, sha256=part_hash.hexdigest()))
        require(total > 0 and checksum.hexdigest() == entry['sha256'].lower(),
                'Checkpoint hash differs from captured committed state; nothing published. '
                'Retry if training retention advanced during copying.')
        (stage / 'state.json').write_bytes(raw_state)
        if config is None:
            config = state.get('signature', {}).get('config', state.get('config'))
        require(isinstance(config, dict), 'No effective run config in captured state')
        (stage / 'config.json').write_bytes(encode(config))
        (stage / 'source.json').write_bytes(encode(git_info(root)))
        metadata_names = ['state.json', 'config.json', 'source.json']
        for relative, origin in (extra_files or {}).items():
            require(relative not in metadata_names and relative != 'manifest.json', 'Duplicate bundle metadata')
            target = below(stage, relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(below(root, origin), target)
            metadata_names.append(relative)
        manifest = dict(format=FORMAT, created_utc=datetime.now(timezone.utc).isoformat(),
                        source_run=run_ref, committed_generation=state.get('iteration'),
                        state_sha256=state_hash, recorded_checkpoint=entry,
                        checkpoint=dict(path='checkpoint.pt', bytes=total, sha256=checksum.hexdigest()),
                        parts=parts, metadata=[dict(path=p, **receipt(stage / p)) for p in metadata_names],
                        config_scope='Source run at snapshot time; checkpoint.model_config and reward '
                                     'are authoritative for an older best/anchor. Not a resume bundle.')
        if provenance:
            manifest.update(provenance)
        (stage / 'manifest.json').write_bytes(encode(manifest))
        verify_bundle(stage)
        require(not bundle.exists(), f'Bundle appeared concurrently; retry: {bundle}')
        stage.rename(bundle)
        return bundle
    finally:
        if stage.exists():
            # Only our newly created staging directory, never an existing bundle/run.
            require(stage.parent.resolve() == output.resolve() and stage.name.startswith('.staging-')
                    and not stage.is_symlink(), 'Unsafe staging cleanup target')
            shutil.rmtree(stage)


def mentions_retired(path):
    """A torch checkpoint is a zip whose pickle names every dict key. Without the
    key there is nothing to drop and the export stays a standard-library byte copy."""
    if not zipfile.is_zipfile(path):
        return False
    with zipfile.ZipFile(path) as archive:
        return any(b'retired' in archive.read(name) for name in archive.namelist() if name.endswith('data.pkl'))


def drop_retired(training):
    """Each training.<name>.buffer keeps live receipts, plus a retired list of every
    receipt it ever settled: 162,956 search-value and 6,051 teacher receipts (55 of
    93 MB) at g11170. Only a resume reads them, and a test bundle is not one."""
    kept, dropped = dict(training), {}
    for name, value in training.items():
        buffer = value.get('buffer') if isinstance(value, dict) else None
        if isinstance(buffer, dict) and isinstance(buffer.get('retired'), list) and buffer['retired']:
            rest = {key: item for key, item in buffer.items() if key != 'retired'}
            kept[name] = dict(value, buffer=dict(rest, retired_count=len(buffer['retired'])))
            dropped[name] = len(buffer['retired'])
    return kept, dropped


def slim_bundle(root, output, run, raw_state, state, entry, source, part_bytes, *, config=None, origin=None):
    """Export the recorded checkpoint without settled buffer receipts. Returns the
    bundle and its derived entry, or None as the entry when there was nothing to drop.
    Every other value (weights, model ID, optimizer, RNG, metadata) is kept and checked."""
    try:
        import torch
    except ImportError as error:
        raise ValueError('This checkpoint carries retired buffer receipts; dropping them needs PyTorch. '
                         'Export from the lab training environment.') from error

    def same(a, b):
        if isinstance(a, torch.Tensor):
            return isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
        if isinstance(a, dict):
            return isinstance(b, dict) and list(a) == list(b) and all(same(a[k], b[k]) for k in a)
        if isinstance(a, (list, tuple)):
            return type(a) is type(b) and len(a) == len(b) and all(map(same, a, b))
        return type(a) is type(b) and (a == b or a != a and b != b)

    stage = Path(tempfile.mkdtemp(prefix='.staging-slim-', dir=output))
    try:
        # Copy first, so a retention change cannot alter the file between hashing and loading.
        copy, checksum = stage / 'recorded.pt', hashlib.sha256()
        with source.open('rb') as reader, copy.open('xb') as writer:
            while block := reader.read(CHUNK):
                writer.write(block)
                checksum.update(block)
        require(checksum.hexdigest() == entry['sha256'].lower(),
                'Checkpoint hash differs from captured committed state; nothing published. '
                'Retry if training retention advanced during copying.')
        raw = torch.load(copy, map_location='cpu', weights_only=True)
        training, dropped = drop_retired(raw.get('training') or {})
        if not dropped:
            return make_bundle(root, output, run, raw_state, state, entry, copy, part_bytes, config=config), None
        payload = dict(raw, training=training)
        slim = stage / 'checkpoint.pt'
        torch.save(payload, slim)
        require(same(torch.load(slim, map_location='cpu', weights_only=True), payload),
                'Slimmed checkpoint differs beyond the dropped receipts')
        derived = dict(path='checkpoint.pt', generation=entry.get('generation'), model_id=entry.get('model_id'),
                       sha256=receipt(slim)['sha256'], derived=True)
        record = dict(contract=SLIMMED, source_checkpoint_sha256=entry['sha256'].lower(),
                      source_bytes=receipt(copy)['bytes'], checkpoint_sha256=derived['sha256'],
                      retired_receipts_dropped=dropped, **(origin or {}))
        bundle = make_bundle(root, output, run, raw_state, state, derived, slim, part_bytes, config=config,
                             provenance=dict(recorded_checkpoint=entry, derived_checkpoint=derived, slimmed=record))
        return bundle, derived
    finally:
        require(stage.parent.resolve() == output.resolve() and stage.name.startswith('.staging-slim-')
                and not stage.is_symlink(), 'Unsafe staging cleanup target')
        shutil.rmtree(stage)


def write_pointer(output, label, bundle, entry, reason):
    target = below(output, label + '.json')
    if target.exists():
        old = read(target)
        require(old.get('format') == POINTER and old.get('selection') == label,
                f'Refusing to replace an unrelated file: {target}')
    pointer = dict(format=POINTER, selection=label, selection_reason=reason,
                   bundle=bundle.relative_to(output).as_posix(),
                   generation=entry.get('generation'), model_id=entry.get('model_id'),
                   checkpoint_sha256=entry['sha256'].lower(),
                   manifest_sha256=receipt(bundle / 'manifest.json')['sha256'])
    descriptor, temporary = tempfile.mkstemp(prefix='.' + label + '-', suffix='.tmp', dir=output)
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(encode(pointer))
        os.replace(temporary, target)
    finally:
        Path(temporary).unlink(missing_ok=True)


def calibrate_bundle(root, bundle, options, label, part_bytes):
    # Restoration and byte-copy exports keep working without PyTorch.
    import importlib.util
    spec = importlib.util.spec_from_file_location('_test_nn_calibration',
                                                Path(__file__).with_name('test_nn_calibration.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.prepare(root, bundle, options, label, part_bytes=part_bytes)


def capture_selection(root, run, choice):
    run = find_run(root, run, choice=choice)
    name = 'upgrade.json' if choice == 'IL' and (run / 'upgrade.json').is_file() else 'state.json'
    snapshot = below(root, run / name)
    raw_state = snapshot.read_bytes()
    state = json.loads(raw_state.decode('utf-8-sig'))
    selected = selections(state, choice)
    for value in selected.values():
        value['source'] = checkpoint_path(root, run, value['entry'])
    return snapshot, raw_state, state, selected


def export(root, run=None, choice='latest', *, part_bytes=48 * CHUNK, calibration=None):
    root = Path(root).resolve()
    require(0 < part_bytes <= 48 * CHUNK, 'Part size must be 1 byte to 48 MiB')
    choice = normalize_selection(choice)
    snapshot, raw_state, state, selected = capture_selection(root, run, choice)
    run = snapshot.parent
    config = provenance = None
    if choice == 'IL':
        # Base IL has no utility head. Preserve its original checkpoint bytes.
        calibration = None
        config = dict(architecture=state['architecture']) if snapshot.name == 'upgrade.json' else state['signature']
        provenance = dict(source_state_path=snapshot.relative_to(root).as_posix(),
                          config_scope='IL architecture/upgrade or training signature from source_state_path; '
                                       'checkpoint.model_config is authoritative. Not a resume bundle.')
    output = below(root, 'test_nn')
    output.mkdir(exist_ok=True)
    bundles, made = {}, {}
    for label, value in selected.items():
        key = value['entry']['sha256'].lower()
        if key not in made:
            # IL keeps its original bytes; it has no training buffers.
            if choice != 'IL' and mentions_retired(value['source']):
                made[key] = slim_bundle(root, output, run, raw_state, state, value['entry'], value['source'],
                                        part_bytes, config=config)
            else:
                made[key] = make_bundle(root, output, run, raw_state, state, value['entry'], value['source'],
                                        part_bytes, config=config, provenance=provenance), None
        bundles[label], derived = made[key]
        if derived is not None:
            selected[label] = dict(entry=derived, reason=value['reason'] + '; retired buffer receipts dropped')
    if calibration is not None:
        completed = {}
        for label, bundle in list(bundles.items()):
            if bundle not in completed:
                completed[bundle] = calibrate_bundle(root, bundle, calibration, label, part_bytes)
            bundles[label], derived = completed[bundle]
            selected[label] = dict(entry=derived,
                                   reason=selected[label]['reason'] + '; read-only utility validation; weights unchanged')
    # Publish selections only after every requested checkpoint has passed verification.
    for label, value in selected.items():
        write_pointer(output, label, bundles[label], value['entry'], value['reason'])
    # Validation copies the parent bundle; drop parents no pointer refers to.
    if calibration is not None:
        referenced = set()
        for path in output.glob('*.json'):
            try:
                pointer = read(path)
            except (ValueError, OSError):
                continue
            if isinstance(pointer, dict) and pointer.get('format') == POINTER and 'bundle' in pointer:
                referenced.add((output / pointer['bundle']).resolve())
        for parent, _ in made.values():
            parent = Path(parent).resolve()
            if parent not in referenced and parent.parent == output.resolve() and parent.is_dir():
                shutil.rmtree(parent)
                print(f'Removed unvalidated parent bundle: {parent.name}')
    return bundles


def materialize(root, label, *, restore=True):
    label = normalize_selection(label)
    output = below(Path(root).resolve(), 'test_nn')
    pointer = read(below(output, label + '.json'))
    require(pointer.get('format') == POINTER and pointer.get('selection') == label,
            'Unknown selection pointer')
    bundle = below(output, pointer['bundle'])
    require(receipt(bundle / 'manifest.json')['sha256'] == pointer['manifest_sha256'],
            'Selection manifest hash differs')
    manifest = verify_bundle(bundle)
    require(manifest['checkpoint']['sha256'] == pointer['checkpoint_sha256'], 'Selection checkpoint differs')
    target = below(bundle, 'checkpoint.pt')
    expected = {k: manifest['checkpoint'][k] for k in ('bytes', 'sha256')}
    if target.exists():
        require(receipt(target) == expected, f'Restored checkpoint changed: {target}')
    elif restore:
        descriptor, temporary = tempfile.mkstemp(prefix='.checkpoint-', suffix='.tmp', dir=bundle)
        try:
            with os.fdopen(descriptor, 'wb') as stream:
                for part in manifest['parts']:
                    with below(bundle, part['path']).open('rb') as source:
                        shutil.copyfileobj(source, stream, CHUNK)
            require(receipt(temporary) == expected, 'Restored checkpoint hash differs')
            os.replace(temporary, target)
        finally:
            Path(temporary).unlink(missing_ok=True)
    return target


def selection_argument(value):
    try:
        return normalize_selection(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--run', help='Project-relative run. Rated selections look for a unique run with the checkpoint. '
                                    'Other selections default to the v11.2 self-play run or the v11.2 IL run.')
    parser.add_argument('--select', type=selection_argument, default='latest',
                        metavar='{latest,best,both,IL,gNNNN,generation-NNNNNN}',
                        help='Select a committed checkpoint. Use gNNNN or generation-NNNNNN for a rated checkpoint. '
                             'IL selects the upgraded IL candidate or recorded IL best by byte copy.')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--restore', action='store_true', help='After Git pull: verify and reconstruct checkpoint.pt')
    mode.add_argument('--verify', action='store_true', help='Verify exported bytes without creating checkpoints')
    mode.add_argument('--check-source', action='store_true',
                      help='Check the selected committed source file and SHA-256 without exporting')
    parser.add_argument('--part-mib', type=int, default=48, choices=range(1, 49), metavar='1..48')
    parser.add_argument('--no-utility-validation', '--no-calibrate', action='store_true',
                        help='Byte-copy only; does not issue a new utility readiness receipt')
    parser.add_argument('--validation-games', '--calibration-games', type=int, default=4,
                        help='Independent complete games for read-only metrics; no fitting (default: 4)')
    parser.add_argument('--validation-rows-per-game', '--calibration-rows-per-game', type=int, default=128)
    parser.add_argument('--validation-seed', '--calibration-seed', type=int, default=1700000000)
    parser.add_argument('--validation-device', '--calibration-device', choices=('cpu', 'cuda', 'cuda:0'), default='cpu')
    parser.add_argument('--validation-threads', '--calibration-threads', type=int, default=1)
    parser.add_argument('--validation-host', '--calibration-host',
                        help='Existing prepared rules host; no runtime installation is performed')
    args = parser.parse_args()
    try:
        if args.restore or args.verify:
            require(not args.run, '--run is only used when checking or exporting the lab source')
            for label in (('latest', 'best') if args.select == 'both' else (args.select,)):
                path = materialize(args.root, label, restore=args.restore)
                print(f'{label}: {path}' if args.restore else f'{label}: verified')
        elif args.check_source:
            _, _, _, selected = capture_selection(args.root.resolve(), args.run, args.select)
            for label, value in selected.items():
                path = value['source']
                actual = receipt(path)
                require(actual['bytes'] > 0 and actual['sha256'] == value['entry']['sha256'].lower(),
                        f'{label}: source checkpoint hash differs from committed state: {path}')
                print(f"{label}: {path} ({actual['bytes']} bytes, SHA-256 {actual['sha256']})")
        else:
            calibration = None if args.no_utility_validation else dict(
                games=args.validation_games, rows_per_game=args.validation_rows_per_game, seed=args.validation_seed,
                device=args.validation_device, threads=args.validation_threads, host=args.validation_host)
            for label, bundle in export(args.root, args.run, args.select,
                                       part_bytes=args.part_mib * CHUNK, calibration=calibration).items():
                print(f'{label}: {bundle}')
            if args.select == 'IL':
                print('IL: original checkpoint bytes preserved; utility validation skipped (no utility head).')
            print('Prepared test_nn/. Commit and push it on the lab, then pull locally and run:')
            print(f'python scripts/training/checkpoints/export-test-nn.py --restore --select {args.select}')
    except (ValueError, OSError, KeyError, TypeError, RuntimeError, ImportError, json.JSONDecodeError) as error:
        parser.exit(1, f'export-test-nn: {error}\n')


if __name__ == '__main__':
    main()
