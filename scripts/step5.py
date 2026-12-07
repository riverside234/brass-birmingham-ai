"""Lab-root entry point for Step 5 self-play, search distillation and meta-RL."""
import os
from pathlib import Path
import sys


def _limit_default_gpu(argv):
    # Do this before importing Torch: checkpoint RNG capture also enumerates
    # visible GPUs. The normal one-GPU path must not initialize idle devices.
    # An explicit inference override retains the caller's logical GPU indices.
    # A shell prefix on the recovery/config command in an && chain does not
    # reach the later training command. Offer a training-launcher option that
    # is applied before importing any module that can initialize CUDA.
    import argparse
    parser=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    parser.add_argument('--cuda-visible-devices')
    args,_=parser.parse_known_args(argv)
    if args.cuda_visible_devices is not None:
        visible=args.cuda_visible_devices
        if visible and (any(not token or token!=token.strip() for token in visible.split(','))):
            parser.error('--cuda-visible-devices expects comma-separated GPU ordinals or UUIDs without spaces')
        os.environ['CUDA_VISIBLE_DEVICES']=visible
    flags=[arg.split('=',1)[0] for arg in argv if arg.startswith('--')]
    if not any('--inference-devices'.startswith(flag) for flag in flags):
        visible=os.environ.get('CUDA_VISIBLE_DEVICES','0')
        os.environ['CUDA_VISIBLE_DEVICES']=visible.split(',',1)[0]


def main():
    # Pin cwd before importing multiprocessing: Linux can unlink the launch
    # directory, making later spawn fail in os.getcwd(). __file__ is absolute
    # on supported Python versions; chdir before resolve() consults the old cwd.
    # CLI artifact/config paths still resolve against the explicit --root.
    root = Path(__file__).parent.parent
    os.chdir(root)
    sys.path.insert(0, str(root.resolve() / 'src'))
    _limit_default_gpu(sys.argv[1:])
    from brass_ai.step5.cli import main as run
    # g6547: SIGTERM/SIGHUP stop like Ctrl-C, and a stopped or finished trainer that does not exit within a minute
    # (a blocked worker join) writes its thread stacks and is ended, so it never keeps its GPU memory.
    from brass_ai.step5.exit_guard import guarded
    guarded(run)
    # g9114: a command that returned leaves no frozen heap to the interpreter's shutdown, which never frees frozen
    # cycles (onnxsim's nanobind types then reported "leaked"). Not after an exception or a stop: guarded re-raises.
    from brass_ai.recovery.collection_gc import thaw
    thawed = thaw()
    if thawed is not None:
        freed = thawed['unreachable']
        print(f'Exit: the iteration GC policy was still in force; unfroze {thawed["frozen_objects"]} objects and one '
              f'full pass freed {"an unknown number of" if freed is None else freed} cyclic objects in '
              f'{thawed["seconds"]:.1f} s', flush=True)


if __name__ == '__main__':
    main()
