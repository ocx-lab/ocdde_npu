"""Command-line entry point for ocdde."""

import argparse
import json
import sys
from collections.abc import Sequence
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from . import analysis


def _encode(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unhandled value type {type(value).__name__}")


def _list(tasks):
    for name, description in tasks.items():
        print(f"{name:25} {description.splitlines()[0]}")


def _fields(args):
    if args.mode == "predict":
        settings = {
            name: getattr(args, name)
            for name in ("count", "validate", "method", "min_valid_frames")
            if getattr(args, name) is not None
        }
        flags = args.seq or args.ligand or args.variant or settings
        if args.input is not None and flags:
            raise ValueError("Provide either a JSON request or task flags")
        if args.input is None:
            data = settings
            if args.task in ("target_screening", "contact_screening"):
                data["sequences"] = args.seq
            elif args.task == "conformational_response":
                if len(args.seq) != 2:
                    raise ValueError("Supply --seq twice, first A and then B")
                data["seq_a"], data["seq_b"] = args.seq
            else:
                if len(args.seq) != 1:
                    raise ValueError("Supply one --seq")
                data["seq"] = args.seq[0]
            if args.ligand:
                if args.task in ("affinity", "hit_screening", "ligand_comparison"):
                    data["ligands"] = args.ligand
                elif len(args.ligand) == 1:
                    data["ligand"] = args.ligand[0]
                else:
                    raise ValueError("Supply one ligand")
            if args.variant:
                data["variants"] = args.variant
            return data
    values = json.loads(
        sys.stdin.read() if args.input == "-" else Path(args.input).read_text(encoding="utf-8")
    )
    if not isinstance(values, dict):
        raise ValueError("Expected a JSON object")
    return values


def _execution_flags(parser):
    from .sampling import DEFAULT_DEVICE

    parser.add_argument(
        "--device",
        default=DEFAULT_DEVICE,
        help="flagos, flagos:N, cpu or cuda (default: %(default)s)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        help="OC2 tile width in tokens for stages that support chunking. "
        "FlagOS fused attention still uses the whole local tile.",
    )
    parser.add_argument(
        "--online-qkv", action="store_true", help="Requires --chunk-size, unavailable on FlagOS"
    )
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Compile OC2 attention. Enabled by default on CUDA, unavailable on FlagOS.",
    )


def _run(mode, argv):
    if mode == "analysis":
        tasks = analysis.TASKS
    else:
        from .prediction import DDE, TASKS

        tasks = TASKS
    if argv == ["--list"]:
        return _list(tasks)
    parser = argparse.ArgumentParser(prog=f"ocdde {mode}")
    parser.set_defaults(mode=mode)
    parser.add_argument("task", choices=sorted(tasks))
    parser.add_argument(
        "input",
        nargs="?" if mode == "predict" else None,
        help="Input JSON object, or - for standard input",
    )
    if mode == "predict":
        parser.add_argument(
            "--include-metadata",
            action="store_true",
            help="Include run settings and package fingerprints",
        )
        parser.add_argument(
            "--seq", action="append", default=[], help="Sequence, repeat for a panel or comparison"
        )
        parser.add_argument(
            "--ligand", action="append", default=[], help="SMILES, repeat for a ligand panel"
        )
        parser.add_argument("--count", type=int, help="Maximum representatives or sites")
        parser.add_argument(
            "--validate", action="store_true", default=None, help="Check docking representatives"
        )
        parser.add_argument("--method", help="Pocket or affinity scoring method")
        parser.add_argument(
            "--min-valid-frames", type=int, help="Minimum retained frames for screening"
        )
        parser.add_argument(
            "--variant",
            action="append",
            default=[],
            help="Full sequence or substitutions, repeat for a panel",
        )
        _execution_flags(parser)
        parser.add_argument("--checkpoint", "--ckpt", type=Path)
        parser.add_argument("--a3m", type=Path, help="Optional alignment for one sequence")
        parser.add_argument("--num-samples", type=int)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    try:
        values = _fields(args)
        if mode == "analysis":
            result = analysis.run(args.task, seed=args.seed, **values)
        else:
            if args.a3m is not None:
                if "a3m" in values:
                    raise ValueError("Supply a3m once, in JSON or with --a3m")
                values["a3m"] = args.a3m
            options = dict(
                checkpoint=args.checkpoint,
                compile=args.compile,
                chunk_size=args.chunk_size,
                online_qkv=args.online_qkv,
                device=args.device,
                num_samples=args.num_samples,
                seed=args.seed,
            )
            # Torch-FL may print device diagnostics during lazy model loading.
            with redirect_stdout(sys.stderr):
                result = DDE(**options).predict(
                    args.task, include_metadata=args.include_metadata, **values
                )
        print(json.dumps(result, allow_nan=False, default=_encode))
    except (ValueError, TypeError, KeyError, OSError, ImportError, RuntimeError) as exc:
        parser.error(str(exc))


def main(argv: Sequence[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv == ["--list"]:
        return _run("predict", argv)
    parser = argparse.ArgumentParser(
        prog="ocdde",
        description="Use ocdde predict --list or ocdde analysis --list to see tasks.",
    )
    parser.add_argument("mode", choices=("predict", "analysis"))
    if not argv:
        parser.print_help()
        return
    mode = parser.parse_args(argv[:1]).mode
    return _run(mode, argv[1:])


if __name__ == "__main__":
    main()
