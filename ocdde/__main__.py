"""Command-line entry point for ocdde."""

import argparse
import json
import sys
from collections.abc import Sequence
from contextlib import contextmanager, redirect_stdout
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import analysis
from .affinity import predict_affinity
from .api import LEGACY_TASKS, run
from .parallel import parallel_sampler
from .prediction import DDE, TASKS
from .sampling import DEFAULT_DEVICE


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


def _device_options(parser):
    parser.add_argument(
        "--device", default=DEFAULT_DEVICE, help="flagos, flagos:N or cpu (default: %(default)s)"
    )
    parser.add_argument("--sp-size", type=int, default=1, help="Sequence parallel grid width")


@contextmanager
def _source(args):
    if args.sp_size == 1:
        yield {"checkpoint": args.checkpoint}
    else:
        with parallel_sampler(args.checkpoint, device=args.device, sp_size=args.sp_size) as model:
            yield {"model": model} if model is not None else None


def _run(mode, argv):
    tasks = {"predict": TASKS, "analysis": analysis.TASKS, "run": LEGACY_TASKS}[mode]
    if argv == ["--list"]:
        return _list(tasks)
    parser = argparse.ArgumentParser(prog=f"ocdde {mode}")
    parser.set_defaults(mode=mode)
    parser.add_argument(
        "task", choices=sorted(tasks.keys() | TASKS.keys() if mode == "run" else tasks)
    )
    parser.add_argument(
        "input",
        nargs="?" if mode == "predict" else None,
        help="Input JSON object, or - for standard input",
    )
    if mode == "predict":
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
    if mode != "analysis":
        parser.add_argument("--checkpoint", "--ckpt", type=Path)
        _device_options(parser)
        parser.add_argument("--num-samples", type=int)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    try:
        if mode == "analysis":
            result = analysis.run(args.task, seed=args.seed, **_fields(args))
        else:
            with redirect_stdout(sys.stderr), _source(args) as source:
                if source is None:
                    return
                values = _fields(args)
                options = dict(
                    **source, device=args.device, num_samples=args.num_samples, seed=args.seed
                )
                if mode == "predict":
                    result = DDE(**options).predict(args.task, **values)
                else:
                    result = run(args.task, **options, **values)
        print(json.dumps(result, allow_nan=False, default=_encode))
    except (ValueError, TypeError, KeyError, OSError, ImportError, RuntimeError) as exc:
        parser.error(str(exc))


def main(argv: Sequence[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv == ["--list"]:
        return _list(TASKS)
    if argv and argv[0] in ("predict", "analysis", "run"):
        return _run(argv[0], argv[1:])
    if not argv or argv[0] in ("--help", "-h"):
        print(
            "ocdde predict TASK [request.json | - | --seq SEQ ...] [options]\n"
            "ocdde analysis TASK request.json|- [--seed SEED]\n"
            "ocdde run TASK request.json|- [options]  (compatibility)\n"
            "Use ocdde --list or ocdde analysis --list to see tasks.\n"
            "Use ocdde predict --help for prediction options."
        )
        return
    parser = argparse.ArgumentParser(
        prog="ocdde",
        epilog="Use ocdde --list for all tasks and ocdde run --help for JSON inputs.",
        description="Rank related ligands on one protein. A lone ligand yields geometry only.",
    )
    parser.add_argument("--sequence", "--seq", required=True, help="Protein sequence")
    parser.add_argument(
        "--ligand",
        "--smiles",
        action="append",
        required=True,
        help="SMILES. Repeat for a relative affinity ranking",
    )
    parser.add_argument(
        "--checkpoint", "--ckpt", type=Path, required=True, help="Local OC2 weights"
    )
    parser.add_argument(
        "--num-samples", type=int, default=1000, help="Frames per ligand (default 1000)"
    )
    parser.add_argument("--seed", type=int, default=42)
    _device_options(parser)
    args = parser.parse_args(argv)
    try:
        # Device plugins may print diagnostics during lazy initialization.
        with redirect_stdout(sys.stderr), _source(args) as source:
            if source is None:
                return
            results = predict_affinity(
                args.sequence,
                args.ligand,
                **source,
                device=args.device,
                num_samples=args.num_samples,
                seed=args.seed,
            )
    except (ValueError, ImportError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    report = {
        "mode": "relative_potency" if len(results) > 1 else "geometry_only",
        "num_samples": args.num_samples,
        "seed": args.seed,
        "results": [asdict(result) for result in results],
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
