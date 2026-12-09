"""Command-line interface for dataset generation, validation, and durable jobs."""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

if __package__:
    from .comsol_runner import ComsolDatasetRunner, SimulationCase
    from .dataset import DistillationDataset
    from .resources import ResourceAssignment, ResourceInventory, ResourcePlanner
    from .scheduler import (
        BackgroundJobManager,
        DOEGenerator,
        ParameterSpec,
        SimulationScheduler,
        supervise_job,
    )
else:  # Allow the detached supervisor to invoke this file directly.
    python_root = Path(__file__).resolve().parents[2]
    if str(python_root) not in sys.path:
        sys.path.insert(0, str(python_root))
    from simulation.distillation.comsol_runner import ComsolDatasetRunner, SimulationCase
    from simulation.distillation.dataset import DistillationDataset
    from simulation.distillation.resources import ResourceAssignment, ResourceInventory, ResourcePlanner
    from simulation.distillation.scheduler import (
        BackgroundJobManager,
        DOEGenerator,
        ParameterSpec,
        SimulationScheduler,
        supervise_job,
    )


from metaclaw_core import yaml_io


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="metaclaw-dataset",
        description="COMSOL distillation dataset and background-job operations",
    )
    subcommands = parser.add_subparsers(dest="command", required=True)

    inventory = subcommands.add_parser("inventory", help="Print read-only resource inventory")
    inventory.add_argument("--no-torch", action="store_true")

    summary = subcommands.add_parser("summary", help="Print dataset manifest summary")
    summary.add_argument("--root", required=True)

    validate = subcommands.add_parser("validate", help="Validate all shard checksums and indexes")
    validate.add_argument("--root", required=True)

    splits = subcommands.add_parser("splits", help="Build geometry-grouped data splits")
    splits.add_argument("--root", required=True)
    splits.add_argument("--train", type=float, default=0.8)
    splits.add_argument("--validation", type=float, default=0.1)
    splits.add_argument("--test", type=float, default=0.1)
    splits.add_argument("--seed", type=int, default=0)
    splits.add_argument("--group-key", default="geometry_family")

    doe = subcommands.add_parser("doe", help="Generate deterministic DOE points as YAML")
    doe.add_argument("--specs", required=True, help="YAML file containing ParameterSpec mappings")
    doe.add_argument("--method", choices=("sobol", "lhs", "boundary"), required=True)
    doe.add_argument("--count", type=int, default=0)
    doe.add_argument("--seed", type=int, default=0)
    doe.add_argument("--max-corners", type=int, default=256)

    generate = subcommands.add_parser(
        "generate", help="Run YAML cases through a strict backend callable"
    )
    generate.add_argument("--cases", required=True)
    generate.add_argument("--backend", required=True, help="Import path module:callable")
    generate.add_argument("--dataset-root", required=True)
    generate.add_argument("--work-root", required=True)
    generate.add_argument("--shard-capacity", type=int, default=64)
    generate.add_argument("--license-slots", type=int, required=True)
    generate.add_argument(
        "--cpus-per-job",
        type=int,
        default=8,
        help="Defaults to the measured safe/fast value on this Windows host",
    )
    generate.add_argument("--reserve-cpus", type=int)
    generate.add_argument("--memory-per-job-bytes", type=int)
    generate.add_argument("--scratch-dir")
    generate.add_argument("--gpu", action="store_true")
    generate.add_argument(
        "--comsol-gpu-supported",
        action="store_true",
        help="Require explicit external capability evidence; COMSOL 6.2 does not qualify",
    )
    generate.add_argument("--allow-unverified-windows-affinity", action="store_true")

    jobs = subcommands.add_parser("jobs", help="Manage durable hidden background jobs")
    job_commands = jobs.add_subparsers(dest="job_command", required=True)
    job_launch = job_commands.add_parser("launch")
    job_launch.add_argument("--root", required=True)
    job_launch.add_argument("--cwd", required=True)
    job_launch.add_argument("--cpus", type=int, default=8)
    job_launch.add_argument("--cpu-ids")
    job_launch.add_argument("--gpu-ids", default="")
    job_launch.add_argument("--memory-limit-bytes", type=int)
    job_launch.add_argument("--scratch-dir")
    job_launch.add_argument("--resume-command-yaml")
    job_launch.add_argument("target_command", nargs=argparse.REMAINDER)

    for name in ("status", "cancel", "resume"):
        subparser = job_commands.add_parser(name)
        subparser.add_argument("--root", required=True)
        subparser.add_argument("--job-id", required=True)
    job_list = job_commands.add_parser("list")
    job_list.add_argument("--root", required=True)
    job_list.add_argument("--no-refresh", action="store_true")

    supervisor = subcommands.add_parser("_supervise-job", help=argparse.SUPPRESS)
    supervisor.add_argument("--manifest", required=True)
    supervisor.add_argument("--launch-nonce", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "_supervise-job":
        return supervise_job(args.manifest, args.launch_nonce)
    try:
        if args.command == "inventory":
            inventory = ResourceInventory.capture(include_torch=not args.no_torch)
            payload = inventory.to_dict()
            payload["recommended_scratch"] = inventory.recommended_scratch()
            _print_yaml(payload)
            return 0
        if args.command == "summary":
            dataset = DistillationDataset(args.root, create=False)
            _print_yaml(dataset.manifest_summary())
            return 0
        if args.command == "validate":
            dataset = DistillationDataset(args.root, create=False)
            report = dataset.validate_integrity()
            _print_yaml(report.to_dict())
            return 0 if report.ok else 2
        if args.command == "splits":
            dataset = DistillationDataset(args.root, create=False)
            value = dataset.build_grouped_splits(
                {
                    "train": args.train,
                    "validation": args.validation,
                    "test": args.test,
                },
                seed=args.seed,
                group_key=args.group_key,
            )
            _print_yaml(value)
            return 0
        if args.command == "doe":
            specs_value = yaml_io.read_yaml(args.specs)
            if not isinstance(specs_value, list):
                raise ValueError("DOE specs file must contain a YAML list")
            specs = [
                ParameterSpec(
                    name=str(item["name"]),
                    lower=float(item["lower"]),
                    upper=float(item["upper"]),
                    scale=str(item.get("scale", "linear")),
                    dtype=str(item.get("dtype", "float")),
                    unit=str(item["unit"]) if item.get("unit") else None,
                    boundary_values=tuple(float(value) for value in item.get("boundary_values", [])),
                )
                for item in specs_value
            ]
            generator = DOEGenerator(specs, seed=args.seed)
            if args.method == "sobol":
                points = generator.sobol(args.count)
            elif args.method == "lhs":
                points = generator.latin_hypercube(args.count)
            else:
                points = generator.boundary_cases(max_corners=args.max_corners)
            _print_yaml({"count": len(points), "points": [item.to_dict() for item in points]})
            return 0
        if args.command == "generate":
            return _generate(args)
        if args.command == "jobs":
            return _jobs(args)
        raise RuntimeError(f"Unsupported command {args.command}")
    except BaseException as exc:
        _print_yaml(
            {"success": False, "error": f"{type(exc).__name__}: {exc}"},
            stream=sys.stderr,
        )
        return 2


def _generate(args: argparse.Namespace) -> int:
    backend = _load_callable(args.backend)
    cases = [SimulationCase.from_mapping(item) for item in _read_case_records(Path(args.cases))]
    dataset = DistillationDataset(
        args.dataset_root, shard_capacity=args.shard_capacity, create=True
    )
    inventory = ResourceInventory.capture(include_torch=False)
    planner = ResourcePlanner(inventory)
    assignments = planner.plan(
        cpus_per_job=args.cpus_per_job,
        license_slots=args.license_slots,
        reserve_logical_cpus=args.reserve_cpus,
        memory_per_job_bytes=args.memory_per_job_bytes,
        gpu_requested=args.gpu,
        comsol_gpu_supported=args.comsol_gpu_supported,
        scratch_dir=args.scratch_dir,
        allow_unverified_windows_affinity=args.allow_unverified_windows_affinity,
    )
    runner = ComsolDatasetRunner(backend, dataset, args.work_root)
    report = SimulationScheduler(runner, assignments).run(cases)
    payload = report.to_dict()
    payload["dataset"] = dataset.manifest_summary()
    payload["resource_assignments"] = [item.to_dict() for item in assignments]
    _print_yaml(payload)
    return 0 if report.failed == 0 else 2


def _jobs(args: argparse.Namespace) -> int:
    manager = BackgroundJobManager(args.root)
    if args.job_command == "launch":
        command = list(args.target_command)
        if command and command[0] == "--":
            command = command[1:]
        if not command:
            raise ValueError("jobs launch requires a target command after --")
        if args.cpu_ids:
            cpu_ids = _parse_ids(args.cpu_ids)
        else:
            inventory = ResourceInventory.capture(include_torch=False)
            cpu_ids = tuple(range(min(max(args.cpus, 1), inventory.cpu_logical)))
        assignment = ResourceAssignment(
            cpu_ids=cpu_ids,
            gpu_ids=_parse_ids(args.gpu_ids),
            memory_limit_bytes=args.memory_limit_bytes,
            scratch_dir=args.scratch_dir,
            label="background-job",
        )
        resume_command = (
            yaml_io.loads(args.resume_command_yaml)
            if args.resume_command_yaml
            else command
        )
        manifest = manager.launch(
            command,
            working_directory=args.cwd,
            resource_assignment=assignment,
            resume_command=resume_command,
        )
    elif args.job_command == "status":
        manifest = manager.status(args.job_id)
    elif args.job_command == "list":
        _print_yaml({"jobs": manager.list(refresh=not args.no_refresh)})
        return 0
    elif args.job_command == "cancel":
        manifest = manager.cancel(args.job_id)
    elif args.job_command == "resume":
        manifest = manager.resume(args.job_id)
    else:
        raise RuntimeError(f"Unsupported jobs command {args.job_command}")
    _print_yaml(manifest)
    return 0


def _load_callable(import_path: str) -> Callable[..., Mapping[str, Any]]:
    module_name, separator, attribute = import_path.partition(":")
    if not separator or not module_name or not attribute:
        raise ValueError("backend must use module:callable syntax")
    value: Any = importlib.import_module(module_name)
    for component in attribute.split("."):
        value = getattr(value, component)
    if not callable(value):
        raise TypeError(f"Imported backend {import_path} is not callable")
    return value


def _read_case_records(path: Path) -> list[Mapping[str, Any]]:
    if path.suffix.lower() == ".jsonl":
        raise ValueError("fresh cases require a YAML document or stream; original JSONL is read-only evidence")
    if not path.is_file() or path.is_symlink() or path.stat().st_size > yaml_io.MAX_BYTES:
        raise ValueError("cases must be a bounded regular YAML file")
    with path.open("rb") as stream:
        documents = yaml_io.load_all(stream.read(yaml_io.MAX_BYTES + 1))
    if len(documents) == 1 and isinstance(documents[0], Mapping) and "cases" in documents[0]:
        value = documents[0]["cases"]
    elif len(documents) == 1 and isinstance(documents[0], list):
        value = documents[0]
    else:
        value = documents
    if not isinstance(value, list) or not all(isinstance(item, Mapping) for item in value):
        raise ValueError("Cases YAML must be a list, a cases mapping or a stream of case mappings")
    return value


def _parse_ids(value: str) -> tuple[int, ...]:
    if not value.strip():
        return ()
    result = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if len(result) != len(set(result)) or any(item < 0 for item in result):
        raise ValueError("resource IDs must be unique nonnegative integers")
    return result


def _print_yaml(value: Any, *, stream: Any = None) -> None:
    print(yaml_io.dumps(value, sort_keys=True), file=sys.stdout if stream is None else stream, end="")


if __name__ == "__main__":
    raise SystemExit(main())
