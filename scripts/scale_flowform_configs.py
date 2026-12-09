"""Safely create scaled copies of the FlowForm research configurations.

This developer utility never edits its inputs.  It validates every selected
configuration, scales only spatial quantities, and writes each output
atomically into an explicit output directory.  Angles, frequency, SNR,
sample counts, and other non-spatial settings are intentionally unchanged.
"""

from __future__ import annotations

import argparse
import copy
from metaclaw_core import yaml_io
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


DEFAULT_SCALE = 0.5
MIN_SCALE = 1e-6
MAX_SCALE = 1e6
MAX_CONFIG_BYTES = 4 * 1024 * 1024

CONFIG_NAMES = (
    "flowform_example.yaml",
    "flowform_example_hard.yaml",
    "flowform_example_hard_deep.yaml",
    "flowform_example_map2d.yaml",
    "flowform_example_map3d.yaml",
    "flowform_complex_map2d.yaml",
    "flowform_complex_map3d.yaml",
)


class ConfigScaleError(ValueError):
    """Raised when a FlowForm configuration cannot be scaled safely."""


def _finite_number(value: Any, label: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigScaleError(f"{label} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        raise ConfigScaleError(f"{label} must be finite")
    if positive and number <= 0.0:
        raise ConfigScaleError(f"{label} must be greater than zero")
    return number


def _scale_factor(value: Any) -> float:
    factor = _finite_number(value, "scale", positive=True)
    if factor < MIN_SCALE or factor > MAX_SCALE:
        raise ConfigScaleError(
            f"scale must be between {MIN_SCALE:g} and {MAX_SCALE:g}"
        )
    return factor


def _scaled_number(
    value: Any,
    factor: float,
    label: str,
    *,
    positive: bool = False,
    nonnegative: bool = False,
) -> float:
    number = _finite_number(value, label, positive=positive)
    if nonnegative and number < 0.0:
        raise ConfigScaleError(f"{label} must not be negative")
    scaled = number * factor
    if not math.isfinite(scaled):
        raise ConfigScaleError(f"scaled {label} must be finite")
    return scaled


def _scale_vector(
    value: Any,
    factor: float,
    label: str,
    *,
    dimensions: int,
) -> list[float]:
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes, bytearray))
        or len(value) != dimensions
    ):
        raise ConfigScaleError(f"{label} must contain exactly {dimensions} numbers")
    return [
        _scaled_number(component, factor, f"{label}[{index}]")
        for index, component in enumerate(value)
    ]


def _scale_positive_field(container: dict[str, Any], key: str, factor: float, label: str) -> None:
    if key in container:
        container[key] = _scaled_number(container[key], factor, label, positive=True)


def _scale_finite_field(container: dict[str, Any], key: str, factor: float, label: str) -> None:
    if key in container:
        container[key] = _scaled_number(container[key], factor, label)


def _scale_nonnegative_field(
    container: dict[str, Any], key: str, factor: float, label: str
) -> None:
    if key in container:
        container[key] = _scaled_number(
            container[key], factor, label, nonnegative=True
        )


def scale_config(config: Mapping[str, Any], factor: float = DEFAULT_SCALE) -> dict[str, Any]:
    """Return a validated, deep-copied configuration scaled by ``factor``.

    Unknown fields are preserved.  Known spatial fields are type-checked before
    scaling so malformed research inputs cannot be silently normalized.
    """

    if not isinstance(config, Mapping):
        raise ConfigScaleError("configuration root must be a YAML object")
    safe_factor = _scale_factor(factor)
    scaled: dict[str, Any] = copy.deepcopy(dict(config))

    if "ap_position" in scaled:
        scaled["ap_position"] = _scale_vector(
            scaled["ap_position"], safe_factor, "ap_position", dimensions=3
        )

    if "user_locations" in scaled:
        users = scaled["user_locations"]
        if not isinstance(users, list):
            raise ConfigScaleError("user_locations must be an array")
        scaled["user_locations"] = [
            _scale_vector(user, safe_factor, f"user_locations[{index}]", dimensions=3)
            for index, user in enumerate(users)
        ]

    if "candidate_mts" in scaled:
        candidates = scaled["candidate_mts"]
        if not isinstance(candidates, list):
            raise ConfigScaleError("candidate_mts must be an array")
        for index, candidate in enumerate(candidates):
            if not isinstance(candidate, dict):
                raise ConfigScaleError(f"candidate_mts[{index}] must be an object")
            if "position" in candidate:
                candidate["position"] = _scale_vector(
                    candidate["position"],
                    safe_factor,
                    f"candidate_mts[{index}].position",
                    dimensions=3,
                )
            for key in ("element_spacing_m", "height_step_m"):
                _scale_positive_field(
                    candidate,
                    key,
                    safe_factor,
                    f"candidate_mts[{index}].{key}",
                )

    _scale_finite_field(scaled, "mts_height_m", safe_factor, "mts_height_m")
    for key in (
        "mts_stride_m",
        "free_placement_stride_m",
        "major_chain_terminate_dist_m",
    ):
        _scale_positive_field(scaled, key, safe_factor, key)

    if "map2d" in scaled:
        map2d = scaled["map2d"]
        if not isinstance(map2d, dict):
            raise ConfigScaleError("map2d must be an object")
        external_sources = [key for key in ("image", "dxf", "cad") if key in map2d]
        if external_sources:
            raise ConfigScaleError(
                "map2d external assets are not supported because copying the config "
                "would change relative asset resolution; use inline occupancy"
            )
        if "occupancy" not in map2d:
            raise ConfigScaleError("map2d must use inline occupancy")
        _scale_positive_field(map2d, "scale_m_per_px", safe_factor, "map2d.scale_m_per_px")
        _scale_positive_field(map2d, "wall_thickness_m", safe_factor, "map2d.wall_thickness_m")
        _scale_nonnegative_field(map2d, "padding_m", safe_factor, "map2d.padding_m")
        _scale_positive_field(map2d, "line_width_m", safe_factor, "map2d.line_width_m")
        if "origin" in map2d:
            map2d["origin"] = _scale_vector(
                map2d["origin"], safe_factor, "map2d.origin", dimensions=2
            )

    if "map3d" in scaled:
        map3d = scaled["map3d"]
        if not isinstance(map3d, dict):
            raise ConfigScaleError("map3d must be an object")
        external_sources = [key for key in ("cad", "obj", "yaml", "json") if key in map3d]
        if external_sources:
            raise ConfigScaleError(
                "map3d external assets are not supported by the config-only scaler; "
                "use inline boxes"
            )
        if "boxes" not in map3d:
            raise ConfigScaleError("map3d must use inline boxes")
        _scale_positive_field(map3d, "voxel_m", safe_factor, "map3d.voxel_m")
        boxes = map3d.get("boxes", [])
        if not isinstance(boxes, list):
            raise ConfigScaleError("map3d.boxes must be an array")
        for index, box in enumerate(boxes):
            if not isinstance(box, dict):
                raise ConfigScaleError(f"map3d.boxes[{index}] must be an object")
            if "min" not in box or "max" not in box:
                raise ConfigScaleError(f"map3d.boxes[{index}] must define min and max")
            minimum = _scale_vector(
                box["min"], safe_factor, f"map3d.boxes[{index}].min", dimensions=3
            )
            maximum = _scale_vector(
                box["max"], safe_factor, f"map3d.boxes[{index}].max", dimensions=3
            )
            if any(high <= low for low, high in zip(minimum, maximum)):
                raise ConfigScaleError(
                    f"map3d.boxes[{index}] max must exceed min on every axis"
                )
            box["min"] = minimum
            box["max"] = maximum

    if "interference_sources" in scaled:
        sources = scaled["interference_sources"]
        if not isinstance(sources, list):
            raise ConfigScaleError("interference_sources must be an array")
        for index, source in enumerate(sources):
            if not isinstance(source, dict):
                raise ConfigScaleError(f"interference_sources[{index}] must be an object")
            if "position" not in source:
                raise ConfigScaleError(f"interference_sources[{index}] must define position")
            source["position"] = _scale_vector(
                source["position"],
                safe_factor,
                f"interference_sources[{index}].position",
                dimensions=3,
            )

    return scaled


def _regular_json_file(path: Path) -> Path:
    try:
        metadata = path.lstat()
    except FileNotFoundError as exc:
        raise ConfigScaleError(f"input configuration does not exist: {path}") from exc
    if path.is_symlink() or not path.is_file():
        raise ConfigScaleError(f"input configuration must be a regular non-link file: {path}")
    if metadata.st_size > MAX_CONFIG_BYTES:
        raise ConfigScaleError(
            f"input configuration exceeds {MAX_CONFIG_BYTES} bytes: {path}"
        )
    return path.resolve(strict=True)


def _load_config(path: Path) -> dict[str, Any]:
    def reject_constant(token: str) -> None:
        raise ConfigScaleError(f"non-standard YAML constant is forbidden: {token}")

    def reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        document: dict[str, Any] = {}
        for key, value in pairs:
            if key in document:
                raise ConfigScaleError(f"duplicate YAML key is forbidden: {key}")
            document[key] = value
        return document

    try:
        content = path.read_text(encoding="utf-8")
        parsed = yaml_io.loads(content, max_bytes=MAX_CONFIG_BYTES)
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise ConfigScaleError(f"input configuration is not valid UTF-8 YAML: {path}") from exc
    if not isinstance(parsed, dict):
        raise ConfigScaleError(f"configuration root must be a YAML object: {path}")
    return parsed


def _atomic_write(path: Path, content: str, *, overwrite: bool) -> None:
    """Publish fully-written UTF-8 content without exposing a partial file."""

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        if overwrite:
            os.replace(temporary, path)
        else:
            # The hard-link operation is an atomic create-if-absent because the
            # temporary file lives on the same filesystem as the destination.
            os.link(temporary, path)
            temporary.unlink()
    finally:
        temporary.unlink(missing_ok=True)


def scale_config_files(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    factor: float = DEFAULT_SCALE,
    names: Sequence[str] = CONFIG_NAMES,
    overwrite: bool = False,
) -> list[Path]:
    """Validate all inputs, then atomically write scaled copies.

    No output is written until every selected input has parsed and scaled
    successfully.  Existing output files require explicit ``overwrite=True``.
    """

    safe_factor = _scale_factor(factor)
    requested_source_root = Path(input_dir).expanduser()
    if requested_source_root.is_symlink():
        raise ConfigScaleError(
            f"input directory must be a regular non-link directory: {requested_source_root}"
        )
    source_root = requested_source_root.resolve(strict=True)
    if not source_root.is_dir():
        raise ConfigScaleError(f"input directory must be a regular directory: {source_root}")

    requested_destination_root = Path(output_dir).expanduser()
    if requested_destination_root.is_symlink():
        raise ConfigScaleError(
            f"output directory must be a regular non-link directory: {requested_destination_root}"
        )
    destination_root = requested_destination_root.resolve(strict=False)
    if destination_root == source_root:
        raise ConfigScaleError("output directory must differ from input directory")
    if destination_root.exists() and (
        destination_root.is_symlink() or not destination_root.is_dir()
    ):
        raise ConfigScaleError(
            f"output directory must be a regular non-link directory: {destination_root}"
        )

    selected_names = list(names)
    if not selected_names:
        raise ConfigScaleError("at least one configuration must be selected")
    if len(set(selected_names)) != len(selected_names):
        raise ConfigScaleError("configuration names must be unique")
    unsupported = [name for name in selected_names if name not in CONFIG_NAMES]
    if unsupported:
        raise ConfigScaleError(f"unsupported configuration name: {unsupported[0]}")

    prepared: list[tuple[Path, str]] = []
    for name in selected_names:
        source = _regular_json_file(source_root / name)
        target = destination_root / name
        if target.resolve(strict=False) == source:
            raise ConfigScaleError(f"refusing to overwrite input configuration: {source}")
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise ConfigScaleError(f"output must be a regular non-link file: {target}")
        if target.exists() and not overwrite:
            raise ConfigScaleError(f"output already exists (use --overwrite): {target}")
        scaled = scale_config(_load_config(source), safe_factor)
        prepared.append(
            (
                target,
                yaml_io.dumps(scaled, sort_keys=True, max_bytes=MAX_CONFIG_BYTES) + "\n",
            )
        )

    destination_root.mkdir(parents=True, exist_ok=True)
    if destination_root.is_symlink() or not destination_root.is_dir():
        raise ConfigScaleError(
            f"output directory must be a regular non-link directory: {destination_root}"
        )

    written: list[Path] = []
    for target, content in prepared:
        try:
            _atomic_write(target, content, overwrite=overwrite)
        except FileExistsError as exc:
            raise ConfigScaleError(f"output appeared during write: {target}") from exc
        written.append(target)
    return written


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Create validated, scaled copies of FlowForm research configs."
    )
    parser.add_argument("--input-dir", required=True, help="Directory containing source configs.")
    parser.add_argument("--output-dir", required=True, help="Explicit destination directory.")
    parser.add_argument("--scale", type=float, default=DEFAULT_SCALE)
    parser.add_argument(
        "--config",
        action="append",
        choices=CONFIG_NAMES,
        dest="configs",
        help="Config basename to scale; repeat as needed (default: all).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing output files; source files are never replaced.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        written = scale_config_files(
            args.input_dir,
            args.output_dir,
            factor=args.scale,
            names=args.configs or CONFIG_NAMES,
            overwrite=args.overwrite,
        )
    except (ConfigScaleError, OSError) as exc:
        parser.error(str(exc))
    for path in written:
        print(f"wrote scaled research config: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
