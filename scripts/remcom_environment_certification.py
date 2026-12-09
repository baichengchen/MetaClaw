"""Retain and re-verify read-only Wireless InSite qualification evidence.

This command inventories explicit Wireless InSite fixture roots and the current
``wibatch.exe`` identity.  It never launches Wireless InSite, checks out a
license, or claims that a model or result is scientifically valid.  It does not
qualify Remcom XFdtd or ``xfsolver.exe``.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import ctypes.wintypes
import hashlib
try:
    from scripts import yaml_data as yaml_io
except ImportError:
    import yaml_data as yaml_io
import os
import secrets
import stat
import sys
import tempfile
from pathlib import Path
from typing import Iterator, Mapping, Sequence


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SIMULATION_ROOT = REPOSITORY_ROOT / "python" / "simulation"
if str(SIMULATION_ROOT) not in sys.path:
    sys.path.insert(0, str(SIMULATION_ROOT))

from remcom_wireless_insite import (  # noqa: E402
    WirelessInSiteError,
    WirelessInSiteInstallation,
    WirelessInSiteValidationError,
    discover_wireless_insite,
    doctor_wireless_insite,
)
from validation.remcom_fixture_inventory import (  # noqa: E402
    inventory_wireless_insite_fixtures,
    verify_inventory_report,
)


WIRELESS_INSITE_ENVIRONMENT_EVIDENCE_SCHEMA = (
    "metaclaw.remcom-wireless-insite-environment-qualification/v2"
)
# Backward-compatible import name. The serialized schema is intentionally
# Wireless InSite-specific so it cannot be mistaken for XFdtd qualification.
ENVIRONMENT_EVIDENCE_SCHEMA = WIRELESS_INSITE_ENVIRONMENT_EVIDENCE_SCHEMA
MAX_EXPLICIT_ROOTS = 64
EVIDENCE_LIMITATIONS = (
    "license_checkout_not_verified",
    "solver_execution_not_verified",
    "result_semantics_not_verified",
    "scientific_validity_not_verified",
)


def _is_reparse_point(metadata: os.stat_result) -> bool:
    return bool(
        getattr(metadata, "st_file_attributes", 0)
        & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    )


def _require_absolute(path: Path, label: str) -> Path:
    requested = Path(path)
    if not requested.is_absolute():
        raise WirelessInSiteValidationError(f"{label} must be an absolute path")
    if any(ord(character) < 32 for character in os.fspath(requested)):
        raise WirelessInSiteValidationError(
            f"{label} must not contain control characters"
        )
    if any(part in {".", ".."} for part in requested.parts[1:]):
        raise WirelessInSiteValidationError(
            f"{label} must not contain dot or parent traversal components"
        )
    return requested


def _directory_identity(path: Path) -> tuple[int, int]:
    metadata = path.stat(follow_symlinks=False)
    return (metadata.st_dev, metadata.st_ino)


def _validate_existing_directory_chain(directory: Path) -> tuple[Path, ...]:
    """Return a regular, existing directory chain suitable for pinning."""

    requested = _require_absolute(directory, "environment evidence directory")
    if requested == Path(requested.anchor):
        raise WirelessInSiteValidationError(
            "environment evidence directory must be a dedicated subdirectory, "
            "not a filesystem root"
        )
    chain: list[Path] = []
    current = Path(requested.anchor)
    chain.append(current)
    for part in requested.parts[1:]:
        current /= part
        chain.append(current)
    for component in chain:
        try:
            metadata = component.stat(follow_symlinks=False)
        except OSError as exc:
            raise WirelessInSiteValidationError(
                "environment evidence directory must already exist as a dedicated "
                f"regular directory: {requested}"
            ) from exc
        if (
            component.is_symlink()
            or _is_reparse_point(metadata)
            or not stat.S_ISDIR(metadata.st_mode)
        ):
            raise WirelessInSiteValidationError(
                "environment evidence directory must not traverse a symbolic link "
                "or reparse point"
            )
    return tuple(chain)


class _PinnedEvidenceDirectory:
    """Keep an evidence-directory chain stable for a bounded write transaction."""

    def __init__(
        self,
        directory: Path,
        chain: tuple[Path, ...],
        identities: tuple[tuple[int, int], ...],
        *,
        windows_handles: tuple[int, ...] = (),
        posix_fds: tuple[int, ...] = (),
    ) -> None:
        self.directory = directory
        self.chain = chain
        self.identities = identities
        self.windows_handles = windows_handles
        self.posix_fds = posix_fds

    @property
    def leaf_fd(self) -> int | None:
        return self.posix_fds[-1] if self.posix_fds else None


class _ByHandleFileInformation(ctypes.Structure):
    _fields_ = [
        ("dwFileAttributes", ctypes.wintypes.DWORD),
        ("ftCreationTime", ctypes.wintypes.FILETIME),
        ("ftLastAccessTime", ctypes.wintypes.FILETIME),
        ("ftLastWriteTime", ctypes.wintypes.FILETIME),
        ("dwVolumeSerialNumber", ctypes.wintypes.DWORD),
        ("nFileSizeHigh", ctypes.wintypes.DWORD),
        ("nFileSizeLow", ctypes.wintypes.DWORD),
        ("nNumberOfLinks", ctypes.wintypes.DWORD),
        ("nFileIndexHigh", ctypes.wintypes.DWORD),
        ("nFileIndexLow", ctypes.wintypes.DWORD),
    ]


def _open_windows_directory_handle(directory: Path) -> int:
    """Open one directory without delete sharing so its pathname cannot be swapped."""

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    create_file = kernel32.CreateFileW
    create_file.argtypes = [
        ctypes.wintypes.LPCWSTR,
        ctypes.wintypes.DWORD,
        ctypes.wintypes.DWORD,
        ctypes.c_void_p,
        ctypes.wintypes.DWORD,
        ctypes.wintypes.DWORD,
        ctypes.wintypes.HANDLE,
    ]
    create_file.restype = ctypes.wintypes.HANDLE
    handle = create_file(
        str(directory),
        0x0080,  # FILE_READ_ATTRIBUTES
        0x00000001 | 0x00000002,  # FILE_SHARE_READ | FILE_SHARE_WRITE
        None,
        3,  # OPEN_EXISTING
        0x02000000 | 0x00200000,  # BACKUP_SEMANTICS | OPEN_REPARSE_POINT
        None,
    )
    invalid_handle = ctypes.wintypes.HANDLE(-1).value
    if handle in (None, invalid_handle):
        raise ctypes.WinError(ctypes.get_last_error())

    information = _ByHandleFileInformation()
    get_information = kernel32.GetFileInformationByHandle
    get_information.argtypes = [
        ctypes.wintypes.HANDLE,
        ctypes.POINTER(_ByHandleFileInformation),
    ]
    get_information.restype = ctypes.wintypes.BOOL
    if not get_information(handle, ctypes.byref(information)):
        error = ctypes.WinError(ctypes.get_last_error())
        kernel32.CloseHandle(handle)
        raise error
    if not information.dwFileAttributes & 0x00000010:  # FILE_ATTRIBUTE_DIRECTORY
        kernel32.CloseHandle(handle)
        raise WirelessInSiteValidationError(
            "environment evidence path component is not a directory"
        )
    if information.dwFileAttributes & 0x00000400:  # FILE_ATTRIBUTE_REPARSE_POINT
        kernel32.CloseHandle(handle)
        raise WirelessInSiteValidationError(
            "environment evidence directory must not traverse a reparse point"
        )
    return int(handle)


def _close_windows_handle(handle: int) -> None:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CloseHandle.argtypes = [ctypes.wintypes.HANDLE]
    kernel32.CloseHandle.restype = ctypes.wintypes.BOOL
    kernel32.CloseHandle(handle)


def _revalidate_pinned_directory(pin: _PinnedEvidenceDirectory) -> None:
    for component, expected_identity in zip(
        pin.chain, pin.identities, strict=True
    ):
        try:
            metadata = component.stat(follow_symlinks=False)
        except OSError as exc:
            raise WirelessInSiteValidationError(
                "environment evidence directory changed during qualification"
            ) from exc
        if (
            component.is_symlink()
            or _is_reparse_point(metadata)
            or not stat.S_ISDIR(metadata.st_mode)
            or (metadata.st_dev, metadata.st_ino) != expected_identity
        ):
            raise WirelessInSiteValidationError(
                "environment evidence directory changed during qualification"
            )


@contextlib.contextmanager
def _pin_evidence_directory(directory: Path) -> Iterator[_PinnedEvidenceDirectory]:
    """Pin every existing path component until YAML and sidecar are committed."""

    chain = _validate_existing_directory_chain(directory)
    windows_handles: list[int] = []
    posix_fds: list[int] = []
    try:
        if os.name == "nt":
            for component in chain:
                windows_handles.append(_open_windows_directory_handle(component))
        else:
            flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(
                os, "O_NOFOLLOW", 0
            )
            for component in chain:
                posix_fds.append(os.open(component, flags))
        identities = tuple(_directory_identity(component) for component in chain)
        pin = _PinnedEvidenceDirectory(
            directory,
            chain,
            identities,
            windows_handles=tuple(windows_handles),
            posix_fds=tuple(posix_fds),
        )
        _revalidate_pinned_directory(pin)
        yield pin
        _revalidate_pinned_directory(pin)
    except OSError as exc:
        raise WirelessInSiteValidationError(
            "environment evidence directory could not be pinned safely"
        ) from exc
    finally:
        for descriptor in reversed(posix_fds):
            os.close(descriptor)
        for handle in reversed(windows_handles):
            _close_windows_handle(handle)


def _validate_output_path(output_path: Path) -> Path:
    """Require an absolute YAML leaf in a pre-created evidence directory."""

    target = _require_absolute(output_path, "environment evidence output")
    if target.suffix.casefold() != ".yaml":
        raise WirelessInSiteValidationError(
            "environment evidence output must use the .yaml extension"
        )
    if target.exists() or target.with_name(target.name + '.sha256').exists():
        raise FileExistsError('Inventory output must be new')
    _validate_existing_directory_chain(target.parent)
    for leaf in (target, target.with_name(f"{target.name}.sha256")):
        try:
            metadata = leaf.stat(follow_symlinks=False)
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise WirelessInSiteValidationError(
                f"environment evidence output is unavailable: {leaf}"
            ) from exc
        if leaf.is_symlink() or _is_reparse_point(metadata) or not stat.S_ISREG(
            metadata.st_mode
        ):
            raise WirelessInSiteValidationError(
                "environment evidence output and sidecar must be regular non-link files"
            )
    return target


def _atomic_write_in_pinned_directory(
    pin: _PinnedEvidenceDirectory, filename: str, payload: bytes
) -> None:
    if not filename or Path(filename).name != filename:
        raise WirelessInSiteValidationError(
            "environment evidence filename must be a single path component"
        )
    _revalidate_pinned_directory(pin)
    if os.name == "nt":
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                prefix=f".{filename}.",
                suffix=".tmp",
                dir=pin.directory,
                delete=False,
            ) as stream:
                temporary_path = Path(stream.name)
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            _revalidate_pinned_directory(pin)
            os.replace(temporary_path, pin.directory / filename)
            temporary_path = None
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
    else:
        directory_fd = pin.leaf_fd
        if directory_fd is None:
            raise WirelessInSiteValidationError(
                "environment evidence directory descriptor is unavailable"
            )
        temporary_name = f".{filename}.{secrets.token_hex(16)}.tmp"
        descriptor: int | None = None
        try:
            descriptor = os.open(
                temporary_name,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                0o600,
                dir_fd=directory_fd,
            )
            with os.fdopen(descriptor, "wb", closefd=True) as stream:
                descriptor = None
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(
                temporary_name,
                filename,
                src_dir_fd=directory_fd,
                dst_dir_fd=directory_fd,
            )
            temporary_name = ""
        finally:
            if descriptor is not None:
                os.close(descriptor)
            if temporary_name:
                with contextlib.suppress(FileNotFoundError):
                    os.unlink(temporary_name, dir_fd=directory_fd)
    _revalidate_pinned_directory(pin)


def _write_inventory_report_pinned(
    report: object, target: Path, pin: _PinnedEvidenceDirectory
) -> tuple[Path, str]:
    if target.parent != pin.directory:
        raise WirelessInSiteValidationError(
            "environment evidence output changed after directory pinning"
        )
    report_to_dict = getattr(report, "to_dict", None)
    if not callable(report_to_dict):
        raise WirelessInSiteValidationError("fixture inventory report is invalid")
    payload = (
        yaml_io.dumps(report_to_dict(), sort_keys=True)
        + "\n"
    ).encode("utf-8")
    _atomic_write_in_pinned_directory(pin, target.name, payload)
    digest = hashlib.sha256(payload).hexdigest()
    _atomic_write_in_pinned_directory(
        pin,
        f"{target.name}.sha256",
        f"{digest}  {target.name}\n".encode("ascii"),
    )
    return target, digest


def _base_claims() -> dict[str, bool]:
    return {
        "executable_launch_attempted": False,
        "license_checkout_verified": False,
        "solver_execution_verified": False,
        "result_semantics_verified": False,
        "scientific_certification": False,
    }


def retain_environment_inventory(
    search_roots: Sequence[Path],
    output_path: Path,
    *,
    installation: WirelessInSiteInstallation | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """Create retained YAML/SHA evidence without launching a Remcom process."""

    if not 1 <= len(search_roots) <= MAX_EXPLICIT_ROOTS:
        raise WirelessInSiteValidationError(
            f"between 1 and {MAX_EXPLICIT_ROOTS} explicit fixture roots are required"
        )
    roots = tuple(
        _require_absolute(Path(root), "fixture inventory root")
        for root in search_roots
    )
    target = _validate_output_path(Path(output_path))
    with _pin_evidence_directory(target.parent) as evidence_directory:
        report = inventory_wireless_insite_fixtures(
            roots,
            installation=installation,
            environ=environ,
        )
        # Revalidate at the exact write boundary after the bounded scan. On
        # Windows, all directory handles remain open without delete sharing;
        # on POSIX, writes are relative to the pinned leaf descriptor.
        _revalidate_pinned_directory(evidence_directory)
        _validate_output_path(target)
        written, report_sha256 = _write_inventory_report_pinned(
            report, target, evidence_directory
        )
        _revalidate_pinned_directory(evidence_directory)

    blocking_reasons: list[str] = []
    if not report.compatible_candidates:
        blocking_reasons.append("no_version_compatible_project_xml_found")
    if not report.executable_sha256:
        blocking_reasons.append("wibatch_executable_identity_unavailable")
    if not report.license_reference_configured:
        blocking_reasons.append("license_reference_not_configured")
    qualified = not blocking_reasons
    return {
        "schema": ENVIRONMENT_EVIDENCE_SCHEMA,
        "operation": "inventory",
        "status": (
            "wireless_insite_environment_inventory_qualified"
            if qualified
            else "blocked"
        ),
        "wireless_insite_environment_inventory_qualified": qualified,
        "ordinary_release_packaging_included": False,
        "report_path": str(written),
        "report_sha256": report_sha256,
        "sha256_sidecar": str(written.with_name(f"{written.name}.sha256")),
        "search_roots": [str(root) for root in report.search_roots],
        "compatible_fixture_count": len(report.compatible_candidates),
        "executable_sha256": report.executable_sha256,
        "license_reference_configured": report.license_reference_configured,
        "license_reference_sources": list(report.license_reference_sources),
        "blocking_reasons": blocking_reasons,
        "evidence_limitations": list(EVIDENCE_LIMITATIONS),
        "claims": _base_claims(),
    }


def reverify_environment_inventory(
    report_path: Path,
    *,
    requested_project_xml: Path | None = None,
    installation: WirelessInSiteInstallation | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, object]:
    """Rebind retained inventory to current files and license-reference state."""

    report = _require_absolute(report_path, "environment evidence report")
    project = (
        _require_absolute(requested_project_xml, "requested project")
        if requested_project_xml is not None
        else None
    )
    resolved_installation = installation or discover_wireless_insite(environ=environ)
    verification = verify_inventory_report(
        report,
        installation=resolved_installation,
        requested_project_xml=project,
    )
    doctor = doctor_wireless_insite(
        [resolved_installation.installation_dir],
        environ=environ,
    )
    retained_license_reference = (
        verification.get("license_reference_configured_at_inventory") is True
    )
    blocking_reasons: list[str] = []
    if not retained_license_reference:
        blocking_reasons.append("inventory_license_reference_not_configured")
    if not doctor.license_reference_configured:
        blocking_reasons.append("current_license_reference_not_configured")
    qualified = not blocking_reasons
    return {
        "schema": ENVIRONMENT_EVIDENCE_SCHEMA,
        "operation": "verify",
        "status": (
            "wireless_insite_environment_inventory_verified"
            if qualified
            else "blocked"
        ),
        "wireless_insite_environment_inventory_verified": qualified,
        "ordinary_release_packaging_included": False,
        "authorization_scope": verification["authorization_scope"],
        "report_path": verification["report_path"],
        "report_sha256": verification["report_sha256"],
        "executable": verification["executable"],
        "executable_sha256": verification["executable_sha256"],
        "compatible_fixture_count": verification["compatible_fixture_count"],
        "compatible_fixtures": verification["compatible_fixtures"],
        "license_reference_configured_at_inventory": retained_license_reference,
        "current_license_reference_configured": doctor.license_reference_configured,
        "current_license_reference_sources": list(doctor.license_reference_sources),
        "blocking_reasons": blocking_reasons,
        "evidence_limitations": list(EVIDENCE_LIMITATIONS),
        "claims": _base_claims(),
        **(
            {
                "authorized_project_xml": verification["authorized_project_xml"],
                "authorized_project_sha256": verification[
                    "authorized_project_sha256"
                ],
                "authorized_project_size_bytes": verification[
                    "authorized_project_size_bytes"
                ],
            }
            if project is not None
            else {}
        ),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="operation", required=True)

    inventory_parser = subparsers.add_parser(
        "inventory", help="Retain a bounded inventory and SHA-256 sidecar."
    )
    inventory_parser.add_argument(
        "--root",
        action="append",
        required=True,
        type=Path,
        help="Explicit absolute fixture root; repeat for multiple roots.",
    )
    inventory_parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Explicit absolute YAML evidence path.",
    )

    verify_parser = subparsers.add_parser(
        "verify", help="Re-verify retained evidence against current files."
    )
    verify_parser.add_argument("--report", required=True, type=Path)
    verify_parser.add_argument(
        "--project",
        type=Path,
        help="Optional absolute project XML for exact path-and-hash binding.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.operation == "inventory":
            result = retain_environment_inventory(args.root, args.output)
            success = (
                result["wireless_insite_environment_inventory_qualified"] is True
            )
        else:
            result = reverify_environment_inventory(
                args.report,
                requested_project_xml=args.project,
            )
            success = (
                result["wireless_insite_environment_inventory_verified"] is True
            )
    except (WirelessInSiteError, OSError, ValueError) as exc:
        error = {
            "schema": ENVIRONMENT_EVIDENCE_SCHEMA,
            "status": "error",
            "error_type": type(exc).__name__,
            "message": str(exc),
            "ordinary_release_packaging_included": False,
            "evidence_limitations": list(EVIDENCE_LIMITATIONS),
            "claims": _base_claims(),
        }
        print(yaml_io.dumps(error, sort_keys=True), file=sys.stderr)
        return 2
    print(yaml_io.dumps(result, sort_keys=True))
    return 0 if success else 2


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "ENVIRONMENT_EVIDENCE_SCHEMA",
    "EVIDENCE_LIMITATIONS",
    "WIRELESS_INSITE_ENVIRONMENT_EVIDENCE_SCHEMA",
    "main",
    "retain_environment_inventory",
    "reverify_environment_inventory",
]
