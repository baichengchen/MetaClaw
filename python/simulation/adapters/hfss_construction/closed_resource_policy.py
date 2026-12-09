"""Pure authority for the existing, immutable HFSS execution-policy asset.

The renderer is a host tool, not a sealed worker dependency. This source-owned
byte authority keeps the original policy unchanged in installed and bound roles.
Normal runtime/import manifests still admit the source and bound data; this
helper neither grants native admission nor accepts a policy from a request.
"""
from pathlib import Path
import hashlib
import stat

AUTHORITY_SCHEMA = 'metaclaw.closed-hfss-resource-policy-authority/1'
POLICY_ID = 'hfss-acquisition-resource-ramp-v1'
POLICY_URI = 'python/simulation/adapters/assets/resource-policy-v1.yaml'
BOUND_MEMBER = 'hfss/resource-policy.yaml'
_FROZEN_POLICY = b"schema: metamaxwell.hfss-acquisition-resource-policy/v2\npolicy_id: hfss-acquisition-resource-ramp-v1\ncreated_at_utc: '2026-08-20T12:19:00Z'\nuser_resource_authorization_observed: true\nhardware_observation:\n  cpu_socket_count: 2\n  cpu_model: Intel(R) Xeon(R) Gold 6238R CPU @ 2.20GHz\n  physical_core_count: 56\n  logical_processor_count: 112\n  physical_memory_bytes: 823161860096\n  gpu_count: 1\n  gpu_model: NVIDIA GeForce RTX 5090\n  gpu_memory_mib: 32607\n  gpu_driver_version: '591.44'\nsolver_concurrency:\n  initial_hfss_case_concurrency: 1\n  reason: Only one process-owned HFSS seat and one isolated case lifecycle are proven.\n  increase_requires:\n    - independent_feature_checkout_for_each_concurrent_case\n    - separate_private_job_and_listener_ownership\n    - no_cross_case_hpc_configuration_mutation\n    - two_case_concurrency_canary_with_exact_release_evidence\ninitial_canary:\n  requested_tasks: 1\n  requested_cores: 4\n  requested_gpus: 0\n  reason: Four cores are the only previously proven vendor-granted local HFSS allocation; the first generic case must establish native actual-use evidence before scaling.\n  acceptance_requires_actual_tasks: 1\n  acceptance_requires_actual_cores: 4\n  acceptance_requires_actual_gpus: 0\npost_canary_cpu_ramp:\n  requested_core_sequence:\n    - 8\n    - 16\n    - 32\n    - 56\n  tasks: 1\n  selection: highest stable request whose vendor profile and ACF/readback agree exactly and whose wall-time or throughput improves\n  campaign_core_ceiling: 56\n  logical_processors_are_not_counted_as_independent_physical_cores: true\n  rejection_rule: requested-versus-actual mismatch or missing vendor profile evidence rejects the resource trial\ngpu_policy:\n  initially_enabled: false\n  reason: RTX 5090 support and this HFSS formulation's GPU solver path are not yet natively proven under AEDT 2024 R2.\n  enable_only_after:\n    - solver_configuration_accepts_one_gpu\n    - native profile reports one GPU\n    - result semantics match a CPU reference case\n    - owned-process release remains exact\n  maximum_gpu_count_after_proof: 1\nmemory_policy:\n  host_memory_utilization_ceiling_fraction: 0.85\n  os_and_supervision_reserve_fraction: 0.15\n  case_acceptance_requires_no_out_of_memory_or_swap_thrashing_evidence: true\nstorage_policy:\n  dispatch_stop_free_fraction: 0.25\n  hard_floor_free_fraction: 0.2\n  literal_disk_fill_permitted: false\n  case_dispatch_requires_preflight_budget: true\nevidence_policy:\n  requested_resources_must_be_hash_bound_before_process_resume: true\n  vendor_actual_resources_must_be_parsed_from_the_current_solve_profile: true\n  acf_or_hpc_configuration_must_be_restored_and_read_back: true\n  resource_evidence_is_required_before_case_pointer_publication: true\nencoding: metaclaw.hfss-native-yaml/3\n"


def _require(ok, message):
    if not ok:
        raise ValueError('Closed resource policy: '+message)


def _regular(path):
    # Inspect before resolving: resolving first would erase a reparse ancestor.
    for current in (path, *path.parents):
        info=current.lstat()
        _require(not current.is_symlink() and not getattr(info, 'st_file_attributes', 0)&0x400,
                 'reparse paths are forbidden')
    info=path.lstat()
    _require(stat.S_ISREG(info.st_mode), 'regular authority member required')
    _require(info.st_size <= 64*1024, 'authority member exceeds its bounded byte budget')
    return path


def _asset_path(origin):
    origin=Path(origin).absolute()
    _require(origin.name == 'closed_resource_policy.py' and
             tuple(p.name for p in origin.parents[:3]) ==
             ('hfss_construction','adapters','simulation'), 'unknown source-owner layout')
    _regular(origin)
    if origin.parents[3].name == 'hfss':
        # Exact bound role. No fallback to an installed/source asset if absent.
        _regular(origin.parents[4]/'bound-input-manifest.yaml')
        return origin.parents[3]/'resource-policy.yaml'
    # Exact installed/source role, including packaged simulation/adapters/assets.
    return origin.parents[1]/'assets'/'resource-policy-v1.yaml'


def identity():
    """Return the same four existing identity fields, never request metadata."""
    path=_regular(_asset_path(__file__))
    before=path.stat()
    raw=path.read_bytes()
    after=path.stat()
    _require((before.st_size,before.st_mtime_ns,before.st_ino)==
             (after.st_size,after.st_mtime_ns,after.st_ino), 'authority member changed while reading')
    _require(raw == _FROZEN_POLICY, 'immutable policy asset differs')
    # Existing product metadata protocol, not a new agent audit/admission gate.
    return dict(policy_id=POLICY_ID, policy_uri=POLICY_URI,
                policy_sha256=hashlib.sha256(raw).hexdigest(), policy_byte_count=len(raw))
