"""PCB3D single-adaptive / ten-discrete-point source contract.

The established strict native parser receives its original discrete schema;
this PCB caller authenticates the complete source before that parser is used.
"""
from . import pcb_line_canonical as canonical, pcb_line_v2 as source
from .discrete_resources import from_study


def from_source(simir, *, source_binding):
    plain=canonical.projection(simir)
    d=source.validate(plain)
    source.require(d['modes']==1 and source_binding.get('schema')=='metaclaw.pcb3d-source-registry/2'
        and source_binding.get('accepted') is True and source_binding.get('native_source_order')==['P1:1','P2:1'],
        'exact PCB3D physical two-RHS registry required')
    return from_study(plain['studies'][0],excitation_count=2)


def setup_policy(simir):
    plain=canonical.projection(simir)
    source.require(source.validate(plain)['modes']==1,'PCB3D one-mode source required')
    return source.setup_properties(plain['studies'][0])


def convergence(backend,setup,policy,fresh_errors):
    """Configured delta never substitutes for the complete achieved history."""
    return backend.strict_convergence_evidence(setup,policy,fresh_errors)
