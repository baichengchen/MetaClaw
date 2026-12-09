"""Explicit complete-terminal floating contacts, with original geometry checks.

This separately bounded path admits up to sixteen independent sheets and their
thirty-two finite contact faces. It does not infer real device reference planes,
place missing BN electrodes, or change the original eight-port fixture APIs.
"""
from __future__ import annotations

import numpy as np

from .fem_contacts60 import _apply_contacts, _source_loads
from .fem_prepared_fields60 import _bytes


def apply_multiport_contacts(mesh, *, contacts, contact_faces, cell_object_ids,
                            ports, source_faces, memory_budget_bytes,
                            checkpoint=None):
    """Restrict every supplied cap and retain every independently signed load.

    Count and aggregate byte admission precede triangle validation, index maps,
    sparse restriction and dense load creation. Every legacy material, complete
    cap tiling, independent potential, signed endpoint and ribbon-shape check
    remains active. This is construction, not a Maxwell solve or qualification.
    """
    if (not isinstance(ports,(list,tuple)) or not 1<=len(ports)<=16
            or any(type(p) is not dict for p in ports)
            or not isinstance(contacts,(list,tuple)) or len(contacts)!=2*len(ports)
            or any(type(c) is not dict for c in contacts)):
        raise ValueError('One to sixteen sources and exactly two contacts per source required')
    pids=[p.get('id') for p in ports];cids=[c.get('id') for c in contacts]
    if (any(type(i) is not str or not i for i in pids+cids)
            or len(set(pids))!=len(pids) or len(set(cids))!=len(cids)
            or type(contact_faces) is not dict or set(contact_faces)!=set(cids)
            or type(source_faces) is not dict or set(source_faces)!=set(pids)):
        raise ValueError('Complete distinct source and contact face rosters required')
    references=[p.get(k) for p in ports for k in ('negative_contact','positive_contact')]
    if any(type(i) is not str for i in references) or sorted(references)!=sorted(cids):
        raise ValueError('Every finite contact must belong to exactly one signed source')
    if not 1<=len(mesh.tetrahedra)<=300000 or not 1<=len(mesh.edges)<=500000:
        raise ValueError('Bounded original tetrahedral mesh required')
    faces=tuple(contact_faces.values())+tuple(source_faces.values())
    if any(not isinstance(a,np.ndarray) or a.dtype.kind not in 'iu'
           or a.ndim!=2 or a.shape[1]!=3 or not 1<=len(a)<=8192 for a in faces):
        raise ValueError('Stored bounded integer triangle rosters required')
    if (not isinstance(cell_object_ids,np.ndarray)
            or cell_object_ids.shape!=(len(mesh.tetrahedra),)
            or cell_object_ids.dtype.kind not in 'US'):
        raise ValueError('Stored complete per-cell material object roster required')
    matrices=tuple(getattr(mesh,k) for k in
        ('operator','electric_mass','conduction_mass','curl_matrix'))
    # Reserve sparse slicing copies, Python index/set ownership, all temporary
    # column loads and the final full dense bank. Actual process admission is a
    # separate caller responsibility; this estimate is not an OS memory limit.
    resident=_bytes(mesh)+_bytes(faces)+cell_object_ids.nbytes
    workspace=(128*2**20+len(mesh.edges)*1024+sum(len(a) for a in faces)*512
               +sum(m.nnz for m in matrices)*48
               +len(mesh.free_edges)*len(ports)*16*3)
    estimate=resident+workspace
    if type(memory_budget_bytes) is not int or memory_budget_bytes<estimate:
        raise MemoryError('Aggregate complete-contact construction exceeds byte admission')
    if checkpoint:checkpoint()
    admitted=_apply_contacts(mesh,contacts=contacts,contact_faces=contact_faces,
        cell_object_ids=cell_object_ids,maximum_contacts=32,checkpoint=checkpoint)
    loads=_source_loads(admitted,ports=ports,source_faces=source_faces,
                       maximum_ports=16,checkpoint=checkpoint)
    admitted.metadata.update(complete_terminal_construction=dict(
        maximum_ports=16,maximum_contacts=32,port_order=pids,
        all_declared_ports_retained=True,estimated_aggregate_bytes=estimate,
        original_eight_port_limits_changed=False,source_rank_verified=False,
        native_execution=False,physical_qualification=False))
    return admitted,loads
