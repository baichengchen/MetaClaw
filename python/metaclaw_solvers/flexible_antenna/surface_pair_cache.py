"""Bounded reuse of rigidly congruent triangle-pair reaction integrals.

The basis orientation signs are applied after reuse. Keys describe both actual
triangles in a right-handed frame fixed to the testing triangle; translation
and proper rotation leave the isotropic Green operators unchanged. Every hit
also checks the stored physical coordinates. Reflections are not identified.
"""

from collections import OrderedDict
from types import SimpleNamespace
from threading import RLock

import numpy as np


class RigidPairCache:
    coordinate_tolerance_m = 1e-14

    def __init__(self, max_bytes: int = 64*1024**2):
        # Includes Python dictionary/key objects and NumPy allocation headers,
        # not only the three small complex arrays in an entry.
        self.max_entries = max(0, int(max_bytes)//4096)
        self.entries = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.lock = RLock()
        self._physics_signature = None

    def evaluate(self, basis, triangle, source_indices, k, omega, epsilon, mu, order, evaluator):
        # A geometric match never admits reuse across frequency, medium, or
        # integration policy. Worker-local adaptive adapters may share this
        # cache only when their underlying evaluator and policies are equal.
        from .quadrature import QUADRATURE_KERNEL_REVISION
        policy = getattr(evaluator, "policy", None)
        evaluator_signature = ((type(evaluator), evaluator.evaluator, tuple(sorted(policy.items())))
                               if policy is not None else evaluator)
        signature = (complex(k), complex(omega), complex(epsilon), complex(mu), int(order),
                     QUADRATURE_KERNEL_REVISION, evaluator_signature)
        with self.lock:
            if self._physics_signature is None:
                self._physics_signature = signature
            elif self._physics_signature != signature:
                raise ValueError("rigid-pair cache medium, frequency, or integration policy changed")
        test = basis.triangle_vertices_m[triangle]
        axis = test[1]-test[0]
        axis /= np.linalg.norm(axis)
        normal = basis.normals[triangle]
        frame = np.column_stack((axis, np.cross(normal, axis), normal))
        local_test = (test-test[0])@frame
        local_source = (basis.triangle_vertices_m[source_indices]-test[0])@frame
        # Adaptive work is concentrated in touching/close pairs. Far-pair
        # entries would otherwise evict these costly reusable near integrals.
        if hasattr(evaluator, "policy"):
            from .surface_adaptive import pair_classes
            cacheable = pair_classes(local_test, local_source) != "far"
        else:
            cacheable = np.ones(len(source_indices), bool)
        descriptor = np.concatenate((np.tile(local_test.ravel(), (len(source_indices), 1)), local_source.reshape(-1, 9)), axis=1)
        rounded = np.rint(descriptor/self.coordinate_tolerance_m).astype(np.int64)
        result = np.empty((len(source_indices), 3, 3, 3), complex)
        missing, keys, hit_slots, hit_entries = [], [], [], []
        with self.lock:
            for slot in range(len(source_indices)):
                key = rounded[slot].tobytes()
                entry = self.entries.get(key) if cacheable[slot] else None
                if entry is not None:
                    hit_slots.append(slot)
                    hit_entries.append(entry)
                    self.entries.move_to_end(key)
                    self.hits += 1
                else:
                    missing.append(slot)
                    keys.append(key)
                    self.misses += 1
        if hit_slots:
            # Validate actual coordinates in one vector operation; the integer
            # descriptor is an index, never permission to reuse stale geometry.
            error = np.max(abs(np.asarray([entry[0] for entry in hit_entries])-descriptor[hit_slots]), axis=1)
            if np.any(error > self.coordinate_tolerance_m):
                raise ArithmeticError("rigid triangle cache coordinate tolerance was exceeded")
            result[hit_slots] = np.asarray([entry[1] for entry in hit_entries])
        if missing:
            physical = np.concatenate((local_source[missing], local_test[None]), axis=0)
            areas = np.r_[basis.areas_m2[source_indices[missing]], basis.areas_m2[triangle]]
            proxy = SimpleNamespace(triangle_vertices_m=physical, areas_m2=areas,
                                    triangle_signs=np.ones((len(physical), 3)))
            raw = evaluator(proxy, len(missing), np.arange(len(missing)), k, omega, epsilon, mu, order)
            for local, slot in enumerate(missing):
                values = np.asarray([value[:, local, :] for value in raw])
                result[slot] = values
                if self.max_entries and cacheable[slot]:
                    with self.lock:
                        self.entries[keys[local]] = (descriptor[slot].copy(), values)
                        self.entries.move_to_end(keys[local])
                        while len(self.entries) > self.max_entries:
                            self.entries.popitem(last=False)
        signs = basis.triangle_signs[triangle, :, None, None]*basis.triangle_signs[source_indices][None, :, :]
        return tuple(result[:, operator].transpose(1, 0, 2)*signs for operator in range(3))
