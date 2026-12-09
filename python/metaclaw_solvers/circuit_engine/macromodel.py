"""Stable real rational passive-network models and explicit SPICE realization.

Frequency validation is bounded by the extracted band. The realization has a
defined, checked DC/asymptotic extension; that extension is not new EM evidence.
Passivity uses a stated dense-grid test, not a continuum/Hamiltonian proof.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import re

import numpy as np

from .cosim import scattering_to_admittance
from .netlist import Device, Netlist
from .network import NetworkData
from .pss import NgspiceFlow


def s_to_y(scattering, reference_ohms):
    s = np.asarray(scattering, dtype=np.complex128)
    if s.ndim == 2:
        return scattering_to_admittance(s, reference_ohms)
    if s.ndim != 3:
        raise ValueError('A square S matrix or frequency-by-square tensor is required')
    return np.asarray([scattering_to_admittance(row, reference_ohms) for row in s])


def y_to_s(admittance, reference_ohms):
    y = np.asarray(admittance, dtype=np.complex128)
    z = np.asarray(reference_ohms)
    if (np.iscomplexobj(z) or z.ndim != 1 or not len(z) or not np.isfinite(z).all()
            or np.any(z <= 0) or y.ndim not in (2, 3) or y.shape[-2:] != (len(z), len(z))
            or not np.isfinite(y).all()):
        raise ValueError('Finite square Y and real positive reference impedances required')
    normalized = y*np.sqrt(z[:, None]*z[None, :])
    eye = np.eye(len(z), dtype=np.complex128)
    if np.any(np.linalg.cond(eye+normalized) > 1e12):
        raise ValueError('Y-to-S conversion is ill conditioned')
    return np.linalg.solve(np.swapaxes(eye+normalized, -1, -2),
                           np.swapaxes(eye-normalized, -1, -2)).swapaxes(-1, -2)


def _pole_groups(poles):
    groups, used = [], set()
    for i, pole in enumerate(poles):
        if i in used:
            continue
        if abs(pole.imag) <= 1e-11*max(1., abs(pole)):
            if pole.imag != 0:
                raise ValueError('Real poles must have exactly real values')
            groups.append((i,)); used.add(i)
        else:
            matches = [j for j, other in enumerate(poles) if j != i and j not in used
                       and abs(other-pole.conjugate()) <= 1e-10*max(1., abs(pole))]
            if len(matches) != 1:
                raise ValueError('Poles require unique real-conjugate partners')
            j = matches[0]
            groups.append((i, j) if pole.imag > 0 else (j, i)); used.update((i, j))
    return groups


def _frequency(values, band, allow_outside):
    if np.iscomplexobj(values):
        raise ValueError('Real frequencies required')
    f = np.asarray(values, dtype=np.float64)
    if not np.isfinite(f).all() or np.any(f < 0):
        raise ValueError('Finite nonnegative frequencies required')
    if not allow_outside and np.any((f < band[0]) | (f > band[1])):
        raise ValueError('Frequency outside the validated EM band; no extrapolation admitted')
    return f


@dataclass(frozen=True)
class RationalModel:
    poles: np.ndarray
    residues: np.ndarray
    d: np.ndarray
    e: np.ndarray
    reference_ohms: np.ndarray
    band_hz: tuple[float, float]

    def __post_init__(self):
        p = np.asarray(self.poles, dtype=np.complex128)
        r = np.asarray(self.residues, dtype=np.complex128)
        d, e = np.asarray(self.d), np.asarray(self.e)
        z = np.asarray(self.reference_ohms)
        band = np.asarray(self.band_hz)
        if (p.ndim != 1 or len(p) > 48 or not np.isfinite(p).all() or np.any(p.real >= 0)
                or np.iscomplexobj(z) or z.ndim != 1 or not len(z) or np.any(z <= 0)
                or not np.isfinite(z).all() or np.iscomplexobj(d) or np.iscomplexobj(e)
                or d.shape != (len(z), len(z)) or e.shape != d.shape
                or r.shape != (len(p), len(z), len(z))
                or not all(np.isfinite(x).all() for x in (r, d, e))
                or np.iscomplexobj(band) or band.shape != (2,) or not np.isfinite(band).all()
                or not 0 < band[0] < band[1]):
            raise ValueError('Stable finite real rational model, positive references and increasing band required')
        for group in _pole_groups(p):
            if len(group) == 1:
                if np.any(r[group[0]].imag != 0):
                    raise ValueError('Real pole residues must be real')
            elif not np.allclose(r[group[0]], r[group[1]].conjugate(), rtol=1e-10, atol=1e-15):
                raise ValueError('Residues require real-conjugate pairing')
        for name, value, dtype in (('poles', p, np.complex128), ('residues', r, np.complex128),
                                   ('d', d, np.float64), ('e', e, np.float64),
                                   ('reference_ohms', z, np.float64)):
            copied = np.array(value, dtype=dtype, copy=True); copied.flags.writeable = False
            object.__setattr__(self, name, copied)
        object.__setattr__(self, 'band_hz', tuple(map(float, band)))

    def admittance(self, frequency_hz, *, allow_outside=False):
        f = _frequency(frequency_hz, self.band_hz, allow_outside)
        s = 2j*np.pi*f
        rational = np.einsum('...k,kij->...ij', 1/(s[..., None]-self.poles), self.residues)
        return self.d+s[..., None, None]*self.e+rational

    def scattering(self, frequency_hz, *, allow_outside=False):
        return y_to_s(self.admittance(frequency_hz, allow_outside=allow_outside), self.reference_ohms)

    def impulse(self, time_s):
        """Regular impulse part; D delta(t) and E delta'(t) are stated separately."""
        if np.iscomplexobj(time_s):
            raise ValueError('Real finite impulse times required')
        t = np.asarray(time_s, dtype=np.float64)
        if not np.isfinite(t).all():
            raise ValueError('Real finite impulse times required')
        exponent = np.exp(np.maximum(t, 0)[..., None]*self.poles)
        regular = np.einsum('...k,kij->...ij', exponent, self.residues).real
        return np.where((t >= 0)[..., None, None], regular, 0.)

    def passivity_report(self, *, points=8193):
        if type(points) is not int or not 257 <= points <= 200001:
            raise ValueError('Dense grid requires 257..200001 points')
        low, high = self.band_hz
        band = np.linspace(low, high, points)
        extended = np.unique(np.r_[0., band, np.geomspace(low*1e-6, high*1e6, points)])
        y = self.admittance(extended, allow_outside=True)
        hermitian = .5*(y+y.swapaxes(-1, -2).conjugate())
        minimum = float(np.linalg.eigvalsh(hermitian).min())
        band_sigma = float(np.linalg.svd(self.scattering(band), compute_uv=False).max())
        extended_sigma = float(np.linalg.svd(y_to_s(y, self.reference_ohms), compute_uv=False).max())
        e_sym = .5*(self.e+self.e.T)
        e_min = float(np.linalg.eigvalsh(e_sym).min())
        d_min = float(np.linalg.eigvalsh(.5*(self.d+self.d.T)).min())
        e_skew = float(abs(self.e-self.e.T).max())
        asymptotic = bool(e_min >= -1e-25 and d_min >= -1e-14 and e_skew <= 1e-25)
        return dict(method='dense uniform band plus logarithmic extended grid, DC, PSD E and symmetric D asymptotes; no continuum proof',
                    band_points=points, extended_points=len(extended),
                    minimum_hermitian_admittance_s=minimum,
                    maximum_singular_value=band_sigma, extended_maximum_singular_value=extended_sigma,
                    minimum_e_eigenvalue_f=e_min, minimum_d_symmetric_eigenvalue_s=d_min,
                    e_skew_f=e_skew, asymptotic_passive=asymptotic,
                    passive=bool(max(band_sigma, extended_sigma) <= 1+1e-6 and asymptotic),
                    dc_is_model_extrapolation=True, continuum_passivity_proven=False)

    def enforce_passivity(self, *, points=8193, margin_s=1e-12):
        """Project E to PSD, then add a diagonal conductance on the dense grid.

        This conservative dissipative correction changes the fit, so withheld
        error must be measured after enforcement. It is not a Hamiltonian proof.
        """
        if not np.isfinite(margin_s) or margin_s <= 0:
            raise ValueError('Positive finite enforcement conductance margin required')
        values, vectors = np.linalg.eigh(.5*(self.e+self.e.T))
        e = (vectors*np.maximum(values, 0.))@vectors.T
        candidate = replace(self, e=.5*(e+e.T))
        before = candidate.passivity_report(points=points)
        correction = max(0., -before['minimum_hermitian_admittance_s'],
                         -before['minimum_d_symmetric_eigenvalue_s'])+margin_s
        candidate = replace(candidate, d=candidate.d+np.eye(len(self.d))*correction)
        after = candidate.passivity_report(points=points)
        return candidate, dict(added_diagonal_conductance_s=correction,
                               e_projection_max_f=float(abs(e-self.e).max()), before=before, after=after)

    def require_harmonics(self, fundamental_hz, harmonics, *, analysis='pss'):
        if analysis not in ('pss', 'transient'):
            raise ValueError('Distortion requires accepted PSS/transient waveforms; AC cannot supply harmonics')
        if (isinstance(fundamental_hz, (bool, np.bool_))
                or not isinstance(fundamental_hz, (int, float, np.integer, np.floating))
                or not np.isfinite(fundamental_hz) or fundamental_hz <= 0):
            raise ValueError('Positive fundamental frequency required')
        orders = tuple(harmonics)
        if not orders or any(type(k) is not int or k < 1 for k in orders) or len(set(orders)) != len(orders):
            raise ValueError('Unique positive integer harmonic orders required; DC is separately extrapolated')
        return _frequency(float(fundamental_hz)*np.asarray(orders), self.band_hz, False)


def _basis(z, poles):
    columns = []
    for group in _pole_groups(poles):
        a = 1/(z-poles[group[0]])
        if len(group) == 1:
            columns.append(a)
        else:
            b = 1/(z-poles[group[1]])
            columns.extend((a+b, 1j*(a-b)))
    return np.column_stack(columns) if columns else np.empty((len(z), 0), dtype=np.complex128)


def _residues(coefficients, poles):
    rows, column = [], 0
    out = np.empty((len(poles),)+coefficients.shape[1:], dtype=np.complex128)
    for group in _pole_groups(poles):
        if len(group) == 1:
            out[group[0]] = coefficients[column]; column += 1
        else:
            value = coefficients[column]+1j*coefficients[column+1]
            out[group[0]], out[group[1]] = value, value.conjugate(); column += 2
    return out


def _least_squares(a, b):
    ar, br = np.vstack((a.real, a.imag)), np.concatenate((b.real, b.imag))
    scale = np.maximum(np.linalg.norm(ar, axis=0), 1e-30)
    return np.linalg.lstsq(ar/scale, br, rcond=1e-12)[0]/scale


def _paired_stable(values):
    remaining = list(values)
    result = []
    while remaining:
        p = remaining.pop(0)
        if abs(p.imag) < 1e-8*max(1., abs(p)):
            result.append(complex(-max(abs(p.real), 1e-7), 0.))
        else:
            partner = int(np.argmin([abs(q-p.conjugate()) for q in remaining]))
            q = remaining.pop(partner)
            pole = complex(-max(abs(.5*(p.real+q.real)), 1e-7), .5*(abs(p.imag)+abs(q.imag)))
            result.extend((pole, pole.conjugate()))
    return np.asarray(sorted(result, key=lambda p: (abs(p.imag), p.real, -p.imag)), dtype=np.complex128)


def fit_network(network, *, order=4, iterations=6, include_e=True):
    """Common-pole real vector fitting, stable pole relocation, real residues.

    All supplied frequencies train the fit; the caller supplies a separately
    withheld network for validation. Physical reference metadata is preserved.
    """
    if not isinstance(network, NetworkData):
        raise TypeError('Explicit NetworkData required')
    if (type(order) is not int or not 0 <= order <= 24 or order % 2
            or type(iterations) is not int or not 0 <= iterations <= 20 or type(include_e) is not bool
            or len(network.frequency_hz) < max(8, 2*order+2)):
        raise ValueError('Even bounded order, bounded iterations and sufficiently many training frequencies required')
    f, ports = network.frequency_hz, len(network.ports)
    scale = 2*np.pi*np.sqrt(f[0]*f[-1]); z = 2j*np.pi*f/scale
    y = s_to_y(network.scattering, network.reference_ohms).reshape(len(f), -1)
    centers = 2*np.pi*np.geomspace(f[0], f[-1], max(1, order//2))/scale
    poles = np.ravel(np.column_stack((-.1*centers+1j*centers, -.1*centers-1j*centers)))[:order]
    polynomial = np.column_stack((np.ones(len(z)), z)) if include_e else np.ones((len(z), 1))
    history = []
    for _ in range(iterations if order else 0):
        basis = _basis(z, poles); local = np.column_stack((basis, polynomial))
        responses, width = y.shape[1], local.shape[1]
        a = np.zeros((len(z)*responses, width*responses+order), dtype=np.complex128)
        rhs = y.T.reshape(-1)
        for k in range(responses):
            rows = slice(k*len(z), (k+1)*len(z))
            a[rows, k*width:(k+1)*width] = local
            a[rows, width*responses:] = -y[:, k, None]*basis
        fitted = _least_squares(a, rhs)
        denominator = _residues(fitted[width*responses:, None], poles)[:, 0]
        relocated = np.linalg.eigvals(np.diag(poles)-np.ones((order, 1))*denominator[None, :])
        new_poles = _paired_stable(relocated)
        history.append(float(np.max(abs(np.sort_complex(new_poles)-np.sort_complex(poles)))))
        poles = new_poles
    basis = _basis(z, poles); design = np.column_stack((basis, polynomial))
    coefficients = np.column_stack([_least_squares(design, y[:, k]) for k in range(y.shape[1])])
    residue = _residues(coefficients[:order].reshape(order, ports, ports), poles)*scale
    d = coefficients[order].reshape(ports, ports)
    e = coefficients[order+1].reshape(ports, ports)/scale if include_e else np.zeros_like(d)
    model = RationalModel(poles*scale, residue, d, e, network.reference_ohms, (f[0], f[-1]))
    error = float(abs(model.scattering(f)-network.scattering).max())
    return model, dict(method='real common-pole vector fitting with stable reflected pole relocation',
                       order=order, relocation_iterations=len(history), relocation_changes=history,
                       training_max_complex_s_error=error, frequency_scale_rad_s=scale)


@dataclass(frozen=True)
class SynthesizedBlock:
    model: RationalModel
    port_pairs: tuple[tuple[str, str], ...]
    prefix: str = 'mm'
    physical_capacitance: bool = False

    def __post_init__(self):
        if not isinstance(self.model, RationalModel):
            raise TypeError('RationalModel required')
        try:
            if isinstance(self.port_pairs, (str, bytes)):
                raise ValueError('Ordered pairs of circuit nodes required')
            rows = tuple(self.port_pairs)
            if any(isinstance(row, (str, bytes)) for row in rows):
                raise ValueError('Ordered pairs of circuit nodes required')
            pairs = tuple(tuple(row) for row in rows)
        except TypeError as exc:
            raise ValueError('Ordered pairs of circuit nodes required') from exc
        token = re.compile(r'[A-Za-z0-9_][A-Za-z0-9_.]*\Z')
        if (len(pairs) != len(self.model.d) or any(len(pair) != 2
                or any(not isinstance(n, str) or not token.fullmatch(n) for n in pair)
                or pair[0].lower() == pair[1].lower() for pair in pairs)
                or not isinstance(self.prefix, str)
                or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,20}', self.prefix)):
            raise ValueError('Complete differential port pairs and safe generated prefix required')
        if type(self.physical_capacitance) is not bool:
            raise ValueError('Explicit boolean physical_capacitance mode required')
        if self.physical_capacitance:
            e = self.model.e
            off_diagonal = e.copy(); np.fill_diagonal(off_diagonal, 0.)
            if (len({pair[1].casefold() for pair in pairs}) != 1
                    or len({pair[0].casefold() for pair in pairs}) != len(pairs)
                    or not np.array_equal(e, e.T) or np.any(off_diagonal > 0)
                    or np.any(np.sum(e, axis=1) < 0)):
                raise ValueError('Physical capacitance requires distinct common-return ports and symmetric E with nonpositive off-diagonals and nonnegative row sums')
        object.__setattr__(self, 'port_pairs', pairs)

    @property
    def scale(self):
        return 2*np.pi*np.sqrt(np.prod(self.model.band_hz))

    @property
    def charge_nodes(self):
        return tuple(dict.fromkeys(n for pair in self.port_pairs for n in pair if n != '0'))

    def _states(self):
        for j in range(len(self.port_pairs)):
            for k, group in enumerate(_pole_groups(self.model.poles)):
                yield j, k, group, f'{self.prefix}_x{j}_{k}', f'{self.prefix}_y{j}_{k}'

    def augment(self, netlist):
        if not isinstance(netlist, Netlist):
            raise TypeError('Typed host topology required')
        known = {n.lower() for n in netlist.nodes} | {'0'}
        if any(n.lower() not in known for pair in self.port_pairs for n in pair):
            raise ValueError('Mapped port node absent from host')
        reserved = self.prefix.lower()+'_'
        if any(n.startswith(reserved) for n in known) or any(d.name[1:].lower().startswith(reserved)
                for scope in (netlist, *netlist.subcircuits) for d in scope.devices):
            raise ValueError('Host collides with reserved macromodel namespace')
        nodes, devices = list(netlist.nodes), list(netlist.devices)
        for j, k, group, x, y in self._states():
            for name in ((x, y) if len(group) == 2 else (x,)):
                nodes.append(name)
                devices.extend((Device('C'+name, (name, '0'), 1/self.scale),
                                Device('R'+name, (name, '0'), self.scale/(-self.model.poles[group[0]].real))))
        if self.physical_capacitance:
            for i, pair in enumerate(self.port_pairs):
                shunt = float(np.sum(self.model.e[i]))
                if shunt > 0:
                    devices.append(Device(f'C{self.prefix}_shunt{i}', pair, shunt))
            for i, pair in enumerate(self.port_pairs):
                for j in range(i+1, len(self.port_pairs)):
                    mutual = float(-self.model.e[i, j])
                    if mutual > 0:
                        devices.append(Device(f'C{self.prefix}_mut{i}_{j}',
                            (pair[0], self.port_pairs[j][0]), mutual))
        else:
            for j in range(len(self.port_pairs)):
                if np.any(self.model.e[:, j] != 0):
                    nodes.extend((f'{self.prefix}_ea{j}', f'{self.prefix}_eb{j}'))
        return replace(netlist, nodes=tuple(nodes), devices=tuple(devices))

    def cards(self):
        cards, w = [], self.scale
        for j, pair in enumerate(self.port_pairs):
            if not self.physical_capacitance and np.any(self.model.e[:, j] != 0):
                a, b = f'{self.prefix}_ea{j}', f'{self.prefix}_eb{j}'
                cards.extend((f'E{self.prefix}_e{j} {a} 0 {pair[0]} {pair[1]} 1',
                              f'V{self.prefix}_e{j} {a} {b} 0',
                              f'C{self.prefix}_e{j} {b} 0 {1/w:.17g}'))
            for i, output in enumerate(self.port_pairs):
                if self.model.d[i, j] != 0:
                    cards.append(f'G{self.prefix}_d{i}_{j} {output[0]} {output[1]} {pair[0]} {pair[1]} {self.model.d[i,j]:.17g}')
                if not self.physical_capacitance and self.model.e[i, j] != 0:
                    cards.append(f'F{self.prefix}_e{i}_{j} {output[0]} {output[1]} V{self.prefix}_e{j} {self.model.e[i,j]*w:.17g}')
        for j, k, group, x, y in self._states():
            pole, pair = self.model.poles[group[0]], self.port_pairs[j]
            cards.append(f'G{self.prefix}_u{j}_{k} 0 {x} {pair[0]} {pair[1]} 1')
            if len(group) == 2:
                cards.extend((f'G{self.prefix}_xy{j}_{k} {x} 0 {y} 0 {pole.imag/w:.17g}',
                              f'G{self.prefix}_yx{j}_{k} {y} 0 {x} 0 {-pole.imag/w:.17g}'))
            for i, output in enumerate(self.port_pairs):
                residue = self.model.residues[group[0], i, j]
                factor = 2. if len(group) == 2 else 1.
                if residue.real != 0:
                    cards.append(f'G{self.prefix}_r{i}_{j}_{k} {output[0]} {output[1]} {x} 0 {factor*residue.real/w:.17g}')
                if len(group) == 2 and residue.imag != 0:
                    cards.append(f'G{self.prefix}_i{i}_{j}_{k} {output[0]} {output[1]} {y} 0 {-2*residue.imag/w:.17g}')
        return cards


class MacromodelFlow(NgspiceFlow):
    """R4 flow map with all independent rational states exposed at top level."""
    def __init__(self, netlist, block, drives, period_s, artifact_root, *, retain_last_periods=None, **kwargs):
        if not isinstance(block, SynthesizedBlock):
            raise TypeError('Explicit synthesized rational block required')
        if retain_last_periods is not None and (type(retain_last_periods) is not int or retain_last_periods < 2):
            raise ValueError('retain_last_periods must be None or an integer >=2')
        self.block = block
        self.retain_last_periods = retain_last_periods
        user_charge = tuple(kwargs.pop('charge_nodes', ()))
        super().__init__(block.augment(netlist), drives, period_s, artifact_root,
                         charge_nodes=tuple(dict.fromkeys((*block.charge_nodes, *user_charge))), **kwargs)

    def deck(self, initial, max_step_s, periods=1):
        deck, manifest = super().deck(initial, max_step_s, periods)
        if self.retain_last_periods is not None and periods > self.retain_last_periods:
            lines, owned, in_control = deck.splitlines(), [], False
            for index, line in enumerate(lines):
                words = line.split()
                if not words:
                    continue
                if words[0].casefold() == '.control':
                    in_control = True
                elif words[0].casefold() == '.endc':
                    in_control = False
                elif in_control and words[0].casefold() == 'tran':
                    owned.append((index, words))
            if len(owned) != 1 or len(owned[0][1]) != 6 or owned[0][1][-1].casefold() != 'uic':
                raise ValueError('Exactly one owned tran step stop start maximum uic card required')
            index, words = owned[0]
            # TSTART controls saved output only; ngspice still integrates from
            # the supplied t=0 state through the unchanged TSTOP.
            words[3] = format((periods-self.retain_last_periods)*self.period_s, '.17g')
            lines[index] = ' '.join(words)
            deck = '\n'.join(lines)+'\n'
        if self.block.physical_capacitance:
            return deck.replace('.control\n', '\n'.join(self.block.cards())+'\n.control\n', 1), manifest
        rows = np.vstack((self.source_rows, self.voltage_rows))
        rhs = np.r_[self.source_offsets, np.asarray(initial)[:self.voltage_count]]
        voltages = np.linalg.lstsq(rows, rhs, rcond=None)[0]
        lookup = {'0': 0., **dict(zip(self.nodes, voltages))}
        sensor_ic = []
        for j, pair in enumerate(self.block.port_pairs):
            if np.any(self.block.model.e[:, j] != 0):
                value = lookup[pair[0].lower()]-lookup[pair[1].lower()]
                sensor_ic.extend((f'v({self.block.prefix}_ea{j})={value:.17g}',
                                  f'v({self.block.prefix}_eb{j})={value:.17g}'))
        cards = self.block.cards()+(['.ic '+' '.join(sensor_ic)] if sensor_ic else [])
        return deck.replace('.control\n', '\n'.join(cards)+'\n.control\n', 1), manifest
