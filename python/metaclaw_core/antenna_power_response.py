"""Transport measured spectral powers without mislabelling their dimensions.

The native pulse DFT has V*s and A*s units. Its quadratic spectral powers have
W*s^2 units. A frequency response scaled to one watt incident is a separate,
explicit normalization. This module never infers radiation from missing loss.
"""
from __future__ import annotations

import math

SCHEMA = 'metaclaw.antenna-power-response/1'
CHANNELS = ('incident', 'accepted', 'radiated', 'copper', 'dielectric')
RATIOS = dict(radiated='prad_over_pinc', copper='pcu_over_pinc', dielectric='pdiel_over_pinc')


def validate(record, frequencies):
    if record.get('schema') != SCHEMA or record.get('frequencies_hz') != list(frequencies):
        raise ValueError('Power response scope differs')
    if record.get('normalization') != 'one_watt_incident_at_each_frequency':
        raise ValueError('Explicit unit-incident normalization required')
    if record.get('convergence_qualified') is not False:
        raise ValueError('Power transport cannot grant convergence qualification')
    if (record.get('raw_units'), record.get('raw_transform')) not in (
        ('W*s^2', 'finite_dt_weighted_DFT'), ('W', 'native_harmonic_phasor')):
        raise ValueError('Native power dimensions and extraction method are missing or inconsistent')
    def array(value):
        if not isinstance(value, list) or len(value) != len(frequencies) or any(
            type(v) not in (int, float) or not math.isfinite(v) for v in value):
            raise ValueError('Complete finite power array required')
        return value
    raw = {c: array(record['raw_spectral'][c]) for c in CHANNELS}
    powers = {c: array(record['normalized_power_w'][c]) for c in CHANNELS}
    for i, incident in enumerate(raw['incident']):
        if incident <= 0 or powers['incident'][i] != 1:
            raise ValueError('Positive spectral incident power and exact one-watt normalization required')
        for c in CHANNELS:
            expected = raw[c][i]/incident
            if not math.isclose(powers[c][i], expected, rel_tol=1e-10, abs_tol=1e-12):
                raise ValueError('Normalized power differs from native spectrum: '+c)
    return record


def from_arrays(data, frequencies):
    raw = {c: data[c+'_power_spectral'].tolist() for c in CHANNELS}
    incident = raw['incident']
    if any(not math.isfinite(v) or v <= 0 for v in incident):
        raise ValueError('Invalid incident spectral power')
    powers = {c: [value/base for value, base in zip(raw[c], incident)] for c in CHANNELS}
    for c, key in RATIOS.items():
        measured = data[key].tolist()
        if len(measured) != len(frequencies) or any(not math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-12)
                                                   for a,b in zip(measured,powers[c])):
            raise ValueError('Native power ratio differs from its independent integral: '+c)
    return validate(dict(schema=SCHEMA, frequencies_hz=list(frequencies),
        normalization='one_watt_incident_at_each_frequency', raw_units='W*s^2',
        raw_transform='finite_dt_weighted_DFT', raw_spectral=raw, normalized_power_w=powers,
        convergence_qualified=False), frequencies)


def from_harmonic(data, frequencies):
    """Transport native harmonic watt integrals; never repair a missing channel."""
    if data.get('schema') != 'metaclaw.hfss-antenna-power/1' or data.get('frequencies_hz') != list(frequencies):
        raise ValueError('Native harmonic power scope differs')
    if data.get('phasor') != 'exp(+jwt)' or data.get('amplitude_convention') != 'peak':
        raise ValueError('Native harmonic phasor and peak-amplitude conventions required')
    keys = dict(incident='incident_power_w', accepted='accepted_power_w',
                radiated='radiated_power_w', copper='copper_loss_w', dielectric='dielectric_loss_w')
    raw = {}
    for channel, key in keys.items():
        values = data[key]
        if not isinstance(values, list) or len(values) != len(frequencies) or any(
            type(v) not in (int, float) or not math.isfinite(v) for v in values):
            raise ValueError('Complete finite harmonic watt array required: '+channel)
        raw[channel] = list(values)
    if any(v <= 0 for v in raw['incident']):
        raise ValueError('Positive native harmonic incident power required')
    powers = {c: [v/p for v,p in zip(raw[c],raw['incident'])] for c in CHANNELS}
    for channel, key in RATIOS.items():
        ratios = data[key]
        if not isinstance(ratios,list) or len(ratios) != len(frequencies) or any(
            type(a) not in (int,float) or not math.isfinite(a)
            or not math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-12)
            for a,b in zip(ratios,powers[channel])):
            raise ValueError('Native harmonic ratio differs from its integral: '+channel)
    return validate(dict(schema=SCHEMA,frequencies_hz=list(frequencies),
        normalization='one_watt_incident_at_each_frequency',raw_units='W',
        raw_transform='native_harmonic_phasor',raw_spectral=raw,normalized_power_w=powers,
        convergence_qualified=False),frequencies)


def merge(records, frequencies):
    if not records or len(records) != len(frequencies):
        raise ValueError('A fresh power response is required for each frequency')
    for row, f in zip(records, frequencies): validate(row,[f])
    units,transform=records[0]['raw_units'],records[0]['raw_transform']
    if any((r['raw_units'],r['raw_transform'])!=(units,transform) for r in records):
        raise ValueError('Cannot merge different native power dimensions')
    return validate(dict(schema=SCHEMA,frequencies_hz=list(frequencies),
        normalization='one_watt_incident_at_each_frequency',raw_units=units,
        raw_transform=transform,convergence_qualified=False,
        **{group:{c:[r[group][c][0] for r in records] for c in CHANNELS}
           for group in ('raw_spectral','normalized_power_w')}), frequencies)
