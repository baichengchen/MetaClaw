"""Exact completed Discrete profile sections for the canonical manual 1/4/0 lane.

This supplements the adaptive-only canary parser; it does not replace its
identity, allocation, terminal, or GPU checks. Frequency roster semantics match
metaclaw_hfss.batch.result_validation._discrete_profile_roster, without its Auto-HPC
policy or dependency on the unrelated batch runtime.
"""
from __future__ import annotations

import math
import re

SCHEMA = "metaclaw.hfss-canonical-discrete-resource-contract/1"
_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_SCALE = {"Hz": 1., "kHz": 1e3, "MHz": 1e6, "GHz": 1e9, "THz": 1e12}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def from_study(study, *, excitation_count):
    sweeps = study.get("sweeps")
    require(isinstance(sweeps, list) and len(sweeps) == 1, "Canonical discrete resource check requires one sweep")
    sweep = sweeps[0]
    require(sweep.get("sweep_type") == "Discrete", "Canonical resource sweep must be Discrete")
    def hz(value):
        require(isinstance(value, dict) and set(value) == {"value", "unit"}, "Explicit native frequency required")
        number, unit = value["value"], value["unit"]
        require(type(number) in (int, float) and math.isfinite(number) and number > 0 and unit in _SCALE,
                "Invalid native frequency")
        return number * _SCALE[unit]
    if "frequencies" in sweep:
        require(isinstance(sweep["frequencies"], list) and 1 <= len(sweep["frequencies"]) <= 1024
                and not any(key in sweep for key in ("start", "stop", "points")), "Exact discrete roster is invalid")
        frequencies = [hz(value) for value in sweep["frequencies"]]
        require(all(a < b for a, b in zip(frequencies, frequencies[1:])), "Exact discrete roster must increase")
        return {"schema": SCHEMA, "sweep": sweep["name"], "excitation_count": excitation_count, "frequency_hz": frequencies}
    count = sweep.get("points")
    require(type(count) is int and 3 <= count <= 101, "Canonical discrete frequency count is invalid")
    low, high = hz(sweep["start"]), hz(sweep["stop"])
    require(low < high, "Discrete frequency band is invalid")
    return {"schema": SCHEMA, "sweep": sweep["name"], "excitation_count": excitation_count,
            "frequency_hz": [low + (high-low)*i/(count-1) for i in range(count)]}


def sections(lines, contract, *, process_start, process_end, adaptive_frequency):
    require(isinstance(contract, dict) and set(contract) == {"schema", "sweep", "excitation_count", "frequency_hz"}
            and contract["schema"] == SCHEMA, "Discrete resource contract shape differs")
    sweep, expected, ports = contract["sweep"], contract["frequency_hz"], contract["excitation_count"]
    require(isinstance(sweep, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,63}", sweep), "Invalid discrete sweep name")
    require(type(ports) is int and ports >= 1, "Explicit native excitation count required")
    require(isinstance(expected, list) and 1 <= len(expected) <= 1024 and
            all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in expected) and
            expected == sorted(set(expected)), "Exact increasing finite discrete roster required")
    prefix = rf"\s*Solution\s*-\s*{re.escape(sweep)}\s{{2,}}"
    starts = [i for i,line in enumerate(lines) if re.fullmatch(prefix+r"Discrete HFSS Frequency Sweep(?:,.*)?\s*", line)]
    ends = [i for i,line in enumerate(lines) if re.fullmatch(prefix+r"Elapsed Time:\s*\d+:\d+:\d+\s*", line)]
    require(len(starts) == len(ends) == 1 and process_start < starts[0] < ends[0] < process_end,
            "One exact completed Discrete sweep inside the current process required")
    start, end = starts[0], ends[0]
    require([i for i,line in enumerate(lines) if re.match(r"\s*Solution\s*-",line)] == [start,end],
            "Unbound or repeated solution sections present")
    band = re.compile(rf"\s*From\s+({_NUMBER})(Hz|kHz|MHz|GHz|THz)\s+to\s+({_NUMBER})(Hz|kHz|MHz|GHz|THz),\s*(\d+) Frequencies\s*")
    bands = [(i,band.fullmatch(line)) for i,line in enumerate(lines) if re.match(r"\s*From\s+",line)]
    single = re.compile(rf"\s*Single frequency simulation at\s+({_NUMBER})(Hz|kHz|MHz|GHz|THz)\s*")
    singles = [(i,single.fullmatch(line)) for i,line in enumerate(lines) if "Single frequency simulation" in line]
    if len(expected) == 1:
        require(not bands and len(singles) == 1 and start < singles[0][0] < end and singles[0][1] is not None,
                "Discrete single-frequency summary missing or ambiguous")
        match = singles[0][1]
        require(math.isclose(float(match[1])*_SCALE[match[2]],expected[0],rel_tol=1e-12,abs_tol=0),
                "Discrete single-frequency summary differs from request")
    else:
        require(not singles and len(bands) == 1 and start < bands[0][0] < end and bands[0][1] is not None, "Discrete band summary missing or ambiguous")
        match = bands[0][1]
        require(int(match[5]) == len(expected) and
                math.isclose(float(match[1])*_SCALE[match[2]],expected[0],rel_tol=1e-12) and
                math.isclose(float(match[3])*_SCALE[match[4]],expected[-1],rel_tol=1e-12), "Discrete summary differs from requested frequencies")
    launched = re.compile(rf"\s*Frequency\s*-\s*({_NUMBER})(Hz|kHz|MHz|GHz|THz)\s+.+")
    cached = re.compile(rf"\s*Frequency:\s*({_NUMBER})(Hz|kHz|MHz|GHz|THz) has already been solved\s*")
    records = []
    for i,line in enumerate(lines):
        if not (re.match(r"\s*Frequency\s*-",line) or "has already been solved" in line):
            continue
        match = launched.fullmatch(line); kind = "solved_in_profile"
        if match is None:
            match = cached.fullmatch(line); kind = "native_cache_reuse"
        require(match is not None and start < i < end, "Unbound or malformed discrete frequency row")
        records.append({"frequency_hz": float(match[1])*_SCALE[match[2]], "profile_observation": kind, "line": i+1})
    actual = sorted(row["frequency_hz"] for row in records)
    require(len(actual) == len(expected) and len(set(actual)) == len(actual) and
            all(math.isclose(a,b,rel_tol=1e-12,abs_tol=0) for a,b in zip(actual,expected)), "Discrete profile frequency roster differs")
    adaptive = re.fullmatch(rf"\s*({_NUMBER})\s*(Hz|kHz|MHz|GHz|THz)\s*", adaptive_frequency)
    require(adaptive is not None, "Explicit adaptive frequency required for discrete cache binding")
    cached_rows = [row for row in records if row["profile_observation"] == "native_cache_reuse"]
    require(len(cached_rows) <= 1 and all(math.isclose(row["frequency_hz"], float(adaptive[1])*_SCALE[adaptive[2]],
                rel_tol=1e-12,abs_tol=0) for row in cached_rows), "Fresh discrete cache may only reuse this process's adaptive frequency")
    for line in lines:
        if re.match(r"\s*Field Recovery(?:\s|$)", line):
            match = re.fullmatch(r".*\bExcitations:\s*(\d+)\b.*", line)
            require(match is not None and int(match[1]) == ports, "Adaptive or discrete excitation count differs")
    matrices = []
    for offset,row in enumerate(records):
        first = row["line"]
        stop = records[offset+1]["line"]-1 if offset+1 < len(records) else end
        indices = [i for i in range(first,stop) if re.match(r"\s*Matrix Solve(?:\s|$)",lines[i])]
        if row["profile_observation"] == "native_cache_reuse":
            require(not indices, "Cached discrete point contains a new matrix solve")
            continue
        require(len(indices) == 1, "Discrete frequency Matrix Solve absent or ambiguous")
        i = indices[0]
        match = re.fullmatch(r"\s*Matrix Solve\s{2,}.*\bCores:\s*(\d+),.*",lines[i])
        require(match is not None and int(match[1]) == 4, "Discrete Matrix Solve does not prove Cores:4")
        recovery = [j for j in range(first,stop) if re.match(r"\s*Field Recovery(?:\s|$)",lines[j])]
        require(len(recovery) == 1 and i < recovery[0], "Discrete field recovery absent or ambiguous")
        match = re.fullmatch(r".*\bExcitations:\s*(\d+)\b.*",lines[recovery[0]])
        require(match is not None and int(match[1]) == ports, "Discrete excitation count differs")
        matrices.append({"line":i+1,"cores":4,"frequency_hz":row["frequency_hz"]})
    summaries = [i for i,line in enumerate(lines) if re.match(r"\s*Frequency Sweep\s{2,}.*Max number of processes/frequency:",line)]
    cache_only = len(expected) == 1 and len(cached_rows) == 1 and not matrices
    if cache_only:
        # v242 reuses the just-completed adaptive solution without launching a
        # second process. Its sweep summary contains elapsed time/memory only;
        # the caller still requires every adaptive matrix and resource row.
        require(not summaries, "Cache-only sweep unexpectedly reports launched resources")
        terminal = [i for i,line in enumerate(lines) if re.fullmatch(
            r"\s*Frequency Sweep\s{2,}Elapsed Time:\s*00:00:00,\s*Total Memory:\s*0 Bytes\s*", line)]
        require(len(terminal) == 1 and end < terminal[0] < process_end,
                "Cache-only sweep has no exact zero-work terminal summary")
        summary_index = terminal[0]
    else:
        require(len(summaries) == 1 and end < summaries[0] < process_end, "Discrete resource summary missing or out of scope")
        match = re.fullmatch(r".*Max number of processes/frequency:\s*(\d+),\s*Total number of cores:\s*(\d+)\s*",lines[summaries[0]])
        require(match is not None and (int(match[1]),int(match[2])) == (1,4), "Discrete summary does not prove one process and four cores")
        summary_index = summaries[0]
    return {"start_index":start,"end_index":end,"summary_index":summary_index,"matrix_rows":matrices,
            "reused_current_adaptive_solution_only":cache_only,
            "frequency_observations":records,"requested_frequency_hz":list(expected),
            "stored_field_presence_verified":False,"per_frequency_convergence_verified":False}
