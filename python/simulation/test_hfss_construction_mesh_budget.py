"""Offline size-guard and timing regressions with closed binary STL prisms."""

from collections import Counter
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import threading
import time

import numpy as np
import pytest

from simulation.adapters.hfss_construction import mesh_preflight


FACET = np.dtype([
    ("normal", "<f4", (3,)),
    ("vertices", "<f4", (3, 3)),
    ("attribute", "<u2"),
])
ASCII_FACET = (
    b"facet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\n"
    b"vertex 0 1 0\nendloop\nendfacet\n"
)


@pytest.fixture
def mesh_scratch():
    root = Path(__file__).resolve().parents[2] / "tmp"
    root.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=root, prefix="hfss-stl-budget-") as folder:
        yield Path(folder)


def write_prism(path, sides, layers):
    """Distinct outward triangles on the caps and every layer of each wall."""
    theta = np.arange(sides) * (2 * np.pi / sides)
    ring = np.column_stack((8 * np.cos(theta), 8 * np.sin(theta)))
    points = np.empty((layers + 1, sides, 3), dtype=np.float32)
    points[:, :, :2] = ring
    points[:, :, 2] = np.linspace(-3, 1, layers + 1)[:, None]
    next_points = np.roll(points, -1, axis=1)
    count = 2 * sides * (layers + 1)
    facets = np.zeros(count, dtype=FACET)
    walls = facets["vertices"][:-2 * sides].reshape(layers, sides, 2, 3, 3)
    walls[:, :, 0] = np.stack((points[:-1], next_points[:-1], next_points[1:]), axis=2)
    walls[:, :, 1] = np.stack((points[:-1], next_points[1:], points[1:]), axis=2)
    floor, roof = facets["vertices"][-2 * sides:].reshape(2, sides, 3, 3)
    floor[:, 0] = (0, 0, -3)
    floor[:, 1] = next_points[0]
    floor[:, 2] = points[0]
    roof[:, 0] = (0, 0, 1)
    roof[:, 1] = points[-1]
    roof[:, 2] = next_points[-1]
    vertices = facets["vertices"]
    normals = np.cross(vertices[:, 1] - vertices[:, 0], vertices[:, 2] - vertices[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    assert np.all(lengths > 0)
    facets["normal"] = normals / lengths[:, None]
    with path.open("wb") as stream:
        stream.write(b"solid synthetic prism".ljust(80, b" "))
        stream.write(struct.pack("<I", count))
        facets.tofile(stream)
    assert path.stat().st_size == 84 + 50 * count
    return count


@pytest.mark.parametrize(("shape", "sides", "layers"), [
    ("pentagon", 5, 24_000),
    ("polygonal_circle", 256, 640),
])
def test_dense_stl_refused_in_seconds_before_handoff(mesh_scratch, shape, sides, layers):
    source = mesh_scratch / f"{shape}.STL"
    faces = write_prism(source, sides, layers)
    assert 200_000 <= faces <= 500_000
    started = time.perf_counter()
    with pytest.raises(ValueError) as captured:
        mesh_preflight.prepare_stl_placements({"first": source, "second": source})
    elapsed = time.perf_counter() - started
    diagnostic = str(captured.value).replace(",", "").replace("_", "")
    assert str(faces) in diagnostic and "20000" in diagnostic
    assert source.name in str(captured.value)
    assert elapsed < 5.0
    print(f"{shape}: {faces:,} source triangles refused in {elapsed:.6f} s")


def test_binary_at_budget_passes_unchanged(mesh_scratch):
    source = mesh_scratch / "at-budget.stl"
    assert write_prism(source, 5, 1_999) == 20_000
    original = source.read_bytes()
    result = mesh_preflight.prepare_meshes([source])[source.resolve()]
    assert result.path == source.resolve()
    assert result.source_triangles == 20_000
    assert source.read_bytes() == original
    assert list(source.parent.iterdir()) == [source]


def test_ascii_at_and_over_budget(mesh_scratch):
    path = mesh_scratch / "ascii.stl"
    for count in (1, 20_000, 20_001):
        path.write_bytes(b"solid flat\n" + ASCII_FACET * count + b"endsolid flat\n")
        if count <= 20_000:
            assert mesh_preflight.check_stl_budget(path) == count
        else:
            with pytest.raises(ValueError, match=r"20[,_]?000"):
                mesh_preflight.check_stl_budget(path)


@pytest.mark.parametrize("damaged", ["declared_count", "truncated", "text"])
def test_malformed_mesh_fails_before_handoff(mesh_scratch, damaged):
    path = mesh_scratch / "broken.stl"
    if damaged == "text":
        path.write_bytes(b"solid broken\nfacet normal 0 0 1\nendsolid broken\n")
    else:
        write_prism(path, 5, 1)
        raw = path.read_bytes()
        if damaged == "declared_count":
            raw = raw[:80] + struct.pack("<I", 1) + raw[84:]
        else:
            raw = raw[:-1]
        path.write_bytes(raw)
    with pytest.raises(ValueError):
        mesh_preflight.prepare_meshes([path])


def test_ambiguous_ascii_solid_header_cannot_hide_facet(mesh_scratch):
    path = mesh_scratch / "ambiguous.stl"
    hidden_facet = b" ".join(ASCII_FACET.split())
    path.write_bytes(b"solid fixture " + hidden_facet + b"\n" + ASCII_FACET + b"endsolid fixture\n")
    with pytest.raises(ValueError):
        mesh_preflight.check_stl_budget(path)


def test_unbounded_ascii_metadata_stops_before_scanning_body(mesh_scratch, monkeypatch):
    path = mesh_scratch / "padded.stl"
    path.write_bytes(b"solid " + b"x" * 4_096 + b"\n" + ASCII_FACET + b"endsolid\n")
    monkeypatch.setattr(mesh_preflight, "MAX_ASCII_STL_BYTES", 512)
    with pytest.raises(ValueError):
        mesh_preflight.check_stl_budget(path)


def test_scene_admission_overlaps_distinct_parts_and_deduplicates_placements(mesh_scratch, monkeypatch):
    sources = [mesh_scratch / name for name in ("left.stl", "right.stl")]
    for source in sources:
        write_prism(source, 5, 1)
    original_prepare = mesh_preflight.prepare_mesh
    barrier = threading.Barrier(len(sources), timeout=5)
    observed = Counter()
    lock = threading.Lock()

    def concurrent_prepare(path):
        with lock:
            observed[Path(path).resolve()] += 1
        barrier.wait()
        return original_prepare(path)

    monkeypatch.setattr(mesh_preflight, "prepare_mesh", concurrent_prepare)
    placements = {"left": sources[0], "right": sources[1], "left-2": str(sources[0])}
    result = mesh_preflight.prepare_stl_placements(placements)
    assert set(result) == {"left", "right", "left-2"}
    assert result["left"] is result["left-2"]
    assert observed == Counter({path.resolve(): 1 for path in sources})
    assert all(part.source_triangles == 20 for part in result.values())


def test_different_source_after_preflight_refuses_reuse(mesh_scratch):
    path = mesh_scratch / "part.stl"
    write_prism(path, 5, 1)
    admitted = mesh_preflight.prepare_mesh(path)
    assert admitted.check_source(path) == path.resolve()
    other = mesh_scratch / "other.stl"
    write_prism(other, 5, 1)
    with pytest.raises(ValueError):
        admitted.check_source(other)
    write_prism(path, 5, 2)
    with pytest.raises(ValueError):
        admitted.check_source()


@pytest.mark.parametrize("extension", [".STEP", ".stp"])
def test_native_cad_keeps_source_path_and_contents(mesh_scratch, extension):
    source = mesh_scratch / ("fixture" + extension)
    contents = b"ISO-10303-21;\nEND-ISO-10303-21;\n"
    source.write_bytes(contents)
    result = mesh_preflight.prepare_meshes([source])[source.resolve()]
    assert result.path == source.resolve()
    assert result.source_triangles is None
    assert source.read_bytes() == contents
    with pytest.raises(ValueError):
        mesh_preflight.prepare_stl_placements({"declared_stl": source})
