"""Supplied native-object fixtures only: no layout extraction or database read."""
import pytest
from metaclaw_solvers.rfic_array.extraction_queries import terminal_support

def test_missing_empty_failed_queries_are_not_physical_opens():
    class Empty:
        def shapes_of_terminal(self,ref):return {}
    class Failed:
        def shapes_of_terminal(self,ref):raise RuntimeError('unsupported occurrence')
    for obj,ref,status in [(None,object(),'UNSUPPORTED_API'),(Empty(),None,'NO_NET_TERMINAL_REFERENCE'),
        (Empty(),object(),'EMPTY_NATIVE_QUERY'),(Failed(),object(),'QUERY_ERROR')]:
        row=terminal_support(obj,ref)
        assert row['query_status']==status and row['regions']==[]
        assert row['physical_open_inferred'] is False

def test_real_polygon_hole_survives_query_without_double_transform():
    db=pytest.importorskip('klayout.db')
    poly=db.Polygon(db.Box(100,200,160,260));poly.insert_hole(db.Box(110,210,130,230))
    class Supplied:
        def shapes_of_terminal(self,ref):return {7:db.Region(poly),8:db.Region()}
    row=terminal_support(Supplied(),object())
    assert row['query_status']=='OBSERVED' and len(row['regions'])==1
    polygon=row['regions'][0]['polygons'][0]
    assert set(map(tuple,polygon['outer_dbu']))=={(100,200),(160,200),(160,260),(100,260)}
    assert len(polygon['holes_dbu'])==1
    assert row['additional_transform']=='IDENTITY'
    limited=terminal_support(Supplied(),object(),max_vertices=3)
    assert limited['query_status']=='LIMIT_EXCEEDED' and limited['regions']==[]

def test_empty_layer_chunks_do_not_become_observed_regions():
    db=pytest.importorskip('klayout.db')
    class Empty:
        def shapes_of_terminal(self,ref):return {17:db.Region()}
    row=terminal_support(Empty(),object())
    assert row['query_status']=='EMPTY_NATIVE_QUERY' and row['regions']==[]
