"""Queries on a caller-supplied native object; no file opening or extraction.

Useful for independently exercising the same documented API and polygon
contract used by the in-deck Ruby observer. Availability is not connectivity.
"""
def _read(obj,name,*args):
    value=getattr(obj,name)
    return value(*args) if callable(value) else value

def terminal_support(native,ref,*,max_polygons=100000,max_vertices=1000000):
    if any(type(v) is not int or v<=0 for v in (max_polygons,max_vertices)):
        raise ValueError('Positive integer query limits required')
    result={'query_status':'NO_NET_TERMINAL_REFERENCE','regions':[],
        'coordinate_frame':'NATIVE_NET_CIRCUIT_LOCAL','additional_transform':'IDENTITY',
        'physical_open_inferred':False,'retrieval_method':'LayoutToNetlist.shapes_of_terminal'}
    if native is None or not hasattr(native,'shapes_of_terminal'):
        return {**result,'query_status':'UNSUPPORTED_API'}
    if ref is None:return result
    try:
        chunks=_read(native,'shapes_of_terminal',ref);pending=[];polygons=vertices=0
        for index,region in (chunks or {}).items():
            if type(index) is not int or index<0:raise ValueError('Native layer index must be integer')
            geometry=[]
            for polygon in _read(region,'each'):
                polygons+=1
                if polygons>max_polygons:raise OverflowError('Native polygon limit exceeded')
                def ring(points):
                    nonlocal vertices
                    output=[]
                    for point in points:
                        vertices+=1
                        if vertices>max_vertices:raise OverflowError('Native vertex limit exceeded')
                        xy=[_read(point,'x'),_read(point,'y')]
                        if any(type(v) is not int for v in xy):raise ValueError('Integer DBU coordinates required')
                        output.append(xy)
                    if len(output)<3:raise ValueError('Polygon ring requires three vertices')
                    return output
                geometry.append({'outer_dbu':ring(_read(polygon,'each_point_hull')),
                    'holes_dbu':[ring(_read(polygon,'each_point_hole',i)) for i in range(_read(polygon,'holes'))]})
            if geometry:pending.append({'native_layer_index':index,'polygons':geometry})
        return {**result,'query_status':'OBSERVED' if pending else 'EMPTY_NATIVE_QUERY','regions':pending}
    except Exception as error:
        return {**result,'query_status':'LIMIT_EXCEEDED' if isinstance(error,OverflowError) else 'QUERY_ERROR',
            'error':{'type':type(error).__name__,'message':str(error)}}
