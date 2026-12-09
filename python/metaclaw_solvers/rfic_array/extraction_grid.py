"""Lossless physical-mask view on the local extractor's required 1 nm grid.

The source GDS is never edited. The selected root is flattened into a separate
analysis view using an exact integer coordinate scale. This is representation
preparation, not a geometry repair, extraction result, or process qualification.
"""
from collections import Counter
from decimal import Decimal
from pathlib import Path

SCHEMA = 'metahz.rfic-extraction-grid-view/1'
TARGET_DBU_UM = '0.001'
MAX_BYTES = 64*1024**2
RULES = (
    'npn13G2_c = npn13G2_dev.sized(-1.nm)',
    'npn13G2_tc = npn13G2_dev.not(npn13G2_c).interacting(npn13G2_c_pin)',
)


def _authority(deck_root):
    path=Path(deck_root).resolve()/'rule_decks/bjt_derivations.lvs'
    lines=path.read_text(encoding='utf-8').splitlines()
    if any(lines.count(rule)!=1 for rule in RULES):
        raise ValueError('Exact local 1nm collector derivation authority changed or absent')
    return {'path':str(path),'lines':[{'number':lines.index(rule)+1,'text':rule} for rule in RULES],
            'requirement':'1 nm erosion must be representable; no native success inferred'}


def _read(path,top_cell):
    import pya
    path=Path(path).resolve()
    if not path.is_file() or not 0<path.stat().st_size<=MAX_BYTES:
        raise ValueError('Bounded nonempty source/view GDS required')
    layout=pya.Layout();layout.read(str(path));top=layout.cell(top_cell)
    if top is None or top_cell not in [c.name for c in layout.top_cells()]:
        raise ValueError('Named analysis top must be an actual root cell')
    dbu=Decimal(str(layout.dbu))
    if not dbu.is_finite() or dbu<=0:raise ValueError('Positive finite source DBU required')
    return layout,top


def _scale(dbu):
    ratio=Decimal(str(dbu))/Decimal(TARGET_DBU_UM)
    if ratio!=ratio.to_integral_value() or not 1<=ratio<=1000:
        raise ValueError('Only exact integer refinement onto 1nm grid is supported')
    return int(ratio)


def _expected(source,top_cell):
    import pya
    original,top=_read(source,top_cell);scale=_scale(original.dbu)
    out=pya.Layout();out.dbu=float(TARGET_DBU_UM);cell=out.create_cell(top_cell)
    masks=0;labels=0
    for index in original.layer_indexes():
        info=original.get_info(index);dst=out.layer(info)
        iterator=top.begin_shapes_rec(index)
        while not iterator.at_end():
            shape=iterator.shape();tr=iterator.trans()
            if tr.mag!=1 or tr.angle not in (0,90,180,270):
                raise ValueError('Nonunit/nonorthogonal hierarchy transform requires another reviewed grid mapping')
            if shape.is_text():
                text=shape.text.transformed(tr)
                transformed=pya.Text(text.string,pya.Trans(
                    text.trans.angle,text.trans.is_mirror(),text.x*scale,text.y*scale))
                transformed.size=text.size*scale;transformed.font=text.font
                transformed.halign=text.halign;transformed.valign=text.valign
                cell.shapes(dst).insert(transformed);labels+=1
            elif shape.is_box() or shape.is_polygon() or shape.is_path():
                if shape.is_path() and shape.path.width%2:
                    raise ValueError('Odd-width path has sub-source-grid edges; explicit exact representation required')
                polygon=shape.polygon.transformed(tr)
                scaled=pya.Polygon([pya.Point(p.x*scale,p.y*scale) for p in polygon.each_point_hull()])
                for h in range(polygon.holes()):
                    scaled.insert_hole([pya.Point(p.x*scale,p.y*scale) for p in polygon.each_point_hole(h)])
                cell.shapes(dst).insert(scaled);masks+=1
            else:
                raise ValueError('Unsupported source shape; cannot silently omit analysis geometry')
            iterator.next()
    if not masks:raise ValueError('No physical polygons in selected analysis root')
    return original,out,dict(source_dbu_um=original.dbu,target_dbu_um=float(TARGET_DBU_UM),
        integer_scale=scale,polygon_occurrences=masks,label_occurrences=labels)


def _snapshot(layout,top_cell):
    import pya
    top=layout.cell(top_cell);regions={};labels=[]
    for index in layout.layer_indexes():
        info=layout.get_info(index);key=(info.layer,info.datatype)
        iterator=top.begin_shapes_rec(index)
        while not iterator.at_end():
            shape=iterator.shape();tr=iterator.trans()
            if shape.is_text():
                text=shape.text.transformed(tr)
                labels.append((key,text.string,text.x,text.y,text.trans.rot,text.size,
                               text.font,str(text.halign),str(text.valign)))
            elif shape.is_box() or shape.is_polygon() or shape.is_path():
                regions.setdefault(key,pya.Region()).insert(shape.polygon.transformed(tr))
            else:raise ValueError('Unsupported analysis-view object')
            iterator.next()
    return regions,Counter(labels)


def _physical_labels(layout,top_cell):
    """Independent physical-coordinate readback; does not call the view builder."""
    unit=Decimal(str(layout.dbu));labels=[]
    top=layout.cell(top_cell)
    for index in layout.layer_indexes():
        info=layout.get_info(index);iterator=top.begin_shapes_rec(index)
        while not iterator.at_end():
            shape=iterator.shape()
            if shape.is_text():
                text=shape.text.transformed(iterator.trans())
                labels.append((info.layer,info.datatype,text.string,
                    Decimal(text.x)*unit,Decimal(text.y)*unit,
                    text.trans.angle,text.trans.is_mirror(),Decimal(text.size)*unit,
                    text.font,str(text.halign),str(text.valign)))
            iterator.next()
    return Counter(labels)


def _compare_original_labels(original,actual,top_cell):
    if _physical_labels(original,top_cell)!=_physical_labels(actual,top_cell):
        raise ValueError('Original physical label string/position/orientation/size differs from analysis view')
    return {'original_physical_labels_equal':True}


def _compare(expected,actual,top_cell):
    import pya
    if actual.dbu!=float(TARGET_DBU_UM):raise ValueError('Analysis view is not on exact 1nm DBU')
    if len(list(actual.top_cells()))!=1 or actual.top_cell().name!=top_cell or actual.top_cell().child_instances():
        raise ValueError('Expected isolated flattened analysis root')
    left,labels=_snapshot(expected,top_cell);right,other=_snapshot(actual,top_cell)
    differences=[]
    for layer in sorted(set(left)|set(right)):
        xor=left.get(layer,pya.Region())^right.get(layer,pya.Region())
        if not xor.is_empty():differences.append({'layer':list(layer),'xor_area_target_dbu2':xor.area()})
    if differences:raise ValueError('Physical mask mismatch on common 1nm grid: '+str(differences))
    if labels!=other:raise ValueError('Physical label string/position/orientation/size differs')
    return {'physical_mask_xor_area_target_dbu2':0,'physical_labels_equal':True,
            'comparison_grid_um':float(TARGET_DBU_UM)}


def write_view(source,target,*,top_cell,deck_root):
    """Create-only analysis view and reopen-check; requires a bounded caller."""
    source=Path(source).resolve();target=Path(target).resolve()
    if source==target or target.exists():raise ValueError('Analysis view must be new; original is immutable')
    authority=_authority(deck_root)
    original,expected,counts=_expected(source,top_cell)
    target.parent.mkdir(parents=True,exist_ok=True)
    expected.write(str(target))
    actual,_=_read(target,top_cell);verified=_compare(expected,actual,top_cell)
    verified.update(_compare_original_labels(original,actual,top_cell))
    return dict(schema=SCHEMA,top_cell=top_cell,**counts,authority=authority,
        representation='selected_root_flattened_integer_grid_refinement',
        original_geometry_modified=False,original_hierarchy_retained_in_source=True,
        source_pcell_grid_um=original.dbu,**verified,
        extraction_executed=False,physical_qualified=False,
        limitations=['GDS element/cell properties and hierarchy are retained in the original, not copied into the flat analysis view.',
                     'Physical masks and labels are equivalent; collector recognition still requires native verification.'])


def verify_view(source,target,*,top_cell,representation,deck_root=None):
    """Recompute physical equivalence; never trust a stored PASS or XOR scalar."""
    if not isinstance(representation,dict) or representation.get('schema')!=SCHEMA:
        raise ValueError('Explicit extraction-grid representation required')
    declared=representation.get('authority',{})
    bound_root=Path(declared['path']).parent.parent
    authority=_authority(bound_root if deck_root is None else deck_root)
    if authority!=declared:raise ValueError('Extraction-grid process authority differs')
    original,expected,counts=_expected(source,top_cell)
    for key,value in counts.items():
        if type(representation.get(key)) is not type(value) or representation[key]!=value:
            raise ValueError('Extraction-grid representation differs: '+key)
    if (representation.get('top_cell')!=top_cell or representation.get('source_pcell_grid_um')!=original.dbu
            or representation.get('original_geometry_modified') is not False
            or representation.get('representation')!='selected_root_flattened_integer_grid_refinement'):
        raise ValueError('Extraction-grid source semantics differ')
    actual,_=_read(target,top_cell)
    verified=_compare(expected,actual,top_cell)
    verified.update(_compare_original_labels(original,actual,top_cell))
    return dict(verified,source_dbu_um=original.dbu,
                target_dbu_um=actual.dbu,integer_scale=counts['integer_scale'],physical_qualified=False)
