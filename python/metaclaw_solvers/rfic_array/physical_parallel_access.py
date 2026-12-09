"""Opt-in M2/Via2/M3 access for actual IHP RF-MOS diffusion fingers.

Checks a named local rule subset, not foundry DRC or RF qualification. No solver.
"""
from decimal import Decimal
from pathlib import Path
import json

VARIANT='parallel_fingers_v1'
REVISION='ihp-rfmos-parallel-access-20261003-v1'


def _rules(source):
    source=Path(source).resolve()
    pdk=source.parents[3]
    deck=pdk/'libs.tech/klayout/tech/drc/rule_decks'
    tech=json.loads((deck/'sg13g2_tech_default.json').read_text(encoding='utf-8'))['drc_rules']
    pcell=json.loads((source/'sg13g2_tech.json').read_text(encoding='utf-8'))['techParams']
    values={key:Decimal(str(tech[key])) for key in ('Vn_a','Vn_b','Vn_c','Vn_c1','Mn_a','Mn_b','Mn_c')}
    if any(Decimal(str(pcell[key]))!=value for key,value in values.items()):
        raise ValueError('PCell and actual DRC rule dimensions disagree')
    for filename,terms in [('beol/5_20_vian.drc',('via2_drw','Vn_a','Vn_b','Vn_c')),
                           ('beol/5_17_metaln.drc',('metal3_drw','Mn_a','Mn_b'))]:
        text=(deck/filename).read_text(encoding='utf-8')
        if any(term not in text for term in terms):raise ValueError('Reviewed access rule scope absent')
    layer_path=pdk/'libs.tech/klayout/tech/lvs/rule_decks/layers_definitions.lvs'
    text=layer_path.read_text(encoding='utf-8')
    if any(line not in text for line in ('metal2_drw = get_polygons(10, 0)',
        'via2_drw = get_polygons(29, 0)','metal3_drw = get_polygons(30, 0)')):
        raise ValueError('Actual source access layer mapping differs')
    return values,{'rule_data':str(deck/'sg13g2_tech_default.json'),
        'rule_sources':[str(deck/'beol/5_20_vian.drc'),str(deck/'beol/5_17_metaln.drc'),str(layer_path)],
        'values_um':{key:str(value) for key,value in values.items()},
        'landing_margin':'Vn_c1=.05 is a conservative source-table margin; not a claim every enclosure rule was checked'}


def apply(layout,cell,*,pdk_source,fingers,pins,omit_last_via=False):
    """Modify only the caller's new candidate cell; original retained GDS untouched."""
    import pya
    if type(fingers) is not int or fingers not in (2,8):
        raise ValueError('Reviewed parallel access supports exact two/eight-finger candidates')
    if type(omit_last_via) is not bool:raise ValueError('Explicit diagnostic omission flag required')
    rules,authority=_rules(pdk_source)
    unit=Decimal(str(layout.dbu))
    def grid(value):
        number=Decimal(value)/unit
        if number!=number.to_integral_value():raise ValueError('Access dimension is off source grid')
        return int(number)
    via=grid(rules['Vn_a']);margin=grid(max(rules['Vn_c1'],rules['Vn_c'],rules['Mn_c']))
    width=max(grid(rules['Mn_a']),via+2*margin)
    if via%2 or width%2:raise ValueError('Centered access geometry requires even integer widths')
    m2=layout.layer(10,0);v2=layout.layer(29,0);m3=layout.layer(30,0)
    if not pya.Region(cell.begin_shapes_rec(v2)).is_empty() or not pya.Region(cell.begin_shapes_rec(m3)).is_empty():
        raise ValueError('Existing M3/Via2 geometry requires an explicitly reviewed collision mapping')
    base=pya.Region(cell.begin_shapes_rec(m2)).merged()
    strips=sorted(list(base.each()),key=lambda poly:poly.bbox().bottom)
    if len(strips)!=fingers+1 or any(poly.area()!=poly.bbox().area() for poly in strips):
        raise ValueError('Expected ng+1 separate rectangular source M2 strips')
    boxes=[poly.bbox() for poly in strips]
    if len({(b.left,b.right,b.height()) for b in boxes})!=1:
        raise ValueError('Source diffusion strip dimensions differ')
    by_name={pin['terminal']:pin for pin in pins}
    for name,index in [('S',0),('D',1)]:
        # Pins originate from integer PCell labels; undo only float transport
        # roundoff, never round a proposed route dimension onto a legal grid.
        xy=[round(x/layout.dbu) for x in by_name[name]['anchor_um']]
        if any(abs(x*layout.dbu-value)>1e-10 for x,value in zip(xy,by_name[name]['anchor_um'])):
            raise ValueError('Source pin anchor is not on its declared grid')
        if not strips[index].inside(pya.Point(*xy)):
            raise ValueError('Frozen S/D anchor does not identify the first two M2 strips')
    pitch=boxes[1].center().y-boxes[0].center().y
    if pitch<=0 or any(boxes[i].center().y!=boxes[0].center().y+i*pitch for i in range(len(boxes))):
        raise ValueError('Source strip pitch is not uniform')
    # Rails at source-strip quartiles; actual geometry sets the coordinate frame.
    xs=[boxes[0].left+round(boxes[0].width()*fraction/4) for fraction in (1,3)]
    if xs[1]-xs[0]-width<grid(rules['Mn_b']):raise ValueError('M3 rails violate reviewed spacing')
    landings=[];vias=[];rail_boxes=[]
    for i,box in enumerate(boxes):
        x=xs[i%2];y=box.center().y
        landing=pya.Box(x-width//2,y-width//2,x+width//2,y+width//2)
        cut=pya.Box(x-via//2,y-via//2,x+via//2,y+via//2)
        if (pya.Region(landing)&pya.Region(strips[i])).is_empty():raise ValueError('Landing misses intended strip')
        for j,other in enumerate(strips):
            if i!=j and not pya.Region(landing).separation_check(pya.Region(other),grid(rules['Mn_b'])).is_empty():
                raise ValueError('Landing touches or approaches another diffusion strip')
        if not (pya.Region(cut)-pya.Region(landing)).is_empty():raise ValueError('Via not enclosed by landing')
        landings.append(landing)
        if not (omit_last_via and i==len(boxes)-1):vias.append(cut)
    for parity,x in enumerate(xs):
        ys=[box.center().y for i,box in enumerate(boxes) if i%2==parity]
        rail_boxes.append(pya.Box(x-width//2,min(ys)-width//2,x+width//2,max(ys)+width//2))
    added_m2=pya.Region();cuts=pya.Region();rails=pya.Region()
    for box in landings:added_m2.insert(box)
    for box in vias:cuts.insert(box)
    for box in rail_boxes:rails.insert(box)
    if not cuts.space_check(grid(rules['Vn_b'])).is_empty():raise ValueError('Via2 spacing fails')
    if not rails.space_check(grid(rules['Mn_b'])).is_empty() or not rails.width_check(grid(rules['Mn_a'])).is_empty():
        raise ValueError('M3 width/spacing fails')
    # Every square cut has the conservative margin in both source landing and rail.
    for cut in vias:
        expanded=pya.Region(cut.enlarged(margin))
        if not (expanded-(base+added_m2)).is_empty() or not (expanded-rails).is_empty():
            raise ValueError('Via2 enclosure fails on one of the two conductors')
    cell.shapes(m2).insert(added_m2);cell.shapes(v2).insert(cuts);cell.shapes(m3).insert(rails)
    return {'variant':VARIANT,'revision':REVISION,'finger_count':fingers,
        'authority':authority,'source_dbu_um':layout.dbu,'source_strip_bboxes_dbu':[str(b) for b in boxes],
        'approved_additions':{'10/0':[str(b) for b in landings], '29/0':[str(b) for b in vias],
                              '30/0':[str(b) for b in rail_boxes]},
        'omitted_last_via':omit_last_via,'via_count':len(vias),
        'rule_subset_checks':'exact source strip/anchor binding, via size/spacing/two-sided enclosure, M3 width/spacing, landing-to-other-strip clearance',
        'ownership':'external_device_access_passive_extraction_pending',
        'intrinsic_model_changed':False,'drc':'not_run','physical_rf_qualified':False,
        'limitations':['Full DRC/LVS and parasitic extraction not performed.',
                       'M3 parallel access is additional geometry, not included automatically in intrinsic PSP evidence.']}
