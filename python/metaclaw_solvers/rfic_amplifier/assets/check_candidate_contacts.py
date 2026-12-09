"""Independent layer/overlap connectivity check; not a PDK LVS/DRC run."""
from pathlib import Path
from collections import defaultdict
import gdstk
import pya
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_amplifier.layout import ASSETS, _source_path


def verify(*, persist=True, source_gds=None, layout_path=None):
    """Check the repository candidate, or a generated one given both paths."""
    if (source_gds is None)!=(layout_path is None):raise ValueError('source_gds and layout_path are given together')
    if source_gds is not None and persist:raise ValueError('A non-repository candidate is checked without persisting')
    source=Path(source_gds) if source_gds else ASSETS/'gds/routed-amplifier-candidate.gds'
    lib=gdstk.read_gds(source);top=next(c for c in lib.cells if c.name=='rfic_routed_candidate')
    polygons=list(top.polygons)
    for reference in top.references:
        # An inductor is a recognized device boundary between two circuit nodes;
        # its continuous winding must not collapse the external net graph.
        if reference.cell_name!='LQ1_inductor2_candidate':polygons.extend(reference.get_polygons())
    regions=defaultdict(pya.Region)
    for polygon in polygons:
        if polygon.datatype:continue
        region=pya.Region(pya.Polygon([pya.Point(round(x*1000),round(y*1000)) for x,y in polygon.points]))
        regions[polygon.layer]+=region
    metal=[8,10,30,50,67,126,134]
    nodes=[];bylayer={};parent=[]
    for layer in metal:
        bylayer[layer]=[]
        for polygon in regions[layer].merged().each():
            index=len(nodes);nodes.append(polygon);parent.append(index);bylayer[layer].append(index)
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(a,b):parent[root(a)]=root(b)
    def overlaps(a,b):return not (pya.Region(a)&pya.Region(b)).is_empty()
    cuts=[(19,8,10),(29,10,30),(49,30,50),(66,50,67),(125,67,126),(133,126,134)]
    dangling=[];connections=0
    for cut,lower,upper in cuts:
        for via in regions[cut].merged().each():
            low=[i for i in bylayer[lower] if nodes[i].bbox().overlaps(via.bbox()) and overlaps(nodes[i],via)]
            high=[i for i in bylayer[upper] if nodes[i].bbox().overlaps(via.bbox()) and overlaps(nodes[i],via)]
            if not low or not high:
                dangling.append(dict(cut_layer=cut,bbox_dbu=list((via.bbox().left,via.bbox().bottom,via.bbox().right,via.bbox().top))))
            for a in low:
                for b in high:union(a,b);connections+=1
    def at(layer,point):
        pt=pya.Point(round(point[0]*1000),round(point[1]*1000))
        hits=[root(i) for i in bylayer[layer] if nodes[i].inside(pt)]
        if len(set(hits))!=1:raise ValueError(f'No unique metal conductor at {layer}:{point}')
        return hits[0]
    payload=yaml_io.read_yaml(Path(layout_path) if layout_path else ASSETS/'routed-candidate-layout.yaml')
    checks=[];net_nodes=defaultdict(list)
    for term in payload['terminals']:
        # A pin that straddles a device recognition marker names the point
        # where its external rail overlaps it; otherwise the pin centre is used.
        b=term['bounds_um'];center=term.get('contact_point_um') or [(b[0]+b[2])/2,(b[1]+b[3])/2]
        start=at(term['layer'],center);end=at(134,term['route_anchor_um'])
        net_nodes[term['net_id']].append(start)
        checks.append(dict(instance=term['instance_id'],terminal=term['terminal'],net=term['net_id'],
                           plate_to_escape_contact=start==end))
    for port in payload['external_contacts']:net_nodes[port['net_id']].append(at(port['layer'],port['center_um']))
    # Explicit source terminal label locations are preserved by the GDS affine transform.
    for label,net,layer in [('B','BASE',8),('C','COLLECTOR',8),('E','GND',10)]:
        rows=[v for v in payload['labels'] if v['text']==label and 'npn13G2' in v['cell_path']]
        if len(rows)!=1:raise ValueError('Source terminal label is ambiguous')
        net_nodes[net].append(at(layer,rows[0]['origin_um']))
    tap=payload['variant'].get('substrate_tap')
    if tap is not None:
        if tap['net_id']!='GND':raise ValueError('Expected an explicit substrate tap to GND')
        # This check binds the tap's Metal1 landing to the existing external GND.
        # The PDK LVS extractor independently checks the p-well beneath the cuts.
        net_nodes['GND'].append(at(8,tap['center_um']))
    disconnected=[net for net,values in net_nodes.items() if len(set(values))!=1]
    roots={net:values[0] for net,values in net_nodes.items()}
    shorts=[(a,b) for a in roots for b in roots if a<b and roots[a]==roots[b]]
    result=dict(schema='metahz.rfic-candidate-contact-check/v1',method='KLayout merged conductor regions and positive-area intersections across explicit via layer pairs at1nm database units',
        source_gds=_source_path(source),geometry_revision=payload['variant'].get('geometry_revision'),
        terminal_checks=checks,via_connections=connections,dangling_vias=dangling,
        disconnected_nets=disconnected,unexpected_external_net_shorts=[list(v) for v in shorts],
        inductor_boundary='Internal spiral excluded from external routing graph; actual two TopMetal2 pin contacts checked',
        source_terminal_checks='Preserved B/C labels intersect source Metal1 pins and E intersects source Metal2 pin; BN and compact-model mapping not established',
        passed=all(c['plate_to_escape_contact'] for c in checks) and not disconnected and not shorts and not dangling,
        pdk_drc='not_run',pdk_lvs='not_run')
    if tap is not None:result['substrate_tap_metal1_to_ground']='GND' not in disconnected
    if persist:
        yaml_io.write_yaml(ASSETS.parents[3]/'docs/rfic-studio/amplifier-evidence/2026-09-21/layout-em/candidate-contact-check.yaml',result,overwrite=True)
    if result['passed'] and persist:
        payload['coverage']['connectivity']=('static_external_routes_B_C_E_and_substrate_tap_landing_checked' if tap is not None
                                             else 'static_external_routes_and_B_C_E_contacts_checked')
        yaml_io.write_yaml(ASSETS/'routed-candidate-layout.yaml',payload,overwrite=True)
        receipt=ASSETS.parents[3]/'docs/rfic-studio/amplifier-evidence/2026-09-21/layout-em/routed-candidate.yaml'
        retained=yaml_io.read_yaml(receipt)
        retained['coverage']=payload['coverage']
        yaml_io.write_yaml(receipt,retained,overwrite=True)
    return result


if __name__=='__main__':
    result=verify();print(result)
    if not result['passed']:raise SystemExit(1)
