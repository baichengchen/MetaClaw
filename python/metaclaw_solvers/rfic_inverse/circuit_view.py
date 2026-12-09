"""Pure schematic projection of an explicit physical circuit partition."""
from copy import deepcopy


def circuit_payload(spec):
    instances=[]
    for item in spec['devices']:
        names={'npn13G2':['c','b','e','bn'],'cap_rfcmim':['PLUS','MINUS','TIE'],
               'rhigh':['p','n','bn'],'ptap1':['TIE','SUB']}[item['model']]
        terminals=dict(zip(names,item['terminals']))
        instances.append(dict(id=item['id'],kind='transistor' if item['model']=='npn13G2' else 'compact_passive',
            model=item['model'],terminals=terminals,parameters=item['parameters'],layout_instance_id=item['id'],
            coverage={'model':'Unchanged admitted PDK compact model; interior excluded from EM'}))
    for item in spec['fixtures']:
        instances.append(dict(id=item['id'],kind=item['kind'],terminals={'p':item['p'],'n':item['n']},
            parameters={'value':item['value']},coverage={'physical':'External fixed fixture, not die metal'}))
    for name,voltage in spec['supplies'].items():
        instances.append(dict(id=name,kind='voltage_source',terminals={'p':name,'n':'0'},
            parameters={'dc_V':voltage},coverage={'physical':'External DC supply; AC grounded'}))
    nodes=sorted({node for instance in instances for node in instance['terminals'].values()} | set(spec['compact_port_nodes'])
                 | {branch[key] for branch in spec['dc_branches'] for key in ('p','n')})
    return dict(nodes=nodes,instances=instances,connections=deepcopy(spec['dc_branches']),
        coverage={'scope':spec['scope'],'partition_revision':spec['partition_revision']})
