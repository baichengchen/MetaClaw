"""Explicit no-native saved-source producer for closed modal consumer tests."""
from pathlib import Path
from types import SimpleNamespace


def project_bytes(scene, assignment, *, design_name='HFSSDesign1'):
    ports=['L','R']+(['P'] if scene['design']=='B' else [])
    text="$begin 'AnsoftProject'\n$begin 'HFSSModel'\nName="+repr(design_name)+"\n$begin 'BoundarySetup'\n$begin 'Boundaries'\n"
    for i,port in enumerate(ports):
        count=1 if port=='P' else 2
        text+="$begin '"+port+"'\nID="+str(i+6)+"\nBoundType="+repr('Lumped Port' if port=='P' else 'Wave Port')+'\n'
        if port!='P':text+='NumModes=2\n'
        text+="$begin 'Modes'\n"
        for mode in range(1,count+1):text+="$begin 'Mode"+str(mode)+"'\nModeNum="+str(mode)+"\n$end 'Mode"+str(mode)+"'\n"
        text+="$end 'Modes'\n$end '"+port+"'\n"
    text+="$end 'Boundaries'\n$end 'BoundarySetup'\n$begin 'Solutions'\nFieldType='NoIncidentWave'\nIncludePortPostProcessing=false\nUsePerElementArrayPower=true\nUseSpecifiedIncidentPower=false\n"
    for token,(power,phase) in assignment.items():
        port,mode=token.split(':')
        text+=f"SourceEntry(ID={ports.index(port)+6}, Index={int(mode)-1}, Terminal=false, Terminated=false, Magnitude='{power}', Phase='{phase}')\n"
    return (text+"$end 'Solutions'\n$end 'HFSSModel'\n$end 'AnsoftProject'\n").encode()


def attach(app,scene,directory,assignment):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    app.project_file=str(directory/'CanonicalDesign.aedt')
    app.odesign=SimpleNamespace(GetName=lambda:'HFSSDesign1')
    app.save_calls=[]
    def save(path):
        app.save_calls.append(str(path));Path(path).write_bytes(project_bytes(scene,assignment()));return True
    app.save_project=save
    ports=['L','R']+(['P'] if scene['design']=='B' else [])
    # Source counts and quantity arrays have different shapes, as allowed by
    # this diagnostic contract. Saved explicit entries bind every mode.
    app.osolution.GetAllSources=lambda:list(reversed(ports))
    app.osolution.GetAllSourceModes=lambda:[str(1 if p=='P' else 2) for p in reversed(ports)]
    app.osolution.GetAllSourceMagnitudes=lambda:[assignment()[p+':'+str(1 if p=='P' else 2)][0] for p in reversed(ports)]
    app.osolution.GetAllSourcePhases=lambda:[assignment()[p+':'+str(1 if p=='P' else 2)][1] for p in reversed(ports)]
    app.oboundary.GetPortExcitationCounts=lambda:[v for p in ports for v in (p,1 if p=='P' else 2)]
    def scaling(port,index=0):
        value=assignment()[port+':'+str(index+1)]
        return ['Magnitude='+value[0],'Phase='+value[1]]
    app.osolution.GetExcitationScaling=scaling
    return app
