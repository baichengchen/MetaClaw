"""Original production reader acceptance for retained Rust service bundles."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'python'))
from metaclaw_core.rfdesign.delivery import reopen_bundle
out=Path(sys.argv[1]);checks=[]
for name in ('die','aip'):
    bundle=json.loads((out/(name+'-bundle.json')).read_text(encoding='utf-8'))
    opened=reopen_bundle(bundle)
    errors=[i for i in opened['issues'] if i['severity']=='error']
    assert not errors,errors
    assert opened['project']==bundle['project']
    assert opened['physical_model']==bundle['physical_model']
    checks.append(name+': actual original transaction-history replay and exact geometry reopening')
(out/'ORIGINAL_PYTHON.json').write_text(json.dumps({'passed':True,'checks':checks,'native_jobs':0},indent=2)+'\n',encoding='utf-8')
print(json.dumps({'passed':True,'checks':len(checks)}))
