"""Which failing tests of trial properties are now said never to have called the function?"""
import json,sys,pathlib,re,subprocess
from concurrent.futures import ThreadPoolExecutor
T=pathlib.Path("/Users/karimhassan/Project/Second Witness/trials/properties"); sys.path.insert(0,str(T))
from alarms import sets
import run
from secondwitness.run import run_detailed
from secondwitness.witness import unreached
R=T/'results'; root=str(pathlib.Path('eos/src').resolve())
a,g=json.load(open(R/'alarms-astra.json')),json.load(open(R/'alarms-glm.json'))
def one(x):
    n,name,key,stem=x; m,f=run.split(root,name)
    d,e=run_detailed(str(stem.with_suffix('.py')),root,'akkudoktoreos',sys.executable,300,True,True,f'akkudoktoreos.{m}:{f}')
    if not d: return x,None,e[-200:]
    out={}
    for t,ok in d['tests'].items():
        if not ok and t not in d['errors'] and t not in d['blocked']:
            b=re.sub(r'\[.*','',t.split('::')[-1]); out.setdefault(b,[]).append(unreached(t,d,f,root+"/akkudoktoreos"))
    return x,out,0
old_false={}
with ThreadPoolExecutor(6) as p:
    for (n,name,key,_),out,extra in p.map(one,sets(str(R/'eos.json'),str(T/'tests/eos'))):
        A,G=a[str(n)],g[str(n)] or a[str(n)]
        if out is None: print(n,name,key,'NO RUN',extra); continue
        gone={t for t,v in out.items() if all(v)}
        wrong=[t for t in gone if 'documentation' in (A.get(t),G.get(t))]
        was=any(v!='documentation' for v in A.values()); left={t:v for t,v in A.items() if t not in gone}
        now=any(v!='documentation' for v in left.values())
        arm=key.split('/')[0]; c=old_false.setdefault(arm,[0,0]); c[0]+=was; c[1]+=now
        if A: print(arm,name.split('.',1)[1],key[-1],'dismissed',len(gone),'of',len(out),'WRONGLY '+str(wrong) if wrong else '', 'kept:',set(left.values()) or '')
print('false alarms by Astra, before and after',old_false)
