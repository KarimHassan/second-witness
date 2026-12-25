"""Right and wrong pairs of each method on one library.

    python trials/across/measure.py pyet                          every setting
    python trials/across/measure.py scores full 2 jaccard mean 0.1  one setting
"""
import json,sys,re,math,itertools
from collections import Counter

from secondwitness.merge import words,points
import pathlib
S=pathlib.Path(__file__).parent/'groups'
data=json.load(open(pathlib.Path(__file__).parent/'remarks.json'))
def label(k):
    n={}
    for w in ('astra','glm'):
        g={i:j for j,x in enumerate(json.load(open(f'{S}/{w}-{k}.json'))) for i in x}
        n[w]=lambda a,b,g=g: a in g and b in g and g[a]==g[b]
    return lambda a,b: (lambda p,q: p if p==q else None)(n['astra'](a,b),n['glm'](a,b))
def score(k,groups):
    same=label(k); right=wrong=unsure=0
    for g in groups:
        if len(g)>2:
            for a,b in itertools.combinations(g,2):
                s=same(a,b); right+=s is True; wrong+=s is False; unsure+=s is None
    return right,wrong,unsure
def total(k):
    same=label(k); f={r['id']:r['function'] for r in data[k]}
    c=Counter(same(a,b) for a,b in itertools.combinations(f,2) if f[a]!=f[b]); return c[True],c[None]
def cut(t): return re.split(r',? (?:because|since|so that|as the|as its)\b',t)[0]
def cluster(k,text,power,sim,link,th):
    R=data[k]; W=[words(cut(r['text']) if text=='claim' else r['text']) for r in R]
    seen=Counter(w for s in W for w in s); n=len(W)
    wt={w:math.log(1+n/seen[w])**power for w in seen}; tot=lambda s:sum(wt[w] for w in s)
    def like(a,b):
        i=tot(W[a]&W[b]); u=tot(W[a]|W[b]); m=min(tot(W[a]),tot(W[b]))
        return (i/u if sim=='jaccard' else i/m) if u and m else 0
    A={(a,b):like(a,b) for a,b in itertools.combinations(range(n),2)}
    G=[[i] for i in range(n)]
    while True:
        best=None
        for x,y in itertools.combinations(range(len(G)),2):
            if {R[i]['function'] for i in G[x]}&{R[i]['function'] for i in G[y]}: continue
            v=[A[min(i,j),max(i,j)] for i in G[x] for j in G[y]]
            m=sum(v)/len(v) if link=='mean' else max(v)
            if m>=th and (best is None or m>best[0]): best=m,x,y
        if not best: break
        G[best[1]]+=G.pop(best[2])
    return [[R[i]['id'] for i in g] for g in G]
def now(k): 
    ids={(r['function'],r['text']):r['id'] for r in data[k]}
    return [[ids[p] for p in g] for g in points([(r['function'],r['text']) for r in data[k]],.25)]
def run(lib,make):
    r=[score(k,make(k)) for k in (f'{lib}-wrong',f'{lib}-open')]; return tuple(map(sum,zip(*r)))
if __name__=='__main__':
    lib=sys.argv[1]; print('same pairs, disputed:',[total(f'{lib}-{m}') for m in ('wrong','open')]); print('now',run(lib,now))
    if len(sys.argv)>2:
        t,p,s,l,h=sys.argv[2:]; print('chosen',run(lib,lambda k:cluster(k,t,float(p),s,l,float(h)))); sys.exit()
    out=[]
    for t in ('full','claim'):
        for p in (0,.5,1,2):
            for s in ('jaccard','overlap'):
                for l in ('mean','max'):
                    for h in [x/100 for x in range(10,85,5)]:
                        out.append((run(lib,lambda k:cluster(k,t,p,s,l,h)),t,p,s,l,h))
    ok=[o for o in out if o[0][1]<=.05*(o[0][0]+o[0][1])]
    for o in sorted(ok,key=lambda o:(-o[0][0],o[0][1]))[:15]: print(o)
