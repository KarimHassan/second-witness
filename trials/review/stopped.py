"""Sets in which no test passes and every failure is an error: python stopped.py CLONES"""
import importlib.util
import pathlib
import re
import sys
from collections import Counter

# under a name of its own: trials/properties has a run.py too
sp = importlib.util.spec_from_file_location("reviews", pathlib.Path(__file__).resolve().parent / "run.py")
rv = importlib.util.module_from_spec(sp)
sp.loader.exec_module(rv)
for which in ('eos','new'):
    c=Counter(); show=[]
    for ident,name,root,path,failing,kinds in rv.jobs(which, sys.argv[1]):
        txt=path.with_suffix('.txt').read_text().split('\n\nThe author ')[0]
        errs=[m[1] for m in re.finditer(r"^  test_\w+.*\n    (.+)",txt,re.M)]
        allerr=bool(errs) and all(re.match(r"[\w.]+(Error|Exception|Exit|Warning)\b(?<!AssertionError)",e) and not e.startswith('AssertionError') for e in errs)
        none=txt.startswith('0 agree')
        same=len({re.sub(r"'[^']*'|\d+","_",e) for e in errs})==1
        lab='false' if 'false' in kinds.values() else 'right' if set(kinds.values())=={'right'} else 'unsure'
        cat='database, one error' if none and allerr and same and all('OperationalError' in e or 'Connection' in e.split(':')[0] for e in errs) else 'stopped, one error' if none and allerr and same else 'stopped, several' if none and allerr else 'other'
        c[cat,lab, 'has right' if 'right' in kinds.values() else '']+=1
        if cat!='other': show.append((cat,lab,ident,name.split('.')[-1],errs[0][:90],len(errs)))
    print(which); [print('  ',k,v) for k,v in sorted(c.items())]
    for x in show: print('     ',*x)
