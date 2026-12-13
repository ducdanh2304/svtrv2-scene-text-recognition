from profile_latency import Profile,profile_subset
from types import SimpleNamespace
import time
def leaf(x):return x+1
env={'leaf':leaf}
obj=SimpleNamespace()
def outer(x):return env['leaf'](x)*2
obj.outer=outer
p=Profile()
with p.install([('outer',obj,'outer'),('leaf',env,'leaf')]):
    assert obj.outer(5)==12
a=p.report()
assert a['outer']['calls']==a['leaf']['calls']==1
assert a['outer']['inclusive_ms']>=a['outer']['exclusive_ms']>=0
assert obj.outer is outer and env['leaf'] is leaf
try:
    with p.install([('leaf',env,'leaf'),('missing',env,'not_present')]):pass
except KeyError:pass
else:raise AssertionError('expected missing target')
assert env['leaf'] is leaf
data=[({'bucket':str(i%3),'view':str(i%2),'key':str(i)},None) for i in range(60)]
a=profile_subset(data)
assert len(a)==30 and len({r['key'] for r,_ in a})==30
assert [r['key'] for r,_ in a]==[r['key'] for r,_ in profile_subset(data)]
print('PROFILE_FIXTURES_PASS')
