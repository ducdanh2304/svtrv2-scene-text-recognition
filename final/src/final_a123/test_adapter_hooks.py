import importlib.util, sys, torch
from pathlib import Path
from torch import nn
import longtext_final as LT
from str_e2e.backends.joint import raw_ctc
from str_e2e.backends.motion import MOTION_SOURCE
spec=importlib.util.spec_from_file_location("a123_fixture_motion", MOTION_SOURCE)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
torch.manual_seed(7);torch.set_num_threads(1)
class Stage(nn.Module):
    def __init__(self,a,b):super().__init__();self.conv=nn.Conv2d(a,b,1)
    def forward(self,x,sz):return self.conv(x),sz
class Encoder(nn.Module):
    def __init__(self):
        super().__init__();self.stages=nn.ModuleList([Stage(3,128),Stage(128,256),Stage(256,256),Stage(256,256)])
    def forward(self,x):
        sz=x.shape[-2:]
        for stage in self.stages:x,sz=stage(x,sz)
        return x
class Head(nn.Module):
    def __init__(self):
        super().__init__();self.w_atten_block=nn.Identity();self.fc_kv=nn.Linear(256,512);self.char_token=nn.Parameter(torch.randn(1,1,256)*.01);self.fc=nn.Linear(256,5)
class Model(nn.Module):
    def __init__(self):super().__init__();self.encoder=Encoder();self.decoder=Head()
    def forward(self,x):return LT.rctc_logits(self.decoder,self.encoder(x)).softmax(-1)
base=Model().eval();x=torch.randn(2,3,4,7);before=LT.CTCNet(base)(x).detach()
wrapped=module.StageAdapters(base).eval().requires_grad_(False);net=LT.CTCNet(wrapped.base).eval()
assert sum(p.numel() for p in wrapped.adapters.parameters())==79648
assert torch.equal(before,net(x))
counts=[0,0,0]
def tap(i):
    def f(*args):counts[i]+=1
    return f
handles=[wrapped.adapters[str(i)].register_forward_hook(tap(i)) for i in range(3)]
with torch.no_grad():
    for adapter in wrapped.adapters.values():adapter.up.weight.normal_(0,.03)
    raw_ctc(wrapped,net,x,list('abcde'))
    assert counts==[2,2,2],counts
    assert not torch.allclose(before,net(x))
for h in handles:h.remove()
print('A123_ACTUAL_HOOK_AND_CTCNET_CPU_FIXTURE_PASS')
