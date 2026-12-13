import hashlib,inspect,types
import torch
from packed_ar import packed_scores
import packed_ar,original_ar
torch.set_num_threads(1);torch.manual_seed(7)
class Decoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.bos=7;self.eos=0
        self.embedding=torch.nn.Embedding(8,16)
        self.positional_encoding=torch.nn.Identity()
        self.decoder=torch.nn.TransformerDecoder(torch.nn.TransformerDecoderLayer(16,2,32,dropout=0.,batch_first=True),2)
        self.tgt_word_prj=torch.nn.Linear(16,7)
    def forward(self,src):raise NotImplementedError
    def generate_square_subsequent_mask(self,n,device):
        return torch.nn.Transformer.generate_square_subsequent_mask(n,device=device)
d=Decoder().eval()
expected=hashlib.sha256(inspect.getsource(type(d)).rstrip().encode()).hexdigest()
packed_ar.EXPECTED_SOURCE=original_ar.EXPECTED_SOURCE=expected
class Count:
    def __init__(self):self.n=0
count=Count()
h=d.decoder.register_forward_hook(lambda *args:setattr(count,'n',count.n+1))
strings=['','a','ba','abc','bca','abba','abcab','abbaba','abacaba','abcababa','?']
for mask in [None,torch.tensor([[False,False,False,True,True]])]:
    scorer=types.SimpleNamespace(checked=True,decoder=d,head='tgt_word_prj',eos=0,args=((torch.randn(1,5,16),mask),),kwargs={},supported_len=20,lookup={'a':1,'b':2,'c':3},output_classes=7)
    count.n=0;x=original_ar.fast_score(scorer,strings);old=count.n
    count.n=0;y=packed_scores(scorer,strings);new=count.n
    assert x.keys()==y.keys()
    delta=max(abs(x[k]-y[k]) for k in x if x[k] is not None)
    assert delta<2e-5 and y['?'] is None
    print('PACKED_CPU_PASS',dict(original_calls=old,packed_calls=new,max_abs=delta))
