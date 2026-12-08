import ast,json,math
from pathlib import Path
from unittest.mock import patch
import torch
from torch import nn
from torch.nn import functional as F
root=Path(__file__).resolve().parent;patches=root/'new/runtime_patches'
torch.set_num_threads(2)
# Execute actual archived chunking installer on a small representative token-wise gated MLP.
node=next(n for n in ast.parse((patches/'chunked_mlp_fix.py').read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='install_chunked_mlp')
ns={'torch':torch};exec(compile(ast.Module(body=[node],type_ignores=[]),'chunked_mlp_fix.py','exec'),ns)
# Execute actual archived SDPA wrapper; simulate efficient-only flag to exercise head-repeat branch
# on CPU (NOT a test of CUDA efficient kernel).
sdpa_original=F.scaled_dot_product_attention;exec((patches/'gqa_sdpa_fix.py').read_text(),{'torch':torch});sdpa_patch=F.scaled_dot_product_attention;F.scaled_dot_product_attention=sdpa_original
out=[]
for dt in (torch.float64,torch.float32,torch.float16):
 for seed in range(6):
  torch.manual_seed(seed)
  class ToyMLP(nn.Module):
   def __init__(self):
    super().__init__();self.gate=nn.Linear(32,64,bias=False,dtype=dt);self.up=nn.Linear(32,64,bias=False,dtype=dt);self.down=nn.Linear(64,32,bias=False,dtype=dt)
   def forward(self,x):return self.down(F.silu(self.gate(x))*self.up(x))
  m=ToyMLP().eval();x=torch.randn(2,1027+seed,32,dtype=dt)
  with torch.inference_mode():
   a=m(x);ns['install_chunked_mlp'](ToyMLP,512);b=m(x)
  atol=1e-12 if dt==torch.float64 else (1e-5 if dt==torch.float32 else 2e-3)
  assert torch.allclose(a,b,atol=atol,rtol=atol)
  out.append({'operation':'chunked gated MLP','dtype':str(dt),'seed':seed,'max_abs':(a-b).abs().max().item(),'bitwise_equal':torch.equal(a,b)})
  q=torch.randn(2,8,13,16,dtype=dt);k=torch.randn(2,2,17,16,dtype=dt);v=torch.randn_like(k)
  mask=torch.rand(2,1,13,17)>.3;mask[...,0]=True
  # Independent reference computes each query head against corresponding kv head.
  a=torch.cat([sdpa_original(q[:,i:i+1],k[:,i//4:i//4+1],v[:,i//4:i//4+1],attn_mask=mask) for i in range(8)],dim=1)
  with patch.object(torch.backends.cuda,'mem_efficient_sdp_enabled',return_value=True),patch.object(torch.backends.cuda,'flash_sdp_enabled',return_value=False),patch.object(torch.backends.cuda,'math_sdp_enabled',return_value=False),patch.object(torch.backends.cuda,'cudnn_sdp_enabled',return_value=False):
   b=sdpa_patch(q,k,v,attn_mask=mask)
  assert torch.allclose(a,b,atol=atol,rtol=atol)
  out.append({'operation':'GQA head expansion (CPU synthetic)','dtype':str(dt),'seed':seed,'max_abs':(a-b).abs().max().item(),'bitwise_equal':torch.equal(a,b)})
(root/'patch_cpu_results.json').write_text(json.dumps({'torch':torch.__version__,'cuda':torch.cuda.is_available(),'cases':out},indent=2));print('PASS',len(out),'CPU cases');print('max difference',max(x['max_abs'] for x in out))
