
import torch
from transformers.models.qwen2.modeling_qwen2 import Qwen2MLP
from transformers.models.llama.modeling_llama import LlamaMLP

def install_chunked_mlp(cls, chunk_size=512):
    original = getattr(
        cls.forward, "_lj_original", cls.forward
    )

    def chunked_forward(self, x):
        if x.shape[-2] <= chunk_size or torch.is_grad_enabled():
            return original(self, x)

        output = torch.empty_like(x)

        for start in range(0, x.shape[-2], chunk_size):
            end = min(start + chunk_size, x.shape[-2])

            output[..., start:end, :] = original(
                self, x[..., start:end, :]
            )

        return output

    chunked_forward._lj_original = original
    cls.forward = chunked_forward

    print("CHUNKED MLP ENABLED:", cls.__name__, flush=True)

install_chunked_mlp(Qwen2MLP)
install_chunked_mlp(LlamaMLP)
