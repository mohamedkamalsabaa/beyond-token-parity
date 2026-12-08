
import torch
import torch.nn.functional as F

original_sdpa = getattr(
    F.scaled_dot_product_attention,
    "_lj_original",
    F.scaled_dot_product_attention
)

def fixed_sdpa(query, key, value, *args,
               _original=original_sdpa, **kwargs):

    efficient_only = (
        torch.backends.cuda.mem_efficient_sdp_enabled()
        and not torch.backends.cuda.flash_sdp_enabled()
        and not torch.backends.cuda.math_sdp_enabled()
        and not torch.backends.cuda.cudnn_sdp_enabled()
    )

    if efficient_only and query.size(-3) != key.size(-3):
        assert key.size(-3) == value.size(-3)
        assert query.size(-3) % key.size(-3) == 0

        groups = query.size(-3) // key.size(-3)

        key = key.repeat_interleave(groups, dim=-3)
        value = value.repeat_interleave(groups, dim=-3)

        kwargs["enable_gqa"] = False

    return _original(query, key, value, *args, **kwargs)

fixed_sdpa._lj_original = original_sdpa
F.scaled_dot_product_attention = fixed_sdpa
