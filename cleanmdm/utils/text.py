import torch


def encode_clip_text_tokens(clip_model, text_tokens):
    dtype = clip_model.dtype if hasattr(clip_model, "dtype") else clip_model.token_embedding.weight.dtype
    x = clip_model.token_embedding(text_tokens).to(dtype=dtype)
    x = x + clip_model.positional_embedding.to(dtype=dtype)
    x = x.permute(1, 0, 2)
    x = clip_model.transformer(x)
    x = x.permute(1, 0, 2)
    x = clip_model.ln_final(x)
    return x.float()
