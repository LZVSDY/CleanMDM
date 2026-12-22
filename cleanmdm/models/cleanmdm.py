import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from cleanmdm.flow import Sampler, create_transport
from cleanmdm.models.rope import Rope1D
from cleanmdm.utils.masks import lengths_to_mask


def preserve_mode(fn):
    def wrapped(model, *args, **kwargs):
        was_training = model.training
        model.eval()
        out = fn(model, *args, **kwargs)
        model.train(was_training)
        return out

    return wrapped


def modulate(x, shift, scale):
    return x * (1.0 + scale) + shift


class RMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight * x).to(dtype)


class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads, qkv_bias=True, qk_norm=True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        if self.head_dim * num_heads != dim:
            raise ValueError("dim must be divisible by num_heads")
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.q_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, context, attn_mask=None):
        batch, tokens, dim = x.shape
        context_tokens = context.shape[1]
        q = self.q(x).reshape(batch, tokens, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        kv = self.kv(context).reshape(batch, context_tokens, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        q = self.q_norm(q)
        k = self.k_norm(k)
        out = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
        out = out.permute(0, 2, 1, 3).reshape(batch, tokens, dim)
        return self.proj(out)


class SelfAttention(nn.Module):
    def __init__(self, dim, num_heads, rope=None, qkv_bias=True, qk_norm=True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        if self.head_dim * num_heads != dim:
            raise ValueError("dim must be divisible by num_heads")
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.proj = nn.Linear(dim, dim)
        self.rope = rope

    def forward(self, x, position_ids=None, attention_mask=None):
        batch, tokens, dim = x.shape
        qkv = self.qkv(x).reshape(batch, tokens, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q = self.q_norm(q)
        k = self.k_norm(k)
        if self.rope is not None:
            q, k = self.rope(q, k, position_ids)
        x = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask, dropout_p=0.0)
        x = x.transpose(1, 2).reshape(batch, tokens, dim)
        return self.proj(x)


class TwoLayerMLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim=None):
        super().__init__()
        hidden_dim = hidden_dim or out_dim
        self.net = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, out_dim))

    def forward(self, x):
        return self.net(x)


class ConditionFusion(nn.Module):
    def __init__(self, noisy3d_dim, latent_dim, feat2d_dim):
        super().__init__()
        self.noisy_ln = nn.LayerNorm(noisy3d_dim)
        self.noisy_proj = nn.Linear(noisy3d_dim, latent_dim)
        self.clean_ln = nn.LayerNorm(noisy3d_dim)
        self.clean_proj = nn.Linear(noisy3d_dim, latent_dim)
        self.two_d_mlp = TwoLayerMLP(feat2d_dim, latent_dim)

    @staticmethod
    def _weighted(x, weight):
        return x if weight is None else x * weight.unsqueeze(-1)

    def forward(self, conditions):
        out = None
        if conditions.get("noisy3d") is not None:
            x = self.noisy_proj(self.noisy_ln(conditions["noisy3d"]))
            out = self._weighted(x, conditions.get("w_noisy3d"))
        if conditions.get("clean3d") is not None:
            x = self.clean_proj(self.clean_ln(conditions["clean3d"]))
            value = self._weighted(x, conditions.get("w_clean3d"))
            out = value if out is None else out + value
        if conditions.get("feat2d") is not None:
            x = self.two_d_mlp(conditions["feat2d"])
            value = self._weighted(x, conditions.get("w_2d"))
            out = value if out is None else out + value
        if out is None:
            raise ValueError("at least one geometric condition is required")
        return out


class SwiGLUFFN(nn.Module):
    def __init__(self, hidden_size, hidden_features, bias=True):
        super().__init__()
        self.w12 = nn.Linear(hidden_size, 2 * hidden_features, bias=bias)
        self.w3 = nn.Linear(hidden_features, hidden_size, bias=bias)

    def forward(self, x):
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


class CleanMDMBlock(nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_size=2048, rope=None):
        super().__init__()
        self.norm1 = RMSNorm(hidden_size)
        self.attn = SelfAttention(hidden_size, num_heads=num_heads, rope=rope, qk_norm=True)
        self.norm2 = RMSNorm(hidden_size)
        self.mlp = SwiGLUFFN(hidden_size, int(2 / 3 * mlp_size))
        self.norm_ca = RMSNorm(hidden_size)
        self.cross_attn = CrossAttention(hidden_size, num_heads=num_heads, qk_norm=True)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 9 * hidden_size))

    def forward(self, x, cond, attention_mask=None, position_ids=None, text_ctx=None, text_attn_mask=None, text_scale=None):
        dtype = x.dtype
        shift_msa, scale_msa, gate_msa, shift_ca, scale_ca, gate_ca, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(cond).chunk(9, dim=-1)
        attn_in = modulate(self.norm1(x.float()).to(dtype), shift_msa, scale_msa)
        x = x + gate_msa * self.attn(attn_in, attention_mask=attention_mask, position_ids=position_ids)
        if text_ctx is not None:
            ca_in = modulate(self.norm_ca(x.float()).to(dtype), shift_ca, scale_ca)
            ca_out = self.cross_attn(ca_in, text_ctx, attn_mask=text_attn_mask)
            if text_scale is not None:
                ca_out = ca_out * text_scale
            x = x + gate_ca * ca_out
        mlp_in = modulate(self.norm2(x.float()).to(dtype), shift_mlp, scale_mlp)
        x = x + gate_mlp * self.mlp(mlp_in)
        return x


class FinalLayer(nn.Module):
    def __init__(self, hidden_size, output_size, patch_size=(1, 22), stride_size=(1, 22), patches=1, joints=22):
        super().__init__()
        self.norm_final = RMSNorm(hidden_size)
        self.linear = nn.Linear(hidden_size, output_size * patch_size[0] * patch_size[1])
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size))
        self.patch_size = patch_size
        self.stride_size = stride_size
        self.patches = patches
        self.joints = joints

    def forward(self, x, cond):
        shift, scale = self.adaLN_modulation(cond).chunk(2, dim=-1)
        x = self.linear(modulate(self.norm_final(x.float()).to(x.dtype), shift, scale))
        x = x.reshape(x.shape[0], x.shape[1] // self.patches, self.patches, self.patch_size[0], self.patch_size[1], x.shape[-1] // self.patch_size[1])
        x = torch.einsum("nljpqc->nclpjq", x)
        return x.reshape(x.shape[0], x.shape[1], -1, self.joints)


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(frequency_embedding_size, hidden_size), nn.SiLU(), nn.Linear(hidden_size, hidden_size))
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000, dtype=torch.float32):
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(0, half, dtype=dtype, device=t.device) / half)
        args = t[:, None] * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t, dtype=torch.float32):
        return self.mlp(self.timestep_embedding(t, self.frequency_embedding_size, dtype=dtype))


class CleanMDM(nn.Module):
    def __init__(
        self,
        input_dim,
        latent_dim=512,
        ff_size=2048,
        num_layers=8,
        num_heads=8,
        clip_dim=512,
        cond_drop_prob=0.1,
        max_length=49,
        patch_size=(1, 22),
        stride_size=(1, 22),
        num_joints=22,
        feat2d_dim=44,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.clip_dim = clip_dim
        self.cond_drop_prob = cond_drop_prob
        self.patch_size = patch_size
        self.stride_size = stride_size
        self.patches_per_frame = (num_joints - patch_size[1]) // stride_size[1] + 1
        token_length = max_length * self.patches_per_frame

        self.train_diffusion = create_transport()
        self.gen_diffusion = Sampler(self.train_diffusion)
        self.t_embedder = TimestepEmbedder(latent_dim)
        self.x_embedder = nn.Conv2d(input_dim, latent_dim, kernel_size=patch_size, stride=stride_size)
        self.rope = Rope1D(head_dim=latent_dim // num_heads, max_len=token_length)
        self.position_ids = torch.arange(token_length).unsqueeze(0)
        self.blocks = nn.ModuleList([CleanMDMBlock(latent_dim, num_heads, ff_size, rope=self.rope) for _ in range(num_layers)])
        self.condition_fusion = ConditionFusion(num_joints * input_dim, latent_dim, feat2d_dim)
        self.text_ctx_proj = TwoLayerMLP(clip_dim, latent_dim)
        self.final_layer = FinalLayer(latent_dim, input_dim, patch_size=patch_size, stride_size=stride_size, patches=self.patches_per_frame, joints=num_joints)
        self.initialize_weights()

    def initialize_weights(self):
        def init_module(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(init_module)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def mask_conditions(self, conditions, force_mask=False):
        if force_mask:
            out = dict(conditions)
            for key in ["w_noisy3d", "w_clean3d", "w_2d", "w_text"]:
                if key in out and out[key] is not None:
                    out[key] = torch.zeros_like(out[key])
            return out
        if self.training and self.cond_drop_prob > 0:
            out = dict(conditions)
            batch_size = next(v.shape[0] for v in out.values() if torch.is_tensor(v))
            for key in ["w_noisy3d", "w_clean3d", "w_2d", "w_text"]:
                if key in out and out[key] is not None:
                    drop = torch.bernoulli(torch.ones(batch_size, device=out[key].device) * self.cond_drop_prob).view(batch_size, 1)
                    out[key] = out[key] * (1.0 - drop)
            return out
        return conditions

    def forward_velocity(self, x, t, conds, attention_mask, force_mask=False):
        dtype = x.dtype
        time_embedding = self.t_embedder(t, dtype=dtype)
        x = self.x_embedder(x).flatten(2).transpose(1, 2)
        conds = self.mask_conditions(conds, force_mask=force_mask)

        text_ctx = None
        text_attn_mask = None
        text_scale = None
        if conds.get("text_ctx") is not None:
            text_ctx = self.text_ctx_proj(conds["text_ctx"])
            text_mask = conds.get("text_mask")
            if text_mask is None:
                text_mask = torch.ones(text_ctx.shape[:2], dtype=torch.bool, device=text_ctx.device)
            text_attn_mask = text_mask.to(torch.bool)[:, None, None, :]
            w_text = conds.get("w_text")
            if w_text is not None:
                if w_text.shape[1] != x.shape[1]:
                    w_text = w_text.repeat_interleave(self.patches_per_frame, dim=1)
                text_scale = w_text.to(dtype=dtype).unsqueeze(-1)

        fused = self.condition_fusion(conds)
        cond_tokens = time_embedding.unsqueeze(1) + fused
        position_ids = self.position_ids[:, : x.shape[1]].to(x.device)
        for block in self.blocks:
            x = block(
                x,
                cond_tokens,
                attention_mask=attention_mask,
                position_ids=position_ids,
                text_ctx=text_ctx,
                text_attn_mask=text_attn_mask,
                text_scale=text_scale,
            )
        return self.final_layer(x, cond_tokens)

    def forward_with_cfg(self, x, t, conds, attention_mask, cfg=1.0):
        if cfg != 1.0:
            half = x[: len(x) // 2]
            x = torch.cat([half, half], dim=0)
        x = self.forward_velocity(x, t, conds, attention_mask)
        if cfg != 1.0:
            cond_velocity, uncond_velocity = torch.split(x, len(x) // 2, dim=0)
            guided = uncond_velocity + cfg * (cond_velocity - uncond_velocity)
            x = torch.cat([guided, guided], dim=0)
        return x

    def forward_loss(self, latents, conditions, lengths, loss_weight=None):
        latents_btjc = latents.permute(0, 2, 3, 1)
        batch, latent_frames, _, _ = latents_btjc.shape
        non_pad_mask = lengths_to_mask(lengths, latent_frames)
        latents_btjc = torch.where(non_pad_mask[:, :, None, None], latents_btjc, torch.zeros_like(latents_btjc))
        target = latents_btjc.permute(0, 3, 1, 2).detach()
        attention_mask = non_pad_mask.unsqueeze(-1).repeat(1, 1, self.patches_per_frame).flatten(1).unsqueeze(1).unsqueeze(1)
        model_kwargs = {"conds": conditions, "force_mask": False, "attention_mask": attention_mask}
        loss = self.train_diffusion.training_losses(self.forward_velocity, target, model_kwargs)["loss"]
        if loss_weight is not None:
            loss = loss * loss_weight
        return (loss * non_pad_mask).sum() / non_pad_mask.sum().clamp_min(1)

    def forward(self, latents, conditions, lengths, loss_weight=None):
        return self.forward_loss(latents, conditions, lengths, loss_weight=loss_weight)

    def _cfg_cat_conditions(self, conditions):
        uncond = self.mask_conditions(conditions, force_mask=True)
        out = {}
        for key in set(conditions.keys()) | set(uncond.keys()):
            value = conditions.get(key)
            uncond_value = uncond.get(key)
            if torch.is_tensor(value):
                if uncond_value is None:
                    uncond_value = torch.zeros_like(value)
                out[key] = torch.cat([value, uncond_value], dim=0)
            elif torch.is_tensor(uncond_value):
                out[key] = torch.cat([uncond_value, uncond_value], dim=0)
            else:
                out[key] = value if value is not None else uncond_value
        return out

    @staticmethod
    def _slice_temporal_conditions(conditions, length):
        out = dict(conditions)
        temporal_keys = ["noisy3d", "w_noisy3d", "clean3d", "w_clean3d", "feat2d", "w_2d", "w_text"]
        for key in temporal_keys:
            value = out.get(key)
            if torch.is_tensor(value) and value.dim() >= 2 and value.shape[1] > length:
                out[key] = value[:, :length]
        return out

    @torch.no_grad()
    @preserve_mode
    def generate(self, conditions, lengths, cfg_scale=1.0, sampling_method="euler", num_steps=50, joints=22):
        device = next(self.parameters()).device
        latent_frames = int(lengths.max().item())
        batch = len(lengths)
        padding_mask = ~lengths_to_mask(lengths, latent_frames)
        noise = torch.randn(batch, self.input_dim, latent_frames, joints, device=device)
        conds = self._slice_temporal_conditions(conditions, latent_frames)
        if cfg_scale != 1.0:
            conds = self._cfg_cat_conditions(conds)
            noise = torch.cat([noise, noise], dim=0)
        attention_mask = (~padding_mask).unsqueeze(-1).repeat(1, 1, self.patches_per_frame).flatten(1).unsqueeze(1).unsqueeze(1)
        if cfg_scale != 1.0:
            attention_mask = attention_mask.repeat(2, 1, 1, 1)
        model_kwargs = {"conds": conds, "attention_mask": attention_mask, "cfg": cfg_scale}
        sample_fn = self.gen_diffusion.sample_ode(sampling_method=sampling_method, num_steps=num_steps)
        sampled = sample_fn(noise, self.forward_with_cfg, **model_kwargs)[-1]
        if cfg_scale != 1.0:
            sampled, _ = sampled.chunk(2, dim=0)
        sampled_btjc = sampled.permute(0, 2, 3, 1)
        sampled_btjc = torch.where(padding_mask[:, :, None, None], torch.zeros_like(sampled_btjc), sampled_btjc)
        return sampled_btjc.permute(0, 3, 1, 2)


def cleanmdm_flow_s_patch22(**kwargs):
    return CleanMDM(
        latent_dim=512,
        ff_size=2048,
        num_layers=8,
        num_heads=8,
        clip_dim=512,
        max_length=49,
        patch_size=(1, 22),
        stride_size=(1, 22),
        **kwargs,
    )


CLEANMDM_MODELS = {"CleanMDM-Flow-S-PatchSize22": cleanmdm_flow_s_patch22}
