import math
import torch


class Rope1D:
    def __init__(self, head_dim=64, max_len=1024, base=None):
        self.head_dim = head_dim
        self.max_len = max_len
        self.base = base or ((int(8 * max_len / math.pi) // 100 + 1) * 100)
        self._cos = None
        self._sin = None

    def _build_cache(self, device):
        half = self.head_dim // 2
        inv_freq = 1.0 / (
            self.base ** (torch.linspace(0, self.head_dim, steps=half, device=device, dtype=torch.float32) / self.head_dim)
        )
        positions = torch.arange(self.max_len, device=device, dtype=torch.float32)
        freqs = torch.einsum("i,j->ij", positions, inv_freq)
        freqs = torch.cat([freqs, freqs], dim=-1)
        self._cos = freqs.cos()
        self._sin = freqs.sin()

    @staticmethod
    def _rotate_half(x):
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def __call__(self, q, k, position_ids):
        if self._cos is None or self._cos.device != q.device:
            self._build_cache(q.device)
        if position_ids.dim() == 2:
            position_ids = position_ids[0]
        cos = self._cos[position_ids].unsqueeze(0).unsqueeze(0)
        sin = self._sin[position_ids].unsqueeze(0).unsqueeze(0)
        dtype = q.dtype
        q = q.float()
        k = k.float()
        q = q * cos + self._rotate_half(q) * sin
        k = k * cos + self._rotate_half(k) * sin
        return q.to(dtype), k.to(dtype)
