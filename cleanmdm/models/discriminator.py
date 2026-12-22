import torch
import torch.nn as nn


class MotionDiscriminator(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Linear(512, 1),
        )
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x):
        return self.net(x)


def mask_and_flatten_for_discriminator(latent_btjc, non_pad_mask_bt, normalize=False, eps=1e-8):
    mask = non_pad_mask_bt[:, :, None, None].to(latent_btjc.dtype)
    x = latent_btjc * mask
    if normalize:
        x = x / (mask.sum(dim=(1, 2, 3), keepdim=True) + eps).sqrt()
    return x.reshape(latent_btjc.shape[0], -1)
