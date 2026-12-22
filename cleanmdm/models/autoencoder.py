import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class AE(nn.Module):
    def __init__(self, input_width=3, output_emb_width=4, width=512, depth=3, ch_mult=(1, 1, 1)):
        super().__init__()
        self.output_emb_width = output_emb_width
        self.encoder = Encoder(input_width, output_emb_width, width, depth, ch_mult[:-1], ch_mult[1:])
        self.decoder = Decoder(input_width, output_emb_width, width, depth, ch_mult[::-1][1:], ch_mult[::-1][:-1])

    @staticmethod
    def preprocess(x):
        return x.permute(0, 3, 1, 2).float()

    def encode(self, x):
        return self.encoder(self.preprocess(x))

    def decode(self, x):
        return self.decoder(x)

    def forward(self, x):
        return self.decode(self.encode(x))


class VAE(nn.Module):
    def __init__(self, input_width=3, output_emb_width=4, width=512, depth=3, ch_mult=(1, 1, 1)):
        super().__init__()
        self.output_emb_width = output_emb_width
        self.encoder = Encoder(input_width, output_emb_width * 2, width, depth, ch_mult[:-1], ch_mult[1:])
        self.decoder = Decoder(input_width, output_emb_width, width, depth, ch_mult[::-1][1:], ch_mult[::-1][:-1])

    @staticmethod
    def preprocess(x):
        return x.permute(0, 3, 1, 2).float()

    def encode(self, x):
        posterior = DiagonalGaussianDistribution(self.encoder(self.preprocess(x)))
        return posterior.sample()

    def decode(self, x):
        return self.decoder(x)

    def forward(self, x, need_loss=False):
        posterior = DiagonalGaussianDistribution(self.encoder(self.preprocess(x)))
        latent = posterior.sample()
        out = self.decoder(latent)
        if not need_loss:
            return out
        log_sigma = ((x - out) ** 2).mean([1, 2, 3], keepdim=True).sqrt().log()
        log_sigma = -6 + F.softplus(log_sigma + 6)
        rec = 0.5 * torch.pow((x - out) / log_sigma.exp(), 2) + log_sigma
        return out, {"rec": rec.sum(dim=(1, 2, 3)).mean(), "kl": posterior.kl().mean()}


class Encoder(nn.Module):
    def __init__(self, input_width=3, output_width=4, width=512, depth=3, in_ch_mult=(1, 1), ch_mult=(1, 1)):
        super().__init__()
        self.model = nn.ModuleList()
        self.conv_in = nn.Conv2d(input_width, width, (3, 1), (1, 1), (0, 0))
        block_in = width * in_ch_mult[0]
        for i in range(len(in_ch_mult)):
            block_in = width * in_ch_mult[i]
            block_out = width * ch_mult[i]
            self.model.append(CausalPad2d((0, 0, 2, 0)))
            self.model.append(nn.Conv2d(width, width, (4, 1), (2, 1), (0, 0)))
            for j in range(depth):
                self.model.append(ResnetBlock(in_channels=block_in, out_channels=block_out, dilation_power=2 - j))
                block_in = block_out
        self.conv_out = nn.Conv2d(block_in, output_width, (3, 1), (1, 1), (0, 0))

    def forward(self, x):
        x = F.pad(x, (0, 0, 2, 0))
        x = self.conv_in(x)
        for layer in self.model:
            x = layer(x)
        x = F.pad(x, (0, 0, 2, 0))
        return self.conv_out(x)


class Decoder(nn.Module):
    def __init__(self, input_width=3, latent_width=4, width=512, depth=3, in_ch_mult=(1, 1), ch_mult=(1, 1)):
        super().__init__()
        self.model = nn.ModuleList()
        block_in = width * ch_mult[0]
        self.conv_in = nn.Conv2d(latent_width, block_in, (3, 1), (1, 1), (0, 0))
        for i in range(len(in_ch_mult)):
            block_in = width * ch_mult[i]
            block_out = width * in_ch_mult[i]
            for j in range(depth):
                self.model.append(ResnetBlock(in_channels=block_in, out_channels=block_out, dilation_power=2 - j))
                block_in = block_out
            self.model.append(Upsample(block_in))
        self.conv_out1 = nn.Conv2d(block_in, block_in, (3, 1), (1, 1), (0, 0))
        self.conv_out2 = nn.Conv2d(block_in, input_width, (3, 1), (1, 1), (0, 0))

    def forward(self, x):
        x = F.pad(x, (0, 0, 2, 0))
        x = self.conv_in(x)
        for layer in self.model:
            x = layer(x)
        x = F.pad(x, (0, 0, 2, 0))
        x = self.conv_out1(x)
        x = x * torch.sigmoid(x)
        x = F.pad(x, (0, 0, 2, 0))
        x = self.conv_out2(x)
        return x.permute(0, 2, 3, 1)


class Upsample(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, (3, 1), (1, 1), (0, 0))

    def forward(self, x):
        x = F.interpolate(x, scale_factor=(2.0, 1.0), mode="nearest")
        x = F.pad(x, (0, 0, 2, 0))
        return self.conv(x)


class ResnetBlock(nn.Module):
    def __init__(self, *, in_channels, out_channels=None, dilation_power=0, dropout=0.2):
        super().__init__()
        out_channels = in_channels if out_channels is None else out_channels
        dilation = 3 ** dilation_power
        self.pad = CausalPad2d((0, 0, 2 * dilation, 0))
        self.conv1 = nn.Conv2d(in_channels, out_channels, (3, 1), (1, 1), (0, 0), dilation=(dilation, 1))
        self.conv2 = nn.Conv2d(out_channels, out_channels, (1, 1), (1, 1), (0, 0))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        h = x * torch.sigmoid(x)
        h = self.conv1(self.pad(h))
        h = h * torch.sigmoid(h)
        h = self.dropout(self.conv2(h))
        return x + h


class DiagonalGaussianDistribution:
    def __init__(self, parameters, deterministic=False):
        self.parameters = parameters
        self.mean, self.logvar = torch.chunk(parameters, 2, dim=1)
        self.logvar = torch.clamp(self.logvar, -30.0, 20.0)
        self.deterministic = deterministic
        self.std = torch.exp(0.5 * self.logvar)
        self.var = torch.exp(self.logvar)
        if deterministic:
            self.var = self.std = torch.zeros_like(self.mean)

    def sample(self):
        return self.mean + self.std * torch.randn_like(self.mean)

    def kl(self, other=None):
        if self.deterministic:
            return torch.zeros(1, device=self.parameters.device)
        if other is None:
            return 0.5 * torch.sum(self.mean.pow(2) + self.var - 1.0 - self.logvar, dim=[1, 2, 3])
        return 0.5 * torch.sum(
            (self.mean - other.mean).pow(2) / other.var + self.var / other.var - 1.0 - self.logvar + other.logvar,
            dim=[1, 2, 3],
        )

    def nll(self, sample, dims=(1, 2, 3)):
        if self.deterministic:
            return torch.zeros(1, device=self.parameters.device)
        return 0.5 * torch.sum(np.log(2.0 * np.pi) + self.logvar + (sample - self.mean).pow(2) / self.var, dim=dims)

    def mode(self):
        return self.mean


class CausalPad2d(nn.Module):
    def __init__(self, pad):
        super().__init__()
        self.pad = pad

    def forward(self, x):
        return F.pad(x, self.pad)


def build_ae(**kwargs):
    return AE(output_emb_width=4, width=512, depth=3, ch_mult=(1, 1, 1), **kwargs)


def build_vae(**kwargs):
    return VAE(output_emb_width=4, width=512, depth=3, ch_mult=(1, 1, 1), **kwargs)


AE_MODELS = {"AE_Model": build_ae, "VAE_Model": build_vae}
