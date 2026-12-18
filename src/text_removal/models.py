import torch
from torch import nn
from torch.nn import functional as F


def norm(c):
    return nn.GroupNorm(min(8, c), c)


class UNet(nn.Module):
    def __init__(self, base=32, cap=256):
        super().__init__()
        channels = [min(base * 2**i, cap) for i in range(8)]
        self.down = nn.ModuleList()
        prev = 4
        for i, c in enumerate(channels):
            layers = [nn.Conv2d(prev, c, 4, 2, 1)]
            if i not in (0, 7):
                layers.append(norm(c))
            layers.append(nn.LeakyReLU(0.2))
            self.down.append(nn.Sequential(*layers))
            prev = c
        self.up = nn.ModuleList()
        for c in reversed(channels[:-1]):
            self.up.append(
                nn.Sequential(nn.Conv2d(prev + c, c, 3, padding=1), norm(c), nn.ReLU())
            )
            prev = c
        self.out = nn.Conv2d(prev, 3, 3, padding=1)

    def forward(self, x):
        features = []
        for layer in self.down:
            x = layer(x)
            features.append(x)
        for layer, skip in zip(self.up, reversed(features[:-1])):
            x = F.interpolate(
                x, size=skip.shape[-2:], mode='bilinear', align_corners=False
            )
            x = layer(torch.cat((x, skip), 1))
        return self.out(
            F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        ).sigmoid()


class PatchGAN(nn.Module):
    def __init__(self, base=32):
        super().__init__()
        layers = []
        prev = 7
        for i, (c, stride) in enumerate(
            zip((base, base * 2, base * 4, base * 8, 1), (2, 2, 2, 1, 1))
        ):
            layers.append(nn.Conv2d(prev, c, 4, stride, 1))
            if i < 4:
                if i > 0:
                    layers.append(norm(c))
                layers.append(nn.LeakyReLU(0.2))
            prev = c
        self.net = nn.Sequential(*layers)

    def forward(self, x, y):
        return self.net(torch.cat((x, y), 1))


def composite(source, pred, mask):
    return source * (1 - mask) + pred * mask


def masked_l1(pred, target, mask):
    denom = 3 * mask.sum((1, 2, 3))
    if bool((denom <= 0).any()):
        raise ValueError('Empty mask')
    return ((pred - target).abs().mul(mask).sum((1, 2, 3)) / denom).mean()


def adversarial(logits, mask, real):
    # Match the 70x70 receptive field and 8px stride of the five convs.
    weight = F.avg_pool2d(mask.float(), 70, 8, 23, count_include_pad=False)
    if weight.shape != logits.shape:
        raise ValueError('Patch geometry mismatch')
    loss = F.binary_cross_entropy_with_logits(
        logits, torch.full_like(logits, float(real)), reduction='none'
    )
    return (
        (loss * weight).sum((1, 2, 3)) / weight.sum((1, 2, 3)).clamp_min(1e-8)
    ).mean()


class ResidualRefiner(nn.Module):
    """Full-resolution, normalization-free U-Net refining an explicit Telea prior."""

    def __init__(self, base=16):
        super().__init__()

        def block(a, b, dilation=1):
            return nn.Sequential(
                nn.Conv2d(a, b, 3, padding=dilation, dilation=dilation),
                nn.LeakyReLU(0.1),
                nn.Conv2d(b, b, 3, padding=1),
                nn.LeakyReLU(0.1),
            )

        self.stem = block(4, base)
        self.enc1 = block(base, base * 2)
        self.enc2 = block(base * 2, base * 4)
        self.mid = block(base * 4, base * 4, 2)
        self.dec1 = block(base * 6, base * 2)
        self.dec0 = block(base * 3, base)
        self.out = nn.Conv2d(base, 3, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        a = self.stem(x)
        b = self.enc1(F.avg_pool2d(a, 2))
        c = self.enc2(F.avg_pool2d(b, 2))
        c = self.mid(c)
        y = self.dec1(
            torch.cat(
                (
                    F.interpolate(
                        c, size=b.shape[-2:], mode='bilinear', align_corners=False
                    ),
                    b,
                ),
                1,
            )
        )
        y = self.dec0(
            torch.cat(
                (
                    F.interpolate(
                        y, size=a.shape[-2:], mode='bilinear', align_corners=False
                    ),
                    a,
                ),
                1,
            )
        )
        return (x[:, :3] + 0.25 * torch.tanh(self.out(y))).clamp(0, 1)


def build_generator(cfg):
    arch = cfg.get('architecture', 'unet')
    if arch == 'unet':
        return UNet(cfg['base'], cfg['cap'])
    if arch == 'telea_refiner':
        return ResidualRefiner(cfg['base'])
    raise ValueError(f'Unknown architecture: {arch}')


def boundary_gradient_loss(pred, target, mask):
    """Match first differences crossing or inside the edited region."""
    total = pred.new_zeros(())
    for axis in (2, 3):
        delta = torch.diff(pred, dim=axis) - torch.diff(target, dim=axis)
        if axis == 2:
            weight = torch.maximum(mask[:, :, 1:, :], mask[:, :, :-1, :])
        else:
            weight = torch.maximum(mask[:, :, :, 1:], mask[:, :, :, :-1])
        total += (
            (delta.abs() * weight).sum((1, 2, 3))
            / (3 * weight.sum((1, 2, 3))).clamp_min(1e-8)
        ).mean()
    return total / 2
