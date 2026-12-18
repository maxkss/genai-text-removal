import torch
from torch import nn
from torch.nn import functional as F


def norm(c):
    return nn.GroupNorm(min(8, c), c)


class UNet(nn.Module):
    def __init__(self, base=32, cap=256):
        super().__init__()

        # 초기 비교용 U-Net: 인코더 특징을 보관하고 디코더의 같은 해상도 특징과 연결한다.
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

        # 조건 입력 4채널과 실제/복원 RGB 3채널을 결합해 각 패치의 진위를 판별한다.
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
    # 복원값은 마스크 안에만 반영하고, 나머지 픽셀은 원본 입력에서 그대로 가져온다.
    return source * (1 - mask) + pred * mask


def masked_l1(pred, target, mask):
    # 이미지마다 마스크 픽셀 수와 RGB 채널 수로 정규화한 뒤 배치 평균을 구한다.
    denom = 3 * mask.sum((1, 2, 3))
    if bool((denom <= 0).any()):
        raise ValueError('Empty mask')
    return ((pred - target).abs().mul(mask).sum((1, 2, 3)) / denom).mean()


def adversarial(logits, mask, real):
    # 판별기의 70×70 수용 영역과 stride 8에 맞춰 패치별 마스크 점유율을 구하고 BCE에 가중한다.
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

        # 본 실험 생성기: Telea RGB와 마스크를 입력받아 다중 해상도 특징에서 보정 잔차를 예측한다.
        self.stem = block(4, base)
        self.enc1 = block(base, base * 2)
        self.enc2 = block(base * 2, base * 4)
        self.mid = block(base * 4, base * 4, 2)
        self.dec1 = block(base * 6, base * 2)
        self.dec0 = block(base * 3, base)
        self.out = nn.Conv2d(base, 3, 3, padding=1)

        # 마지막 층을 0으로 초기화하면 최초 출력이 Telea와 같아 두 학습 조건의 출발점이 일치한다.
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        # 저해상도 특징으로 주변 문맥을 모으고, skip 연결로 원래 해상도의 구조를 복원한다.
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

        # 잔차 범위를 ±0.25로 제한해 Telea를 보정하고, 최종 RGB를 [0, 1]에 맞춘다.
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

    # 세로·가로 인접 픽셀 차이를 비교한다. 마스크 안이나 경계를 가로지르는 위치에만 손실을 준다.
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
