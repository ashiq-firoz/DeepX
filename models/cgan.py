import torch
import torch.nn as nn
from .resnet_unet import ResNetUNet
from .vit_attention import ViTBlock

class ConditionalGenerator(nn.Module):
    def __init__(self, input_channels=1, output_channels=1, num_keypoints=33):
        super().__init__()
        self.encoder = ResNetUNet(input_channels, 64)
        self.keypoint_proj = nn.Linear(num_keypoints * 2, 64 * 64)
        self.vit = ViTBlock(dim=64, patch_size=8, num_heads=8, depth=2)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, output_channels, kernel_size=3, padding=1),
            nn.Tanh()
        )

    def forward(self, x, keypoints):
        features = self.encoder(x)
        kp_embed = self.keypoint_proj(keypoints.view(keypoints.size(0), -1))  # [B, 64*64]
        kp_embed = kp_embed.view(-1, 64, 8, 8)
        fused = features + kp_embed
        fused = self.vit(fused)
        return self.decoder(fused)


class PatchDiscriminator(nn.Module):
    def __init__(self, input_channels=2):  # x-ray + condition
        super().__init__()
        self.model = nn.Sequential(
            nn.Conv2d(input_channels, 64, 4, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(0.2),
            nn.Conv2d(256, 1, 4, 1, 0),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)