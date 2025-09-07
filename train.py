import torch
from torch.utils.data import DataLoader
from models.cgan import ConditionalGenerator, PatchDiscriminator
from utils.dataloader import XRaySynthDataset
from torch.optim import Adam
from torch.nn import BCELoss, L1Loss
import os

device = "cuda" if torch.cuda.is_available() else "cpu"

# Load dataset
dataset = XRaySynthDataset(
    image_dir="data/raw/mimic_cxr_jpg/train",
    keypoint_dir="data/processed/keypoints",
    transform=None
)
dataloader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=4)

# Initialize models
generator = ConditionalGenerator().to(device)
discriminator = PatchDiscriminator().to(device)

optimizer_G = Adam(generator.parameters(), lr=2e-4, betas=(0.5, 0.999))
optimizer_D = Adam(discriminator.parameters(), lr=2e-4, betas=(0.5, 0.999))

criterion_GAN = BCELoss()
criterion_L1 = L1Loss()

# Training loop
epochs = 10
for epoch in range(epochs):
    for i, batch in enumerate(dataloader):
        real_xray = batch["image"].to(device)  # [B, 1, 256, 256]
        keypoints = batch["keypoints"].to(device)

        # Train Generator
        optimizer_G.zero_grad()
        fake_xray = generator(real_xray, keypoints)
        pred_fake = discriminator(torch.cat([fake_xray, real_xray], dim=1))
        loss_GAN = criterion_GAN(pred_fake, torch.ones_like(pred_fake))
        loss_L1 = criterion_L1(fake_xray, real_xray)
        loss_G = loss_GAN + 100 * loss_L1
        loss_G.backward()
        optimizer_G.step()

        # Train Discriminator
        optimizer_D.zero_grad()
        pred_real = discriminator(torch.cat([real_xray, real_xray], dim=1))
        pred_fake = discriminator(torch.cat([fake_xray.detach(), real_xray], dim=1))
        loss_D_real = criterion_GAN(pred_real, torch.ones_like(pred_real))
        loss_D_fake = criterion_GAN(pred_fake, torch.zeros_like(pred_fake))
        loss_D = (loss_D_real + loss_D_fake) / 2
        loss_D.backward()
        optimizer_D.step()

        if i % 10 == 0:
            print(f"[Epoch {epoch}] [Batch {i}] Loss D: {loss_D.item():.4f}, Loss G: {loss_G.item():.4f}")

    # Save checkpoint
    torch.save(generator.state_dict(), f"checkpoints/generator_{epoch}.pth")
    print(f"✅ Saved checkpoint at epoch {epoch}")