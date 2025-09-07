import torch
from PIL import Image
from models.cgan import ConditionalGenerator
import numpy as np
import matplotlib.pyplot as plt

def load_model(checkpoint_path, device="cuda"):
    model = ConditionalGenerator()
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()
    return model.to(device)

def inference(image_path, keypoints_path, model, output_path="results/generated_xray.png"):
    image = Image.open(image_path).convert("L").resize((256, 256))
    img_tensor = torch.tensor(np.array(image)).float().unsqueeze(0) / 255.0  # [1, 256, 256]

    keypoints = np.loadtxt(keypoints_path, delimiter=",")[:33, :2]  # First 33 landmarks
    kp_tensor = torch.tensor(keypoints).float().unsqueeze(0)  # [1, 33, 2]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    img_tensor = img_tensor.to(device)
    kp_tensor = kp_tensor.to(device)

    with torch.no_grad():
        fake_xray = model(img_tensor, kp_tensor)

    # Save result
    out_img = fake_xray.cpu().squeeze().numpy()
    plt.imsave(output_path, out_img, cmap="gray")
    print(f"✅ Generated X-ray saved to {output_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="Path to trained generator checkpoint")
    parser.add_argument("--image", required=True, help="Input RGB image path")
    parser.add_argument("--keypoints", required=True, help="Keypoint CSV path")
    parser.add_argument("--output", default="results/generated_xray.png", help="Output path")
    args = parser.parse_args()

    model = load_model(args.checkpoint)
    inference(args.image, args.keypoints, model, args.output)