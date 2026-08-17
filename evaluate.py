import torch
from torch import nn
from torch.nn import functional as F
import torchvision.transforms as T
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np

IMAGE_PATH = "training_data/images/011.png"
MASK_PATH = "training_data/masks/011.png"
WEIGHT_PATH = "saved_weights/generator_epoch_200.pth" 
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")

class EncoderBlock(nn.Module):
    def __init__(self, inplanes, outplanes, kernel_size=4, stride=2, padding=1, norm=True):
        super().__init__()
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)
        self.conv = nn.Conv2d(inplanes, outplanes, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(outplanes) if norm else None
        
    def forward(self, x):
        fx = self.lrelu(x)
        fx = self.conv(fx)
        if self.bn is not None:
            fx = self.bn(fx)
        return fx

class DecoderBlock(nn.Module):
    def __init__(self, inplanes, outplanes, kernel_size=4, stride=2, padding=1, dropout=False):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.deconv = nn.ConvTranspose2d(inplanes, outplanes, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(outplanes)       
        self.dropout = nn.Dropout2d(p=0.5, inplace=True) if dropout else None
            
    def forward(self, x):
        fx = self.relu(x)
        fx = self.deconv(fx)
        fx = self.bn(fx)
        if self.dropout is not None:
            fx = self.dropout(fx)
        return fx
    
class UnetGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder1 = nn.Conv2d(1, 64, kernel_size=4, stride=2, padding=1)
        self.encoder2 = EncoderBlock(64, 128)
        self.encoder3 = EncoderBlock(128, 256)
        self.encoder4 = EncoderBlock(256, 512)
        self.encoder5 = EncoderBlock(512, 512)
        self.encoder6 = EncoderBlock(512, 512)
        self.encoder7 = EncoderBlock(512, 512)
        self.encoder8 = EncoderBlock(512, 512, norm=False)
        
        self.decoder8 = DecoderBlock(512, 512, dropout=True)
        self.decoder7 = DecoderBlock(2*512, 512, dropout=True)
        self.decoder6 = DecoderBlock(2*512, 512, dropout=True)
        self.decoder5 = DecoderBlock(2*512, 512)
        self.decoder4 = DecoderBlock(2*512, 256)
        self.decoder3 = DecoderBlock(2*256, 128)
        self.decoder2 = DecoderBlock(2*128, 64)
        self.decoder1 = nn.ConvTranspose2d(2*64, 1, kernel_size=4, stride=2, padding=1)
        
    def forward(self, x):
        e1 = self.encoder1(x)
        e2 = self.encoder2(e1)
        e3 = self.encoder3(e2)
        e4 = self.encoder4(e3)
        e5 = self.encoder5(e4)
        e6 = self.encoder6(e5)
        e7 = self.encoder7(e6)
        e8 = self.encoder8(e7)
        
        d8 = self.decoder8(e8)
        d8 = torch.cat([d8, e7], dim=1)
        d7 = self.decoder7(d8)
        d7 = torch.cat([d7, e6], dim=1)
        d6 = self.decoder6(d7)
        d6 = torch.cat([d6, e5], dim=1)
        d5 = self.decoder5(d6)
        d5 = torch.cat([d5, e4], dim=1)
        d4 = self.decoder4(d5)
        d4 = torch.cat([d4, e3], dim=1)
        d3 = self.decoder3(d4)
        d3 = torch.cat([d3, e2], dim=1)
        d2 = F.relu(self.decoder2(d3))
        d2 = torch.cat([d2, e1], dim=1)
        d1 = self.decoder1(d2)
        
        return torch.tanh(d1)


def calculate_metrics(true_mask, pred_mask):
    """Calculates evaluation metrics based on TP, TN, FP, FN."""
    y_true = true_mask.flatten()
    y_pred = pred_mask.flatten()
    
    TP = np.sum((y_true == 1) & (y_pred == 1))
    TN = np.sum((y_true == 0) & (y_pred == 0))
    FP = np.sum((y_true == 0) & (y_pred == 1))
    FN = np.sum((y_true == 1) & (y_pred == 0))
    
    epsilon = 1e-7 
    
    accuracy = (TP + TN) / (TP + TN + FP + FN + epsilon)
    precision = TP / (TP + FP + epsilon)
    sensitivity = TP / (TP + FN + epsilon)
    specificity = TN / (TN + FP + epsilon)
    f1_score = 2 * (precision * sensitivity) / (precision + sensitivity + epsilon)
    iou = TP / (TP + FP + FN + epsilon)
    
    return {
        "Accuracy": accuracy * 100,
        "Precision": precision * 100,
        "Sensitivity": sensitivity * 100,
        "Specificity": specificity * 100,
        "F1 Score (Dice)": f1_score * 100,
        "IoU (Jaccard)": iou * 100
    }

def evaluate_single_image():
    print(f"Loading weights from {WEIGHT_PATH} to {DEVICE}...")
    

    generator = UnetGenerator().to(DEVICE)
    try:
        generator.load_state_dict(torch.load(WEIGHT_PATH, map_location=DEVICE))
        generator.eval()
    except FileNotFoundError:
        print(f"Error: Could not find weights file at {WEIGHT_PATH}.")
        return
    

    transform = T.Compose([
        T.Resize((512, 512)),
        T.ToTensor(),
        T.Normalize(mean=[0.5], std=[0.5])
    ])

    try:
        image = Image.open(IMAGE_PATH).convert("L")
        mask = Image.open(MASK_PATH).convert("L")
    except FileNotFoundError as e:
        print(f"Error loading image/mask: {e}")
        return
        
    img_tensor = transform(image).unsqueeze(0).to(DEVICE) 
    true_mask_tensor = transform(mask)
    
    with torch.no_grad():
        pred_tensor = generator(img_tensor)
        
    pred_mask_binary = (pred_tensor.squeeze().cpu().numpy() > 0.0).astype(np.uint8)
    true_mask_binary = (true_mask_tensor.squeeze().cpu().numpy() > 0.0).astype(np.uint8)
    
    metrics = calculate_metrics(true_mask_binary, pred_mask_binary)
    
    print("\n--- Evaluation Metrics ---")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.2f}%")

    fig, axes = plt.subplots(1, 3, figsize=(15, 6))
    
    f1_val = metrics["F1 Score (Dice)"]
    iou_val = metrics["IoU (Jaccard)"]

    fig.suptitle(f"F1 Score: {f1_val:.2f}%  |  IoU: {iou_val:.2f}%", 
                 fontsize=16, fontweight='bold', y=0.95)
    
    display_img = img_tensor.squeeze().cpu().numpy() * 0.5 + 0.5
    axes[0].imshow(display_img, cmap='gray')
    axes[0].set_title("Input Image (Green Channel)")
    axes[0].axis('off')

    axes[1].imshow(true_mask_binary, cmap='gray')
    axes[1].set_title("Ground Truth Mask")
    axes[1].axis('off')
    
    axes[2].imshow(pred_mask_binary, cmap='gray')
    axes[2].set_title("Generated Segmentation")
    axes[2].axis('off')

    plt.tight_layout(rect=[0, 0.03, 1, 0.88])
    plt.show()

if __name__ == '__main__':
    evaluate_single_image()