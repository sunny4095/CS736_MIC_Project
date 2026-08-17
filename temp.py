import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torch.nn import functional as F
import torchvision.transforms as T
from PIL import Image
from tqdm import tqdm
import os
import json

# ==========================================
# 1. Helper Functions and Loss Definitions
# ==========================================
def initialize_weights(layer):    
    if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d)):
        if layer.weight is not None:
            nn.init.normal_(layer.weight.data, 0.0, 0.02)
        if layer.bias is not None:
            nn.init.constant_(layer.bias.data, 0.0)
    elif isinstance(layer, (nn.BatchNorm2d, nn.InstanceNorm2d)):
        if layer.weight is not None:
            nn.init.normal_(layer.weight.data, 1.0, 0.02)
        if layer.bias is not None:
            nn.init.constant_(layer.bias.data, 0.0)
    return None

class GeneratorLoss(nn.Module):
    def __init__(self, alpha=100):
        super().__init__()
        self.alpha = alpha
        self.bce = nn.BCEWithLogitsLoss()
        self.l1 = nn.L1Loss()
        
    def forward(self, fake, real, fake_pred):
        fake_target = torch.ones_like(fake_pred)
        # Adversarial loss + L1 loss as per Pix2Pix paper
        loss = self.bce(fake_pred, fake_target) + self.alpha * self.l1(fake, real)
        return loss

class DiscriminatorLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.loss_fn = nn.BCEWithLogitsLoss()
        
    def forward(self, fake_pred, real_pred):
        fake_target = torch.zeros_like(fake_pred)
        real_target = torch.ones_like(real_pred)
        fake_loss = self.loss_fn(fake_pred, fake_target)
        real_loss = self.loss_fn(real_pred, real_target)
        loss = (fake_loss + real_loss) / 2
        return loss

# ==========================================
# 2. Discriminator Architecture (PatchGAN)
# ==========================================
class BasicBlock(nn.Module):
    """Basic block for Discriminator"""
    def __init__(self, inplanes, outplanes, kernel_size=4, stride=2, padding=1, norm=True):
        super().__init__()
        self.conv = nn.Conv2d(inplanes, outplanes, kernel_size, stride, padding)
        self.isn = None
        if norm:
            self.isn = nn.InstanceNorm2d(outplanes)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)
        
    def forward(self, x):
        fx = self.conv(x)
        if self.isn is not None:
            fx = self.isn(fx)
        fx = self.lrelu(fx)
        return fx
    
class ConditionalDiscriminator(nn.Module):
    """Conditional Discriminator"""
    def __init__(self):
        super().__init__()
        self.block1 = BasicBlock(2, 64, norm=False) # 2 input channels (image + mask)
        self.block2 = BasicBlock(64, 128)
        self.block3 = BasicBlock(128, 256)
        self.block4 = BasicBlock(256, 512)
        self.block5 = nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=1)
        
    def forward(self, x, cond):
        x = torch.cat([x, cond], dim=1)
        fx = self.block1(x)
        fx = self.block2(fx)
        fx = self.block3(fx)
        fx = self.block4(fx)
        fx = self.block5(fx)
        return fx

# ==========================================
# 3. Generator Architecture (U-Net)
# ==========================================
class EncoderBlock(nn.Module):
    """Encoder block"""
    def __init__(self, inplanes, outplanes, kernel_size=4, stride=2, padding=1, norm=True):
        super().__init__()
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)
        self.conv = nn.Conv2d(inplanes, outplanes, kernel_size, stride, padding)
        self.bn = None
        if norm:
            self.bn = nn.BatchNorm2d(outplanes)
        
    def forward(self, x):
        fx = self.lrelu(x)
        fx = self.conv(fx)
        if self.bn is not None:
            fx = self.bn(fx)
        return fx

class DecoderBlock(nn.Module):
    """Decoder block"""
    def __init__(self, inplanes, outplanes, kernel_size=4, stride=2, padding=1, dropout=False):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.deconv = nn.ConvTranspose2d(inplanes, outplanes, kernel_size, stride, padding)
        self.bn = nn.BatchNorm2d(outplanes)       
        self.dropout = None
        if dropout:
            self.dropout = nn.Dropout2d(p=0.5, inplace=True)
            
    def forward(self, x):
        fx = self.relu(x)
        fx = self.deconv(fx)
        fx = self.bn(fx)
        if self.dropout is not None:
            fx = self.dropout(fx)
        return fx
    
class UnetGenerator(nn.Module):
    """Unet-like Encoder-Decoder model"""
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

# ==========================================
# 4. Custom Dataset
# ==========================================
class RetinaDataset(Dataset):
    def __init__(self, image_dir, mask_dir):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        # Assuming 200 images named 001.png to 200.png
        self.filenames = [f"{str(i).zfill(3)}.png" for i in range(1, 201)]
        
        self.transform = T.Compose([
            T.Resize((512, 512)),
            T.ToTensor(),
            T.Normalize(mean=[0.5], std=[0.5]) 
        ])

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        img_name = self.filenames[idx]
        img_path = os.path.join(self.image_dir, img_name)
        mask_path = os.path.join(self.mask_dir, img_name)
        
        # Load the preprocessed green channel directly as grayscale ("L" mode = 1 channel)
        image = Image.open(img_path).convert("L")
        # Load mask as grayscale
        mask = Image.open(mask_path).convert("L")
        
        image_tensor = self.transform(image)
        mask_tensor = self.transform(mask)
        
        return image_tensor, mask_tensor

# ==========================================
# 5. Training Loop
# ==========================================
def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Using device: {device}")

    # Initialize Models
    generator = UnetGenerator().to(device)
    discriminator = ConditionalDiscriminator().to(device)

    generator.apply(initialize_weights)
    discriminator.apply(initialize_weights)

    # Losses
    g_criterion = GeneratorLoss(alpha=100).to(device)
    d_criterion = DiscriminatorLoss().to(device)

    # Optimizers (Adam with lr=0.0002[cite: 1])
    g_optimizer = torch.optim.Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    d_optimizer = torch.optim.Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))

    # Dataset and DataLoader
    dataset = RetinaDataset(image_dir="training_data/images", mask_dir="training_data/masks")
    
    # Shuffle is true to randomize the 60 samples per epoch
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)

    # History tracking
    history = {'g_loss': [], 'd_loss': []}

    # Training Hyperparameters[cite: 1]
    epochs = 200
    iterations_per_epoch = 60

    # Ensure save directory exists
    os.makedirs("saved_weights", exist_ok=True)

    for epoch in range(1, epochs + 1):
        # Set models to train mode
        generator.train()
        discriminator.train()
        
        print(f"\nEpoch [{epoch}/{epochs}]")
        
        # Using tqdm for progress tracking per iteration
        pbar = tqdm(enumerate(dataloader), total=iterations_per_epoch, desc="Training")
        
        for i, (images, masks) in pbar:
            if i >= iterations_per_epoch:
                break # Enforce exactly 60 iterations per epoch
                
            images = images.to(device)
            masks = masks.to(device)

            # ---------------------
            #  Train Discriminator
            # ---------------------
            d_optimizer.zero_grad()
            
            fake_masks = generator(images)
            
            real_preds = discriminator(masks, images)
            fake_preds = discriminator(fake_masks.detach(), images)
            
            d_loss = d_criterion(fake_preds, real_preds)
            d_loss.backward()
            d_optimizer.step()

            # -----------------
            #  Train Generator
            # -----------------
            g_optimizer.zero_grad()
            
            fake_preds_for_g = discriminator(fake_masks, images)
            
            g_loss = g_criterion(fake_masks, masks, fake_preds_for_g)
            g_loss.backward()
            g_optimizer.step()

            # Track losses
            history['g_loss'].append(g_loss.item())
            history['d_loss'].append(d_loss.item())

            # Update tqdm postfix
            pbar.set_postfix({'G_Loss': f"{g_loss.item():.4f}", 'D_Loss': f"{d_loss.item():.4f}"})

        # Save weights at regular intervals (e.g., every 10 epochs)
        if epoch % 10 == 0 or epoch == epochs:
            torch.save(generator.state_dict(), f"saved_weights/generator_epoch_{epoch}.pth")
            torch.save(discriminator.state_dict(), f"saved_weights/discriminator_epoch_{epoch}.pth")

    # Save loss history
    with open("saved_weights/loss_history.json", "w") as f:
        json.dump(history, f)
        
    print("\nTraining Complete! Weights and loss history saved in 'saved_weights' directory.")

if __name__ == '__main__':
    train()