"""
U-Nets for B-field prediction + one-epoch train/validate helpers (used by 04c_cnn_training.ipynb).

UNet is the baseline U-Net; UNetField is the network of Section 2.5 (04b_cnn_architecture.ipynb),
with encoder_dilations (1, 1, 1, 1) for the dense and (1, 2, 1, 2) for the dilated variant.

Input channels: material mask (0 air / 1 iron / 2 copper / 3 magnet), excitation map.
Output channel: |B| (normalised by the notebook).
"""

import torch
import torch.nn as nn
from tqdm import tqdm


class UNet(nn.Module):
    """
    U-Net architecture for B-field prediction.

    Encoder-decoder with skip connections for spatial detail preservation.
    """

    def __init__(self, in_channels=2, out_channels=1, init_features=32):
        super(UNet, self).__init__()

        features = init_features

        # Encoder (downsampling path)
        self.enc1 = self._block(in_channels, features)      # 256 -> 256
        self.pool1 = nn.MaxPool2d(2, 2)                     # 256 -> 128

        self.enc2 = self._block(features, features * 2)     # 128 -> 128
        self.pool2 = nn.MaxPool2d(2, 2)                     # 128 -> 64

        self.enc3 = self._block(features * 2, features * 4) # 64 -> 64
        self.pool3 = nn.MaxPool2d(2, 2)                     # 64 -> 32

        self.enc4 = self._block(features * 4, features * 8) # 32 -> 32
        self.pool4 = nn.MaxPool2d(2, 2)                     # 32 -> 16

        # Bottleneck
        self.bottleneck = self._block(features * 8, features * 16)  # 16 -> 16

        # Decoder (upsampling path with skip connections)
        self.upconv4 = nn.ConvTranspose2d(features * 16, features * 8, 2, 2)
        self.dec4 = self._block(features * 16, features * 8)  # Concat: 16 + 8

        self.upconv3 = nn.ConvTranspose2d(features * 8, features * 4, 2, 2)
        self.dec3 = self._block(features * 8, features * 4)

        self.upconv2 = nn.ConvTranspose2d(features * 4, features * 2, 2, 2)
        self.dec2 = self._block(features * 4, features * 2)

        self.upconv1 = nn.ConvTranspose2d(features * 2, features, 2, 2)
        self.dec1 = self._block(features * 2, features)

        # Output layer
        self.out_conv = nn.Conv2d(features, out_channels, 1)

    def _block(self, in_channels, features):
        """Double convolution block with BatchNorm and ReLU"""
        return nn.Sequential(
            nn.Conv2d(in_channels, features, 3, padding=1, bias=False),
            nn.BatchNorm2d(features),
            nn.ReLU(inplace=True),
            nn.Conv2d(features, features, 3, padding=1, bias=False),
            nn.BatchNorm2d(features),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        # Encoder
        enc1 = self.enc1(x)
        enc2 = self.enc2(self.pool1(enc1))
        enc3 = self.enc3(self.pool2(enc2))
        enc4 = self.enc4(self.pool3(enc3))

        # Bottleneck
        bottleneck = self.bottleneck(self.pool4(enc4))

        # Decoder with skip connections
        dec4 = self.upconv4(bottleneck)
        dec4 = torch.cat([dec4, enc4], dim=1)
        dec4 = self.dec4(dec4)

        dec3 = self.upconv3(dec4)
        dec3 = torch.cat([dec3, enc3], dim=1)
        dec3 = self.dec3(dec3)

        dec2 = self.upconv2(dec3)
        dec2 = torch.cat([dec2, enc2], dim=1)
        dec2 = self.dec2(dec2)

        dec1 = self.upconv1(dec2)
        dec1 = torch.cat([dec1, enc1], dim=1)
        dec1 = self.dec1(dec1)

        return self.out_conv(dec1)


class ConvBlock(nn.Module):
    """Two 3x3 convolutions with ReLU; padding equal to the dilation keeps the map size."""

    def __init__(self, in_ch, out_ch, dilation=1):
        super().__init__()
        kw = dict(kernel_size=3, padding=dilation, dilation=dilation)
        self.conv1 = nn.Conv2d(in_ch, out_ch, **kw)
        self.conv2 = nn.Conv2d(out_ch, out_ch, **kw)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.conv2(self.act(self.conv1(x))))


class Down(nn.Module):
    """Encoder step: 2x2 max-pool, then a ConvBlock."""

    def __init__(self, in_ch, out_ch, dilation=1):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.block = ConvBlock(in_ch, out_ch, dilation=dilation)

    def forward(self, x):
        return self.block(self.pool(x))


class Up(nn.Module):
    """Decoder step: bilinear 2x upsampling, concatenation with the skip, then a ConvBlock."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.block = ConvBlock(in_ch, out_ch)

    def forward(self, x, skip):
        return self.block(torch.cat([skip, self.up(x)], dim=1))


class UNetField(nn.Module):
    """U-Net for |B| regression (Section 2.5): no normalisation layers, linear output.

    dropout > 0 adds channel dropout (Dropout2d) after each of the four encoder and four
    decoder steps, for Monte Carlo dropout (Section 2.7). It has no weights, so the default
    0 gives the network of Section 2.5 and loads its stored weights unchanged."""

    def __init__(self, in_channels=2, out_channels=1, base=32, encoder_dilations=(1, 1, 1, 1),
                 dropout=0.0):
        super().__init__()
        b, (d1, d2, d3, d4) = base, encoder_dilations
        self.inc = ConvBlock(in_channels, b)
        self.down1, self.down2 = Down(b, 2 * b, d1), Down(2 * b, 4 * b, d2)
        self.down3, self.down4 = Down(4 * b, 8 * b, d3), Down(8 * b, 8 * b, d4)
        self.up1, self.up2 = Up(16 * b, 4 * b), Up(8 * b, 2 * b)
        self.up3, self.up4 = Up(4 * b, b), Up(2 * b, b)
        self.outc = nn.Conv2d(b, out_channels, kernel_size=1)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        skips = [self.inc(x)]
        for down in (self.down1, self.down2, self.down3):
            skips.append(self.drop(down(skips[-1])))
        x = self.drop(self.down4(skips[-1]))
        for up in (self.up1, self.up2, self.up3, self.up4):
            x = self.drop(up(x, skips.pop()))
        return self.outc(x)


# ============================================================================
# Training and Validation Functions
# ============================================================================

def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    epoch_loss = 0.0

    for X, Y in tqdm(dataloader, desc="Training", leave=False):
        X, Y = X.to(device), Y.to(device)

        # Forward pass
        Y_pred = model(X)
        loss = criterion(Y_pred, Y)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item() * X.size(0)

    return epoch_loss / len(dataloader.dataset)


def validate_epoch(model, dataloader, criterion, device):
    """Validate for one epoch"""
    model.eval()
    epoch_loss = 0.0

    with torch.no_grad():
        for X, Y in dataloader:
            X, Y = X.to(device), Y.to(device)
            Y_pred = model(X)
            loss = criterion(Y_pred, Y)
            epoch_loss += loss.item() * X.size(0)

    return epoch_loss / len(dataloader.dataset)
