import torch
import torch.nn as nn
from torch.nn.functional import relu, sigmoid
from torch.utils.data import Dataset, DataLoader
import cv2


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class EncoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = ConvBlock(in_channels, out_channels)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
    
    def forward(self, x):
        skip = self.conv(x)     # just do the convolution part
        down = self.pool(skip)  # pool to downsample
        return skip, down       # return both so both can be used


class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.ups = nn.ConvTranspose2d(in_channels, out_channels, 
                                      kernel_size=2, stride=2)
        self.conv = ConvBlock(in_channels=out_channels+skip_channels, 
                              out_channels=out_channels)

    def forward(self, x, y):
        up = self.ups(x) # upsample
        z = torch.cat([up, y], dim=1) # concat with skip layer
        dec = self.conv(z) # convolution
        return dec
        



        
        
class U_NET(nn.Module):
    def __init__(self, in_channels, out_channels, n_filters=64):
        super().__init__()

        f = n_filters

        # Encoder
        self.enc1 = EncoderBlock(in_channels=in_channels, out_channels=f)
        self.enc2 = EncoderBlock(in_channels=f, out_channels=2*f)
        self.enc3 = EncoderBlock(in_channels=2*f, out_channels=4*f)

        self.bottleneck = ConvBlock(in_channels=4*f, out_channels=8*f)

        self.dec3 = DecoderBlock(in_channels=8*f, skip_channels=f*4, out_channels=f*4)
        self.dec2 = DecoderBlock(in_channels=4*f, skip_channels=f*2, out_channels=f*2)
        self.dec1 = DecoderBlock(in_channels=2*f, skip_channels=f, out_channels=f)

        self.head = nn.Conv2d(f, out_channels, kernel_size=1)


    def forward(self, x):
        # Encoder
        # convolutes and pools, ei is pooled, ski is unpooled
        sk1, e1 = self.enc1(x)  # in_ch -> f
        sk2, e2 = self.enc2(e1) # f -> 2f
        sk3, e3 = self.enc3(e2) # 2f -> 4f

        b  = self.bottleneck(e3) # 4f -> 8f

        # Decoder
        # takes prev layer, upsamples, then concats with skip layer and convolutes
        d3 = self.dec3(b, sk3)  # 8f -> 4f + 4f -> 4f
        d2 = self.dec2(d3, sk2) # 4f -> 2f + 2f -> 2f
        d1 = self.dec1(d2, sk1) # 2f -> f + f -> f
        
        return sigmoid(self.head(d1))
        