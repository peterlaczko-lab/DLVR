import torch
import torch.nn as nn
from torch.nn.functional import relu, sigmoid,  interpolate
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np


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

class AttentionGate(nn.Module):
    def __init__(self, g_channels, s_channels, out_channels):
        super().__init__()
        self.Wg = nn.Sequential(
            nn.Conv2d(g_channels, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels)
        )
        self.Ws = nn.Sequential(
            nn.Conv2d(s_channels, out_channels, kernel_size=1),
            nn.BatchNorm2d(out_channels)
        )
        self.psi = nn.Sequential(
            nn.Conv2d(out_channels, 1, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, g, s):
        g1 = self.Wg(g)       
        s1 = self.Ws(s)       
        out = relu(g1 + s1)   
        psi = self.psi(out)   
        self.last_alpha = psi.detach() #for alpha viewing
        return s * psi        

class EncoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = ConvBlock(in_channels, out_channels)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
    
    def forward(self, x):
            skip = self.conv(x)
            down = self.pool(skip)
            return skip, down

class AG_DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()
        self.att = AttentionGate(in_channels, skip_channels, out_channels)
        self.conv = ConvBlock(in_channels + skip_channels, out_channels)
  
    def forward(self, x, skip):
        x = interpolate(x, scale_factor=2, mode="bilinear", align_corners=True)
        skip = self.att(x, skip)        # Filter skip with attention
        x = torch.cat([x, skip], dim=1) # Merge
        return self.conv(x)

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
        
class Att_Gate_UNet(nn.Module):
    def __init__(self, in_channels, out_channels, n_filters=64):
        super().__init__()

        f = n_filters

        # Encoder
        self.enc1 = EncoderBlock(in_channels=in_channels, out_channels=f)
        self.enc2 = EncoderBlock(in_channels=f, out_channels=2*f)
        self.enc3 = EncoderBlock(in_channels=2*f, out_channels=4*f)
        self.enc4 = EncoderBlock(in_channels=4*f, out_channels=8*f)

        self.bottleneck = ConvBlock(in_channels=8*f, out_channels=16*f)

        self.dec4 = AG_DecoderBlock(in_channels=16*f, skip_channels=f*8, out_channels=f*8)
        self.dec3 = AG_DecoderBlock(in_channels=8*f, skip_channels=f*4, out_channels=f*4)
        self.dec2 = AG_DecoderBlock(in_channels=4*f, skip_channels=f*2, out_channels=f*2)
        self.dec1 = AG_DecoderBlock(in_channels=2*f, skip_channels=f, out_channels=f)

        self.outconv = nn.Conv2d(f, out_channels, kernel_size=1)
        #self.softmax = nn.Softmax(dim=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # Encoder
        # convolutes and pools, ei is pooled, ski is unpooled
        sk1, e1 = self.enc1(x)  # in_ch -> f
        sk2, e2 = self.enc2(e1) # f -> 2f
        sk3, e3 = self.enc3(e2) # 2f -> 4f
        sk4, e4 = self.enc4(e3) # 4f -> 8f

        b  = self.bottleneck(e4) # 8f -> 16f

        # Decoder
        # takes prev layer, upsamples, then concats with skip layer and convolutes
        d4 = self.dec4(b, sk4)  # 16f -> 8f + 8f -> 8f
        d3 = self.dec3(d4, sk3) # 8f -> 4f + 4f -> 4f
        d2 = self.dec2(d3, sk2) # 4f -> 2f + 2f -> 2f
        d1 = self.dec1(d2, sk1) # 2f -> f + f -> f

        head = self.outconv(d1)
        
        return self.sigmoid(head)
