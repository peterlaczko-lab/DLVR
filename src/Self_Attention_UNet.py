import torch
import torch.nn as nn
from torch.nn.functional import relu, sigmoid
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
        
class SelfAttentionBlock(nn.Module):
  def __init__(self, in_dim):
      super().__init__()
      self.chanel_in = in_dim
      
      self.query_conv = nn.Conv2d(in_channels = in_dim, out_channels = in_dim//8, kernel_size = 1)
      self.key_conv = nn.Conv2d(in_channels = in_dim, out_channels = in_dim//8, kernel_size = 1)
      self.value_conv = nn.Conv2d(in_channels = in_dim, out_channels = in_dim, kernel_size = 1)

      self.gamma = nn.Parameter(torch.zeros(1))

  def forward(self, x):
      m_batchsize, C, width, height = x.size()

      #Compute query,keys and values
      proj_query = self.query_conv(x).view(m_batchsize, -1, width*height).permute(0, 2, 1)
      proj_key = self.key_conv(x).view(m_batchsize, -1, width*height)
      proj_value = self.value_conv(x).view(m_batchsize, -1, width*height)

      #Compute attention weights
      att_scores = torch.bmm(proj_query, proj_key)
      att_weights = torch.softmax(att_scores, dim = -1)

      
      #Project attention weights into output 
      out = torch.bmm(proj_value, att_weights.permute(0, 2, 1))
      out = out.view(m_batchsize, C, width, height)

      out = self.gamma*out + x
      return out, att_weights


        
        
class Self_Att_UNet(nn.Module):
    def __init__(self, in_channels, out_channels, n_filters=64):
        super().__init__()

        f = n_filters

        # Encoder
        self.enc1 = EncoderBlock(in_channels=in_channels, out_channels=f)
        self.enc2 = EncoderBlock(in_channels=f, out_channels=2*f)
        self.enc3 = EncoderBlock(in_channels=2*f, out_channels=4*f)
        self.enc4 = EncoderBlock(in_channels=4*f, out_channels=8*f)

        # Self-attention on each skip connection
        #self.att1 = SelfAttentionBlock(f)
        #self.att2 = SelfAttentionBlock(2 * f)
        self.att3 = SelfAttentionBlock(4 * f)
        self.att4 = SelfAttentionBlock(8 * f)

        self.bottleneck = ConvBlock(in_channels=8*f, out_channels=16*f)
       
        # Decoder
        self.dec4 = DecoderBlock(in_channels=16*f, skip_channels=f*8, out_channels=f*8)
        self.dec3 = DecoderBlock(in_channels=8*f, skip_channels=f*4, out_channels=f*4)
        self.dec2 = DecoderBlock(in_channels=4*f, skip_channels=f*2, out_channels=f*2)
        self.dec1 = DecoderBlock(in_channels=2*f, skip_channels=f, out_channels=f)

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
        
        # Self-attention on the skips before they go to the decoder
        #sk1, _ = self.att1(sk1)
        #sk2, _ = self.att2(sk2)
        sk3, _ = self.att3(sk3)
        sk4, _ = self.att4(sk4)


        # Decoder
        # takes prev layer, upsamples, then concats with skip layer and convolutes
        d4 = self.dec4(b, sk4)  # 16f -> 8f + 8f -> 8f
        d3 = self.dec3(d4, sk3) # 8f -> 4f + 4f -> 4f
        d2 = self.dec2(d3, sk2) # 4f -> 2f + 2f -> 2f
        d1 = self.dec1(d2, sk1) # 2f -> f + f -> f

        head = self.outconv(d1)
        
        return self.sigmoid(head)