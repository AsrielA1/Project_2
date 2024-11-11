import sys 
sys.path.append(r"D:\Semesters\HKV\Project 2 DS\ver5\utils")

import torch
import torch.nn as nn
import torchvision.transforms.functional as TF 

from tools import count_params, print_params

def init_weight(module, init_type: str=None):
    if init_type == None:
        return
    
    elif init_type == "kaiming_u":
        nn.init.kaiming_uniform_(module.weight)

    elif init_type == "kaiming_n":
        nn.init.kaiming_normal_(module.weight)

    elif init_type == "xavier_u":
        nn.init.xavier_uniform_(module.weight)

    elif init_type == "xavier_n":
        nn.init.xavier_normal_(module.weight)

    else:
        return



    
class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels, dropout=0.5, init_type: str=None):

        super(DoubleConv, self).__init__()
        conv1 = nn.Conv2d(in_channels, out_channels, (3, 3), 1, 1, bias=False)
        conv2 = nn.Conv2d(out_channels, out_channels, (3, 3), 1, 1, bias=False)

        init_weight(conv1, init_type)
        init_weight(conv2, init_type)
        
        self.convBlock = nn.Sequential(
            conv1,
            nn.BatchNorm2d(out_channels),
            nn.Dropout(dropout),
            nn.ReLU(inplace=True),

            conv2,
            nn.BatchNorm2d(out_channels),
            nn.Dropout(dropout),
            nn.ReLU(inplace=True)
        )
    
    def forward(self, x):
        return self.convBlock(x)

class UpLayer(nn.Module):

    def __init__(self, in_channels, out_channels, is_special=False, init_type: str=None):
        super(UpLayer, self).__init__()
        if is_special:
            self.up = nn.ConvTranspose2d(out_channels, out_channels, (2, 2), 2, 0, bias=False)
        else:
            self.up = nn.ConvTranspose2d(in_channels, out_channels, (2, 2), 2, 0, bias=False)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, skip_connection: torch.Tensor, x: torch.Tensor):
        up: torch.Tensor = self.up(x)

        if skip_connection.shape != up.shape:
            shape = skip_connection.shape[2:]
            skip_connection = TF.resize(skip_connection, shape)
        
        x = torch.cat([skip_connection, up], dim=1)
        x = self.conv(x)
        
        return x

    
class UNet(nn.Module):

    def __init__(self, in_channels=3, out_channels=1, feature_fraction=4, dropout=0.5, init_type: str=None):
        super(UNet, self).__init__()
        self.pool = nn.MaxPool2d((2, 2), 2)

        features = [64, 128, 256, 512] 
        features = [x//feature_fraction for x in features]

        # Encoder
        self.conv_down1 = DoubleConv(in_channels, features[0], dropout, init_type)
        self.conv_down2 = DoubleConv(features[0], features[1], dropout, init_type)
        self.conv_down3 = DoubleConv(features[1], features[2], dropout, init_type)
        self.conv_down4 = DoubleConv(features[2], features[3], dropout, init_type)

        # Bottleneck
        self.conv_bottleneck = DoubleConv(features[3], features[3], dropout, init_type)

        # Decoder
        self.up1 = UpLayer(features[3]*2, features[3], True, init_type)
        self.up2 = UpLayer(features[3], features[2], False, init_type)
        self.up3 = UpLayer(features[2], features[1], False, init_type)
        self.up4 = UpLayer(features[1], features[0], False, init_type)

        # Result
        self.final_conv = nn.Conv2d(features[0], out_channels, (1, 1), 1, 0, bias=False)
        init_weight(self.final_conv)

    def forward(self, x): 
        # Encoder
        down1 = self.conv_down1(x)
        x = self.pool(down1)
        down2 = self.conv_down2(x)
        x = self.pool(down2)
        down3 = self.conv_down3(x)
        x = self.pool(down3)
        down4 = self.conv_down4(x)
        x = self.pool(down4)

        # Bottleneck
        x = self.conv_bottleneck(x)

        # Decoder
        x = self.up1(down4, x)
        x = self.up2(down3, x)
        x = self.up3(down2, x)
        x = self.up4(down1, x)
        
        x = self.final_conv(x)

        return x
        
if __name__ == "__main__":
    """
    model = UNet(3, 1, 1, 0.5, "kaiming_u")
    params = count_params(model)
    print("Số lượng parameter: {:.2f}M ({})".format(params/1e6, params))

    model = UNet(3, 1, 2, 0.5, "kaiming_u")
    params = count_params(model)
    print("Số lượng parameter: {:.2f}M ({})".format(params/1e6, params))

    model = UNet(3, 1, 4, 0.5, "kaiming_u")
    params = count_params(model)
    print("Số lượng parameter: {:.2f}M ({})".format(params/1e6, params))
"""
    model = UNet(3, 1, 8, 0.5, "kaiming_u")
    params = count_params(model)
    print("Số lượng parameter: {:.2f}M ({})".format(params/1e6, params))

    print(model.parameters())
    print_params(model)

