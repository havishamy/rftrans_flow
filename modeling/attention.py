import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from modeling.sync_batchnorm.batchnorm import SynchronizedBatchNorm2d
from collections import OrderedDict

class SeparableConv2d(nn.Module):
    def __init__(self, inplanes, planes, kernel_size=3, stride=1, dilation=1, relu_first=True,
                 bias=False, norm_layer=nn.BatchNorm2d):
        super().__init__()
        depthwise = nn.Conv2d(inplanes, inplanes, kernel_size,
                              stride=stride, padding=dilation,
                              dilation=dilation, groups=inplanes, bias=bias)
        bn_depth = norm_layer(inplanes)
        pointwise = nn.Conv2d(inplanes, planes, 1, bias=bias)
        bn_point = norm_layer(planes)

        if relu_first:
            self.block = nn.Sequential(OrderedDict([('relu', nn.ReLU()),
                                                    ('depthwise', depthwise),
                                                    ('bn_depth', bn_depth),
                                                    ('pointwise', pointwise),
                                                    ('bn_point', bn_point)
                                                    ]))
        else:
            self.block = nn.Sequential(OrderedDict([('depthwise', depthwise),
                                                    ('bn_depth', bn_depth),
                                                    ('relu1', nn.ReLU(inplace=True)),
                                                    ('pointwise', pointwise),
                                                    ('bn_point', bn_point),
                                                    ('relu2', nn.ReLU(inplace=True))
                                                    ]))

    def forward(self, x):
        return self.block(x)


class _ConvBNReLU(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                 dilation=1, groups=1, relu6=False, norm_layer=nn.BatchNorm2d):
        super(_ConvBNReLU, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias=False)
        self.bn = norm_layer(out_channels)
        self.relu = nn.ReLU6(True) if relu6 else nn.ReLU(True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class _DeepLabHead(nn.Module):
    def __init__(self, nclass, c1_channels=256, c4_channels=2048, norm_layer=nn.BatchNorm2d):
        super(_DeepLabHead, self).__init__()
        # self.use_aspp = cfg.MODEL.DEEPLABV3_PLUS.USE_ASPP
        # self.use_decoder = cfg.MODEL.DEEPLABV3_PLUS.ENABLE_DECODER
        self.use_decoder = True
        last_channels = c4_channels
        if self.use_decoder:
            self.c1_block = _ConvBNReLU(c1_channels, 48, 1, norm_layer=norm_layer)
            last_channels += 48
        self.block = nn.Sequential(
            SeparableConv2d(last_channels, 256, 3, norm_layer=norm_layer, relu_first=False),
            SeparableConv2d(256, 256, 3, norm_layer=norm_layer, relu_first=False),
            nn.Conv2d(256, nclass, 1))

    def forward(self, x, c1):
        size = c1.size()[2:]
        if self.use_decoder:
            x = F.interpolate(x, size, mode='bilinear', align_corners=True)
            c1 = self.c1_block(c1)
            cat_fmap = torch.cat([x, c1], dim=1)
            return self.block(cat_fmap)

        return self.block(x)


class _DeepLabHead_attention(nn.Module):
    def __init__(self, nclass, c1_channels=64, c4_channels=256,  norm_layer=nn.BatchNorm2d):
        super(_DeepLabHead_attention, self).__init__()
        # self.use_aspp = cfg.MODEL.DEEPLABV3_PLUS.USE_ASPP
        # self.use_decoder = cfg.MODEL.DEEPLABV3_PLUS.ENABLE_DECODER
        self.use_decoder = True
        last_channels = c4_channels
        if self.use_decoder:
            self.c1_block = _ConvBNReLU(c1_channels, 48, 1, norm_layer=norm_layer)
            last_channels += 48

            #self.c2_block = _ConvBNReLU(c2_channel, 24, 1, norm_layer=norm_layer)
            #last_channels += 24

        self.block = nn.Sequential(
            SeparableConv2d(256+48, 256, 3, norm_layer=norm_layer, relu_first=False),
            SeparableConv2d(256, 256, 3, norm_layer=norm_layer, relu_first=False),
            nn.Conv2d(256, nclass, 1))
        '''
        self.block_c2 = nn.Sequential(
            SeparableConv2d(256+24, 256+24, 3, norm_layer=norm_layer, relu_first=False),
            SeparableConv2d(256+24, 256+24, 3, norm_layer=norm_layer, relu_first=False))
        '''

        #self.fus_head_c2 = FusHead(inplane=256+24)
        self.fus_head_c1 = FusHead(inplane=256+48)


    def forward(self, x, c1, attention_map):
        c1_size = c1.size()[2:]
        #c2_size = c2.size()[2:]
        if self.use_decoder:
            '''
            x = F.interpolate(x, c2_size, mode='bilinear', align_corners=True)
            c2 = self.c2_block(c2)
            x = torch.cat([x, c2], dim=1)
            x = self.fus_head_c2(x, attention_map)
            x = self.block_c2(x)
            '''
            x = F.interpolate(x, c1_size, mode='bilinear', align_corners=True)
            c1 = self.c1_block(c1)
            x = torch.cat([x, c1], dim=1)
            x = self.fus_head_c1(x, attention_map)
            return self.block(x)

        return self.block(x)


class FusHead(nn.Module):
    def __init__(self, norm_layer=nn.BatchNorm2d, inplane=256):
        super(FusHead, self).__init__()
        self.conv1 = SeparableConv2d(inplane*2, inplane, 3, norm_layer=norm_layer, relu_first=False)
        self.fc1 = nn.Conv2d(inplane, inplane // 16, kernel_size=1)
        self.fc2 = nn.Conv2d(inplane // 16, inplane, kernel_size=1)

    def forward(self, c, att_map):
        if c.size() != att_map.size():
            att_map  = F.interpolate(att_map, c.size()[2:], mode='bilinear', align_corners=True)

        atted_c = c * att_map
        x = torch.cat([c, atted_c], 1)#512
        x = self.conv1(x) #256

        weight = F.avg_pool2d(x, x.size(2))
        weight = F.relu(self.fc1(weight))
        weight = torch.sigmoid(self.fc2(weight))
        x = x * weight
        return x
