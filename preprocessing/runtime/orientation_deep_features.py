"""Frozen official ResNet18 weights, spatial features; no baseline model training.

Architecture/checkpoint reference: https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet18
Uses full-frame fit/pad at 128 for this separately evaluated orientation descriptor,
not torchvision's 224 centre-cropped classification transform or its accuracy claims.
"""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image
from .preprocessing_workflow import photograph_to_rgb,sha256

FEATURE_VERSION='resnet18_spatial_fullframe128_v1'


class Block(nn.Module):
    def __init__(self,cin,cout,stride=1):
        super().__init__()
        self.conv1=nn.Conv2d(cin,cout,3,stride,1,bias=False);self.bn1=nn.BatchNorm2d(cout)
        self.relu=nn.ReLU(inplace=True)
        self.conv2=nn.Conv2d(cout,cout,3,1,1,bias=False);self.bn2=nn.BatchNorm2d(cout)
        self.downsample=nn.Sequential(nn.Conv2d(cin,cout,1,stride,bias=False),nn.BatchNorm2d(cout)) if stride!=1 or cin!=cout else None
    def forward(self,x):
        shortcut=x if self.downsample is None else self.downsample(x)
        return self.relu(self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x)))))+shortcut)


class ResNet18(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1=nn.Conv2d(3,64,7,2,3,bias=False);self.bn1=nn.BatchNorm2d(64)
        self.relu=nn.ReLU(inplace=True);self.maxpool=nn.MaxPool2d(3,2,1)
        self.layer1=nn.Sequential(Block(64,64),Block(64,64))
        self.layer2=nn.Sequential(Block(64,128,2),Block(128,128))
        self.layer3=nn.Sequential(Block(128,256,2),Block(256,256))
        self.layer4=nn.Sequential(Block(256,512,2),Block(512,512))
        self.avgpool=nn.AdaptiveAvgPool2d((1,1));self.fc=nn.Linear(512,1000)
    def forward(self,x):
        x=self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x=self.layer2(self.layer1(x));a=self.layer3(x);b=self.layer4(a)
        parts=[]
        for z,size in [(a,3),(b,2)]:
            z=F.adaptive_avg_pool2d(z,(size,size))
            z=z-z.mean(dim=(2,3),keepdim=True)
            z=F.normalize(z.flatten(1),dim=1)
            parts.append(z)
        return F.normalize(torch.cat(parts,dim=1),dim=1)


class DeepFeatures:
    feature_version=FEATURE_VERSION
    def __init__(self,weights):
        self.weights=Path(weights)
        if not sha256(self.weights).startswith('f37072fd'):raise ValueError('Official checkpoint hash prefix mismatch')
        self.model=ResNet18()
        self.model.load_state_dict(torch.load(self.weights,map_location='cpu',weights_only=True),strict=True)
        self.model.eval();self.model.requires_grad_(False)
    def __call__(self,image):
        image=photograph_to_rgb(image);image.thumbnail((128,128),Image.Resampling.LANCZOS)
        canvas=Image.new('RGB',(128,128),(0,0,0))
        canvas.paste(image,((128-image.width)//2,(128-image.height)//2))
        a=np.array(canvas,np.float32)/255
        tensors=[]
        for k in range(4):
            z=np.rot90(a,k=-k).copy().transpose(2,0,1)
            tensors.append(torch.from_numpy(z))
        batch=torch.stack(tensors)
        batch=(batch-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
        with torch.inference_mode():return self.model(batch).numpy()
