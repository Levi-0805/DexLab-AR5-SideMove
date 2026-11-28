"""Encode exact previous-motor-target identity in the existing ELU MLP.
No observation/action shape or inference architecture is changed. Reserved
positive ELU channels carry the existing target features, avoiding a wrist
branch jump on a stage change. Remaining channels learn ordinary residuals.
"""
import torch
from torch import nn
@torch.no_grad()
def initialize(policy, scale):
 policy.norm.mean[52:78].zero_();policy.norm.var[52:78].fill_(1.)
 layers=[x for x in policy.actor if isinstance(x,nn.Linear)];assert len(layers)==4
 first,middle,hidden,head=layers;n=26;first.weight[:n]=0;first.bias[:n]=11.
 for i in range(n):first.weight[i,52+i]=1.
 for layer in (middle,hidden):
  layer.weight[:n]=0;layer.weight[:,:n]=0;layer.bias[:n]=0
  for i in range(n):layer.weight[i,i]=1.
 std=policy.norm.var[52:78].sqrt().clamp_min(.10);mean=policy.norm.mean[52:78]
 coefficient=torch.pi*std/scale;head.weight.zero_();head.bias.copy_(torch.pi*mean/scale-11*coefficient)
 for i in range(n):head.weight[i,i]=coefficient[i]
 return dict(reserved_channels=26,previous_target_features=[52,78],constant_positive_bias=11.,inference_architecture_unchanged=True)
def protect(policy):
 layers=[x for x in policy.actor if isinstance(x,nn.Linear)];handles=[]
 for j,layer in enumerate(layers):
  weightmask=torch.ones_like(layer.weight)
  if j==0:weightmask[:26]=0
  elif j<3:weightmask[:26]=0;weightmask[:,:26]=0
  else:weightmask[:,:26]=0
  handles.append(layer.weight.register_hook(lambda g,m=weightmask:g*m))
  if j<3:
   biasmask=torch.ones_like(layer.bias);biasmask[:26]=0;handles.append(layer.bias.register_hook(lambda g,m=biasmask:g*m))
 return handles
