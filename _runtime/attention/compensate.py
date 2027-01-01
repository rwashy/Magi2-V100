from geometry import B,K
"""Approximate only discarded video keys. Use the exact K/V branch LSE and sink."""
from pathlib import Path
import ctypes as c,math,torch,time
from integration import V,N,D,P,SCALE

def mean_square(x):
    tiles=x[:V].view(B,128,x.shape[1],128)
    return torch.linalg.vector_norm(tiles,dim=1,dtype=torch.float32).square_().mul_(1/128).transpose(0,1)

