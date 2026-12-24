# Third-party source notices
#
# Sparse tensor operations, sparse attention/transformers, latent flow/VAE
# components, texture sampling and O-Voxel-derived voxelization are adapted
# from TRELLIS.2: https://github.com/microsoft/TRELLIS.2
# The following MIT notice applies to those upstream-derived portions.
#
# MIT License
#
# Copyright (c) Microsoft Corporation.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE
#
# Modified by DuetCrafter contributors: consolidated checkpoint loading,
# resident inference, CUDA voxelization, Blender UV workers and PBR export.
# Original DuetCrafter additions are licensed under Apache-2.0 in LICENSE.
# DINOv3/BiRefNet backbones and checkpoint-provided architecture files remain
# external components under their respective licenses; see their adapters below.
# Full third-party terms and source scope: THIRD_PARTY_LICENSES.md and NOTICE.
#
"""Image-conditioned PBR texture inference bundled with DuetCrafter."""

import atexit
import ctypes
import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from functools import partial
from multiprocessing.connection import Listener
from pathlib import Path

import cv2
import flash_attn
import flex_gemm
import numpy as np
import nvdiffrast.torch as dr
import o_voxel
import PIL.Image
import torch
import torch._dynamo.config as dynamo_config
import torch.nn as nn
import torch.nn.functional as F
import transformers
import trimesh
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from diffusers.utils import BaseOutput
from flex_gemm.ops.spconv import sparse_submanifold_conv3d
from meshlib import mrmeshnumpy, mrmeshpy
from safetensors import safe_open
from tqdm import tqdm
from transformers import DINOv3ViTModel
from transformers.modeling_utils import PreTrainedModel
from transformers.utils.logging import disable_progress_bar


AABB = [[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]]
PBR_ATTR_LAYOUT = {
    "base_color": slice(0, 3),
    "metallic": slice(3, 4),
    "roughness": slice(4, 5),
    "alpha": slice(5, 6),
}
_FLEX_GEMM_ALGO = "masked_implicit_gemm_splitk"
_FLEX_GEMM_HASHMAP_RATIO = 2.0
_SCALE0 = (Fraction(1, 1), Fraction(1, 1), Fraction(1, 1))
_voxel_lib = None
_voxel_lock = threading.Lock()


def _rms(x, norm):
    return (F.normalize(x.float(), dim=-1) * norm.gamma * norm.scale).to(x.dtype)


def _rotate(x, cos, sin):
    pairs = x.float().reshape(*x.shape[:-1], -1, 2)
    real, imag = pairs.unbind(-1)
    cos, sin = cos[:, None], sin[:, None]
    return torch.stack((real * cos - imag * sin, real * sin + imag * cos), -1).flatten(-2).to(x.dtype)


def _sage_attention_op():
    # Keep the optional quantized kernel opaque to Inductor so surrounding
    # LayerNorm/RoPE/MLP fusion still uses a single full graph per block.
    from sageattention import sageattn_qk_int8_pv_fp8_cuda
    namespace = torch.ops.duetcrafter_texture
    if hasattr(namespace, "sage_attention"):
        return namespace.sage_attention.default

    @torch.library.custom_op("duetcrafter_texture::sage_attention", mutates_args=())
    def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return sageattn_qk_int8_pv_fp8_cuda(
            q, k, v, tensor_layout="HND", is_causal=False,
            qk_quant_gran="per_warp", pv_accum_dtype="fp32+fp16")

    @attention.register_fake
    def fake(q, k, v):
        return torch.empty(q.shape, device=q.device, dtype=q.dtype)

    return namespace.sage_attention.default


def dense_block(block, x, mod, context, cos, sin, attention=F.scaled_dot_product_attention, cross_attention=F.scaled_dot_product_attention):
    shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = (block.modulation + mod).chunk(6, dim=1)
    h = block.norm1(x) * (1 + scale_a) + shift_a
    attn = block.self_attn
    q, k, v = attn.to_qkv(h).view(-1, 3, attn.num_heads, attn.head_dim).unbind(1)
    if attn.qk_rms_norm:
        q, k = _rms(q, attn.q_rms_norm), _rms(k, attn.k_rms_norm)
    q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)
    h = attention(
        q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
    )
    h = h.squeeze(0).transpose(0, 1).flatten(1)
    x = x + attn.to_out(h) * gate_a
    h = block.norm2(x)
    attn = block.cross_attn
    q = attn.to_q(h).view(-1, attn.num_heads, attn.head_dim)
    if attn.qk_rms_norm:
        q = _rms(q, attn.q_rms_norm)
    k, v = context
    h = cross_attention(q.transpose(0, 1).unsqueeze(0), k.transpose(1, 2), v.transpose(1, 2))
    h = h.squeeze(0).transpose(0, 1).flatten(1)
    x = x + attn.to_out(h)
    h = block.norm3(x) * (1 + scale_m) + shift_m
    fc, proj = block.mlp.mlp[0], block.mlp.mlp[2]
    h = F.linear(F.gelu(F.linear(h, fc.weight, fc.bias), approximate="tanh"), proj.weight, proj.bias)
    return x + h * gate_m


def enable_dense_dit(model):
    """Compile one dense block shared by every DiT layer. N stays dynamic."""
    backend = os.environ.get("TEXTURE_ATTENTION_BACKEND", "auto").lower()
    if backend not in {"auto", "sdpa", "sage", "sage_self"}:
        raise ValueError(f"unknown TEXTURE_ATTENTION_BACKEND: {backend}")
    attention = F.scaled_dot_product_attention
    if backend == "auto":
        backend = "sdpa"
        if torch.cuda.get_device_capability(next(model.parameters()).device) == (12, 0):
            try:
                attention = _sage_attention_op()
                backend = "sage"
            except (ImportError, OSError):
                pass
    elif backend != "sdpa":
        attention = _sage_attention_op()
    cross = attention if backend == "sage" else F.scaled_dot_product_attention
    model._attention_backend = backend
    model._dense_block = torch.compile(partial(dense_block, attention=attention, cross_attention=cross), dynamic=True, fullgraph=True)
    print(f"texture attention backend: {backend}", flush=True)


def forward_dense(model, x, time_embed, cond):
    """Single-mesh tensor path. The sparse VAE is left untouched."""
    rope = model.blocks[0].self_attn.rope
    key = f"dense_rope_{rope.head_dim}"
    phases = x.get_spatial_cache(key)
    if phases is None:
        phases = rope._get_phases(x.coords[:, 1:].reshape(-1)).reshape(x.coords.shape[0], -1)
        missing = rope.head_dim // 2 - phases.shape[-1]
        if missing:
            phases = torch.cat(
                [phases, torch.ones(phases.shape[0], missing, device=x.device, dtype=phases.dtype)], -1
            )
        phases = phases.real.contiguous(), phases.imag.contiguous()
        x.register_spatial_cache(key, phases)
    h = x.feats
    for block, context in zip(model.blocks, cond):
        h = model._dense_block(block, h, time_embed, context, *phases)
    return x.replace(h)


_CUDA_DUAL_GRID = r"""// GPU port of the O-Voxel scan-line/QEF algorithm (MIT).
// MIT License
// Copyright (c) Microsoft Corporation.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include <cuda_runtime.h>
#include <cstdint>
#include <cmath>

struct V { float x[3]; __device__ float& operator[](int i){return x[i];} };
struct D { double x[3]; __device__ double& operator[](int i){return x[i];} };
__device__ V sub(V a,V b){return {{a[0]-b[0],a[1]-b[1],a[2]-b[2]}};}
__device__ float dot(V a,V b){return (a[0]*b[0]+a[1]*b[1])+a[2]*b[2];}
__device__ V norm(V a){float inv=1.f/sqrtf(dot(a,a));return {{a[0]*inv,a[1]*inv,a[2]*inv}};}
__device__ V cross(V a,V b){return {{a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]}};}
__device__ uint64_t mix(uint64_t x){x^=x>>30;x*=0xbf58476d1ce4e5b9ULL;x^=x>>27;x*=0x94d049bb133111ebULL;return x^(x>>31);}
__device__ int locate(unsigned long long* keys,uint64_t key,int mask,bool insert,int* failure=nullptr){
 int slot=mix(key)&mask;
 for(int n=0;n<min(mask+1,1024);n++,slot=(slot+1)&mask){
  auto seen=insert?atomicCAS(keys+slot,~0ULL,key):keys[slot];
  if(seen==key || (insert && seen==~0ULL))return slot;
  if(!insert && seen==~0ULL)return -1;
 }
 if(failure)atomicOr(failure,8);
 return -1;
}
__device__ uint64_t code(int x,int y,int z,int r){return (uint64_t(x)*(r+1)+y)*(r+1)+z;}
__device__ void addq(float* a,int slot,const float* q){for(int j=0;j<10;j++)atomicAdd(a+slot*14+j,q[j]);}
__device__ void planeq(V a,V b,V c,float* q,V& n){
 n=norm(cross(sub(b,a),sub(c,b)));float p[4]={n[0],n[1],n[2],-dot(n,a)};int i=0;
 for(int y=0;y<4;y++)for(int x=y;x<4;x++)q[i++]=p[y]*p[x];
}
__device__ double lerp(double a,double b,double t,double va,double vb){if(a==b)return va;double w=(t-a)/(b-a);return (1-w)*va+w*vb;}
__device__ int clampi(int x,int r){return max(0,min(r-1,x));}
__global__ void intersect(const V* vs,const int* fs,int nf,int r,unsigned long long* keys,float* acc,int* flags,unsigned long long* first,int mask){
 int f=blockIdx.x*blockDim.x+threadIdx.x;if(f>=nf)return;
 V v[3]={vs[fs[f*3]],vs[fs[f*3+1]],vs[fs[f*3+2]]},normal;float q[10];planeq(v[0],v[1],v[2],q,normal);
 float h=1.f/r;uint64_t event=uint64_t(f)<<32;
 for(int az=0;az<3;az++){
  int ax=(az+1)%3,ay=(az+2)%3;
  D t[3];for(int k=0;k<3;k++)t[k]={{double(v[k][ax]),double(v[k][ay]),double(v[k][az])}};
  // std::sort of three elements, stable for equal coordinates.
  for(int i=1;i<3;i++)for(int j=i;j>0 && t[j][1]<t[j-1][1];j--){D a=t[j];t[j]=t[j-1];t[j-1]=a;}
  int y0=clampi(int(t[0][1]/h),r),ym=clampi(int(t[1][1]/h),r),ye=clampi(int(t[2][1]/h),r);
  for(int half=0;half<2;half++){
   D a=t[half?2:0],b=t[1],c=t[half?0:2];int begin=half?ym:y0,end=half?ye:ym;
   for(int iy=begin;iy<end;iy++){
    double y=float((iy+1)*h);
    double lx=lerp(a[1],b[1],y,a[0],b[0]),lz=lerp(a[1],b[1],y,a[2],b[2]);
    double rx=lerp(a[1],c[1],y,a[0],c[0]),rz=lerp(a[1],c[1],y,a[2],c[2]);
    if(lx>rx){double temp=lx;lx=rx;rx=temp;temp=lz;lz=rz;rz=temp;}
    int start=clampi(int(lx/h),r),stop=clampi(int(rx/h),r);
    for(int ix=start;ix<stop;ix++){
     double x=float((ix+1)*h),z=lerp(lx,rx,x,lz,rz);int iz=int(z/h);
     if(iz>=0 && iz<r)for(int dx=0;dx<2;dx++)for(int dy=0;dy<2;dy++){
      int xyz[3];xyz[ax]=ix+dx;xyz[ay]=iy+dy;xyz[az]=iz;
      int s=locate(keys,code(xyz[0],xyz[1],xyz[2],r),mask,true,flags+mask);if(s<0)continue;
      addq(acc,s,q);float p[3];p[ax]=float(x);p[ay]=float(y);p[az]=float(z);
      for(int k=0;k<3;k++)atomicAdd(acc+s*14+10+k,p[k]);atomicAdd(acc+s*14+13,1.f);
      if(dx==0 && dy==0)atomicOr(flags+s,1<<az);
      atomicMin(first+s,(unsigned long long)(event++));
     }
    }
   }
  }
 }
}
__global__ void faceq(const V* vs,const int* fs,int nf,int r,unsigned long long* keys,float* acc,int mask){
 int f=blockIdx.x*blockDim.x+threadIdx.x;if(f>=nf)return;
 V v[3]={vs[fs[f*3]],vs[fs[f*3+1]],vs[fs[f*3+2]]},n;float q[10];planeq(v[0],v[1],v[2],q,n);
 V e[3]={sub(v[1],v[0]),sub(v[2],v[1]),sub(v[0],v[2])};float h=1.f/r;int lo[3],hi[3];
 for(int k=0;k<3;k++){lo[k]=max(0,int(fminf(v[0][k],fminf(v[1][k],v[2][k]))/h));hi[k]=min(r,int(fmaxf(v[0][k],fmaxf(v[1][k],v[2][k]))/h+1));}
 V c={{n[0]>0?h:0,n[1]>0?h:0,n[2]>0?h:0}},a=sub(c,v[0]),b;for(int k=0;k<3;k++)b[k]=h-c[k]-v[0][k];float d1=dot(n,a),d2=dot(n,b);
 float nx[3][3],ny[3][3],dd[3][3];
 // XY, YZ, ZX projections, matching upstream arithmetic.
 for(int az=0;az<3;az++){
  int ax=(az+1)%3,ay=(az+2)%3;int mul=n[az]<0?-1:1;
  for(int j=0;j<3;j++){nx[az][j]=-mul*e[j][ay];ny[az][j]=mul*e[j][ax];dd[az][j]=-(nx[az][j]*v[j][ax]+ny[az][j]*v[j][ay])+(fmaxf(nx[az][j],0.f)*h+fmaxf(ny[az][j],0.f)*h);}
 }
 for(int z=lo[2];z<hi[2];z++)for(int y=lo[1];y<hi[1];y++)for(int x=lo[0];x<hi[0];x++){
  V p={{x*h,y*h,z*h}};float np=dot(n,p);if((np+d1)*(np+d2)>0)continue;
  bool pass=true;for(int az=0;az<3;az++)for(int j=0;j<3;j++)if(nx[az][j]*p[(az+1)%3]+ny[az][j]*p[(az+2)%3]+dd[az][j]<0)pass=false;
  if(pass){int s=locate(keys,code(x,y,z,r),mask,false);if(s>=0)addq(acc,s,q);}
 }
}
__global__ void boundaryq(const V* vs,const int* edges,int ne,int r,unsigned long long* keys,float* acc,int mask,float weight){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=ne)return;V a=vs[edges[i*2]],b=vs[edges[i*2+1]];
 double dir[3];double len=0;for(int k=0;k<3;k++){dir[k]=float(b[k]-a[k]);len+=dir[k]*dir[k];}len=sqrt(len);if(len<1e-6)return;for(int k=0;k<3;k++)dir[k]/=len;
 float Q[4][4]={};for(int y=0;y<3;y++)for(int x=0;x<3;x++)Q[y][x]=(y==x?1.f:0.f)-float(dir[y]*dir[x]);
 for(int y=0;y<3;y++){Q[y][3]=-((Q[y][0]*a[0]+Q[y][1]*a[1])+Q[y][2]*a[2]);Q[3][y]=Q[y][3];}
 Q[3][3]=-((a[0]*Q[0][3]+a[1]*Q[1][3])+a[2]*Q[2][3]);float q[10];int l=0;for(int y=0;y<4;y++)for(int x=y;x<4;x++)q[l++]=weight*Q[y][x];
 float h=1.f/r;int cur[3],step[3];double tm[3],dt[3];for(int k=0;k<3;k++){cur[k]=int(floorf(a[k]/h));step[k]=dir[k]>0?1:-1;if(dir[k]==0){tm[k]=dt[k]=INFINITY;}else{float border=h*(cur[k]+(step[k]>0?1:0));tm[k]=(border-a[k])/dir[k];dt[k]=h/fabs(dir[k]);}}
 for(int iter=0;iter<r*4+10;iter++){
  if(cur[0]>=0&&cur[0]<r&&cur[1]>=0&&cur[1]<r&&cur[2]>=0&&cur[2]<r){int s=locate(keys,code(cur[0],cur[1],cur[2],r),mask,false);if(s>=0)addq(acc,s,q);}
  int ax=tm[0]<tm[1]?(tm[0]<tm[2]?0:2):(tm[1]<tm[2]?1:2);if(tm[ax]>len)break;cur[ax]+=step[ax];tm[ax]+=dt[ax];
 }
}
__device__ bool solve3(double A[3][3],double b[3],int n,double* x){
 for(int k=0;k<n;k++){int pivot=k;for(int j=k+1;j<n;j++)if(fabs(A[j][k])>fabs(A[pivot][k]))pivot=j;
  if(fabs(A[pivot][k])<1e-20)return false;
  if(pivot!=k){for(int j=k;j<n;j++){double t=A[k][j];A[k][j]=A[pivot][j];A[pivot][j]=t;}double t=b[k];b[k]=b[pivot];b[pivot]=t;}
  for(int i=k+1;i<n;i++){double f=A[i][k]/A[k][k];for(int j=k+1;j<n;j++)A[i][j]-=f*A[k][j];b[i]-=f*b[k];}}
 for(int k=n-1;k>=0;k--){double v=b[k];for(int j=k+1;j<n;j++)v-=A[k][j]*x[j];x[k]=v/A[k][k];}return true;
}
__global__ void solveq(const long long* slots,int count,int r,const unsigned long long* keys,const float* acc,const int* flags,int* coords,float* vertices,bool* isect,float reg){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;int s=slots[i];uint64_t key=keys[s];int xyz[3];xyz[2]=key%(r+1);key/=r+1;xyz[1]=key%(r+1);xyz[0]=key/(r+1);
 float Q[4][4];int j=0;for(int y=0;y<4;y++)for(int x=y;x<4;x++)Q[x][y]=Q[y][x]=acc[s*14+j++];
 float cnt=acc[s*14+13],p[3];for(int k=0;k<3;k++)p[k]=acc[s*14+10+k]/cnt;
 float w=reg*cnt;for(int k=0;k<3;k++){Q[k][k]+=w;Q[k][3]-=w*p[k];Q[3][k]=Q[k][3];}Q[3][3]+=w*((p[0]*p[0]+p[1]*p[1])+p[2]*p[2]);
 double lo[3],hi[3],bestp[3],best=INFINITY;for(int k=0;k<3;k++){lo[k]=float(xyz[k]*(1.f/r));hi[k]=float((xyz[k]+1)*(1.f/r));bestp[k]=p[k];}
 // 0=free, 1=lower, 2=upper; all 27 active sets of the box constraints.
 for(int state=0;state<27;state++){
  int tmp=state,freeaxes[3],nf=0;double v[3];for(int k=0;k<3;k++){int mode=tmp%3;tmp/=3;if(!mode)freeaxes[nf++]=k;v[k]=mode==2?hi[k]:lo[k];}
  double A[3][3]={},b[3]={},x[3]={};
  for(int y=0;y<nf;y++){int ay=freeaxes[y];b[y]=-Q[ay][3];for(int k=0;k<3;k++){bool isfree=false;for(int t=0;t<nf;t++)if(freeaxes[t]==k)isfree=true;if(!isfree)b[y]-=Q[ay][k]*v[k];}for(int xx=0;xx<nf;xx++)A[y][xx]=Q[ay][freeaxes[xx]];}
  if(nf && !solve3(A,b,nf,x))continue;bool valid=true;for(int t=0;t<nf;t++){int k=freeaxes[t];v[k]=x[t];if(v[k]<lo[k]||v[k]>hi[k])valid=false;}if(!valid)continue;
  // Centered quadratic cost avoids cancellation of the large constant term.
  double err=0;for(int y=0;y<3;y++){double dy=v[y]-p[y],g=Q[y][3];for(int k=0;k<3;k++)g+=Q[y][k]*double(p[k]);err+=2*dy*g;for(int k=0;k<3;k++)err+=dy*Q[y][k]*(v[k]-p[k]);}
  if(err<best){best=err;for(int k=0;k<3;k++)bestp[k]=v[k];}if(state==0)break;
 }
 for(int k=0;k<3;k++){coords[i*3+k]=xyz[k];vertices[i*3+k]=bestp[k];isect[i*3+k]=(flags[s]&(1<<k))!=0;}
}
extern "C" int voxelize(void* vs,void* fs,int nf,int r,void* keys,void* acc,void* flags,void* first,int slots,void* edges,int ne,float bw,void* stream){
 auto st=(cudaStream_t)stream;intersect<<<(nf+63)/64,64,0,st>>>((V*)vs,(int*)fs,nf,r,(unsigned long long*)keys,(float*)acc,(int*)flags,(unsigned long long*)first,slots-1);
 faceq<<<(nf+63)/64,64,0,st>>>((V*)vs,(int*)fs,nf,r,(unsigned long long*)keys,(float*)acc,slots-1);
 if(ne)boundaryq<<<(ne+127)/128,128,0,st>>>((V*)vs,(int*)edges,ne,r,(unsigned long long*)keys,(float*)acc,slots-1,bw);
 return int(cudaGetLastError());
}
extern "C" int solve(void* slots,int n,int r,void* keys,void* acc,void* flags,void* coords,void* vertices,void* isect,float reg,void* stream){solveq<<<(n+127)/128,128,0,(cudaStream_t)stream>>>((long long*)slots,n,r,(unsigned long long*)keys,(float*)acc,(int*)flags,(int*)coords,(float*)vertices,(bool*)isect,reg);return int(cudaGetLastError());}
"""


def prepare():
    """Compile and load the CUDA dual-grid extension. The CPU path stays available."""
    global _voxel_lib
    with _voxel_lock:
        if _voxel_lib is not None:
            return _voxel_lib
        source_text = _CUDA_DUAL_GRID if _CUDA_DUAL_GRID.endswith("\n") else _CUDA_DUAL_GRID + "\n"
        major, minor = torch.cuda.get_device_capability()
        arch = f"sm_{major}{minor}"
        digest = hashlib.sha256(source_text.encode() + arch.encode()).hexdigest()[:16]
        directory = Path(os.environ.get("TEXTURE_NATIVE_CACHE", str(Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")).expanduser() / "duetcrafter/texture"))).expanduser()
        if not directory.is_absolute():
            directory = Path(__file__).resolve().parent / directory
        directory = directory / digest
        directory.mkdir(parents=True, exist_ok=True)
        binary = directory / "dual_grid.so"
        source = directory / "dual_grid.cu"
        with (directory / "build.lock").open("a") as build_lock:
            fcntl.flock(build_lock, fcntl.LOCK_EX)
            if not binary.exists():
                source.write_text(source_text)
                temporary = directory / f"dual_grid.{os.getpid()}.so"
                try:
                    subprocess.run(
                        ["nvcc", "-O3", "-std=c++17", "--shared", "-Xcompiler", "-fPIC",
                         "--fmad=false", "-arch=" + arch, str(source), "-o", str(temporary)],
                        check=True,
                    )
                    os.replace(temporary, binary)
                finally:
                    if temporary.exists():
                        temporary.unlink()
        _voxel_lib = ctypes.CDLL(str(binary))
        pointer, integer, floating = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
        _voxel_lib.voxelize.argtypes = [pointer, pointer, integer, integer, pointer, pointer, pointer, pointer, integer, pointer, integer, floating, pointer]
        _voxel_lib.voxelize.restype = integer
        _voxel_lib.solve.argtypes = [pointer, integer, integer, pointer, pointer, pointer, pointer, pointer, pointer, floating, pointer]
        _voxel_lib.solve.restype = integer
        return _voxel_lib


@torch.no_grad()
def mesh_to_flexible_dual_grid(vertices, faces, grid_size=1024, aabb=None,
                               face_weight=1., boundary_weight=.2, regularization_weight=.01, timing=False):
    if (aabb is None or not isinstance(grid_size, int) or grid_size not in (512, 1024)
            or face_weight != 1. or regularization_weight <= 0.):
        return o_voxel.convert.mesh_to_flexible_dual_grid(
            vertices.cpu(), faces.cpu(), grid_size=grid_size, aabb=aabb, face_weight=face_weight,
            boundary_weight=boundary_weight, regularization_weight=regularization_weight, timing=timing,
        )
    bounds = torch.as_tensor(aabb, dtype=torch.float32, device="cpu")
    if not torch.equal(bounds[1] - bounds[0], torch.ones(3)):
        raise ValueError("CUDA voxelizer expects a unit cubic AABB")
    lib = prepare()
    device = torch.device("cuda")
    stream = torch.cuda.current_stream().cuda_stream
    v = (vertices.detach().cpu().float() - bounds[0]).contiguous().to(device)
    fc = faces.detach().cpu().int().contiguous()
    f = fc.to(device)
    # The scan-line algorithm can produce coordinate grid_size at shared corners.
    # Table uses 4.27M occupied cells; 16M slots keeps load comfortably below 0.5.
    size = 1 << (24 if grid_size == 1024 else 22)
    keys = torch.full((size,), -1, dtype=torch.int64, device=device)
    first = torch.full_like(keys, -1)
    acc = torch.zeros((size, 14), dtype=torch.float32, device=device)
    flags = torch.zeros((size,), dtype=torch.int32, device=device)
    if boundary_weight > 0:
        edges = f[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2).long()
        lo = edges.min(dim=1).values
        hi = edges.max(dim=1).values
        packed = (lo << 32) | hi
        packed = packed.sort().values
        unique, count = torch.unique_consecutive(packed, return_counts=True)
        boundary = unique[count == 1]
        edges = torch.stack([boundary >> 32, boundary & 0xffffffff], dim=1).int().contiguous()
    else:
        edges = torch.empty((0, 2), dtype=torch.int32, device=device)
    rc = lib.voxelize(
        v.data_ptr(), f.data_ptr(), len(f), grid_size, keys.data_ptr(), acc.data_ptr(),
        flags.data_ptr(), first.data_ptr(), size, edges.data_ptr(), len(edges), boundary_weight, stream,
    )
    if rc:
        raise RuntimeError(f"CUDA voxelization launch failed: {rc}")
    slots = torch.nonzero(keys != -1).flatten()
    if int(flags[-1].item()) & 8 or len(slots) > size * 0.7:
        return o_voxel.convert.mesh_to_flexible_dual_grid(
            vertices.cpu(), faces.cpu(), grid_size=grid_size, aabb=aabb, face_weight=face_weight,
            boundary_weight=boundary_weight, regularization_weight=regularization_weight, timing=timing,
        )
    if len(slots) == 0:
        return (
            torch.empty((0, 3), dtype=torch.int32, device=device),
            torch.empty((0, 3), dtype=torch.float32, device=device),
            torch.empty((0, 3), dtype=torch.bool, device=device),
        )
    # Match the original first-encounter order, independently of CUDA scheduling.
    order = torch.argsort(first[slots], stable=True)
    slots = slots[order].contiguous()
    coords = torch.empty((len(slots), 3), dtype=torch.int32, device=device)
    dual = torch.empty((len(slots), 3), dtype=torch.float32, device=device)
    intersected = torch.empty((len(slots), 3), dtype=torch.bool, device=device)
    rc = lib.solve(
        slots.data_ptr(), len(slots), grid_size, keys.data_ptr(), acc.data_ptr(), flags.data_ptr(),
        coords.data_ptr(), dual.data_ptr(), intersected.data_ptr(), regularization_weight, stream,
    )
    if rc:
        raise RuntimeError(f"CUDA QEF launch failed: {rc}")
    return coords, dual, intersected


def _copy_safetensors(module, path, prefix):
    """Load native TRELLIS.2 keys or the prefixed local checkpoint representation."""
    slots = dict(module.named_parameters())
    slots.update(module.named_buffers())
    expected = set(module.state_dict())
    filled = set()
    with safe_open(path, framework="pt", device="cpu") as handle:
        keys = set(handle.keys())
        if not any(key.startswith(prefix) for key in keys) and expected <= keys:
            prefix = ""
        for key in keys:
            if not key.startswith(prefix):
                continue
            name = key[len(prefix) :]
            if name not in expected:
                continue
            if tuple(handle.get_slice(key).get_shape()) != tuple(slots[name].shape):
                raise ValueError(f"Texture weight shape mismatch: {key}")
            value = handle.get_tensor(key)
            with torch.no_grad():
                slots[name].copy_(value)
            filled.add(name)
            del value
    missing = expected - filled
    if missing:
        sample = ", ".join(sorted(missing)[:8])
        raise RuntimeError(f"missing {len(missing)} weights from {path}, for example {sample}")


def _read_json(path):
    with open(path, "r") as handle:
        return json.load(handle)


class VarLenTensor:
    """Variable-length sequence. Cross-attention falls back to this type only when a row is all -1 padding."""

    def __init__(self, feats, layout=None):
        self.feats = feats
        self.layout = layout if layout is not None else [slice(0, feats.shape[0])]

    @staticmethod
    def layout_from_seqlen(seqlen):
        layout = []
        start = 0
        for length in seqlen:
            layout.append(slice(start, start + length))
            start += length
        return layout

    def __len__(self):
        return len(self.layout)

    @property
    def shape(self):
        return torch.Size([len(self.layout), *self.feats.shape[1:]])

    @property
    def dtype(self):
        return self.feats.dtype

    @property
    def device(self):
        return self.feats.device

    def replace(self, feats):
        return VarLenTensor(feats, self.layout)

    def float(self):
        return self.replace(self.feats.float())

    def type(self, dtype):
        return self.replace(self.feats.type(dtype))

    def reshape(self, *shape):
        return self.replace(self.feats.reshape(self.feats.shape[0], *shape))

    def to(self, *args, **kwargs):
        dtype = args[0] if args and isinstance(args[0], torch.dtype) else kwargs.get("dtype")
        device = None if args and isinstance(args[0], torch.dtype) else (args[0] if args else kwargs.get("device"))
        return self.replace(self.feats.to(device=device, dtype=dtype))


class SparseTensor(VarLenTensor):
    """flex_gemm sparse tensor. replace always keeps the spatial cache so PBR decoding can reuse the occupancy pyramid."""

    def __init__(self, *args, **kwargs):
        scale = kwargs.pop("scale", _SCALE0)
        spatial_cache = kwargs.pop("spatial_cache", None)
        if args and isinstance(args[0], dict):
            self.data = args[0]
            shape = args[1] if len(args) > 1 else kwargs.get("shape")
        elif (args and isinstance(args[0], torch.Tensor)) or "feats" in kwargs:
            if args and isinstance(args[0], torch.Tensor):
                feats = args[0]
                coords = args[1]
                shape = args[2] if len(args) > 2 else kwargs.get("shape")
            else:
                feats = kwargs["feats"]
                coords = kwargs["coords"]
                shape = kwargs.get("shape")
            self.data = {"feats": feats, "coords": coords}
        else:
            raise TypeError("SparseTensor requires feats/coords or data")
        self._shape = shape
        self._scale = scale
        self._spatial_cache = {} if spatial_cache is None else spatial_cache

    def __len__(self):
        return len(self.layout)

    @property
    def feats(self):
        return self.data["feats"]

    @property
    def coords(self):
        return self.data["coords"]

    @property
    def shape(self):
        if self._shape is None:
            layout = self.get_spatial_cache("layout")
            if layout is not None:
                batch = len(layout)
            elif self.coords.numel() == 0 or self.coords.shape[0] == 0:
                batch = 0
            else:
                batch = int(self.coords[:, 0].max().item()) + 1
            self._shape = torch.Size([batch, *self.feats.shape[1:]])
        return self._shape

    @property
    def layout(self):
        layout = self.get_spatial_cache("layout")
        if layout is None:
            batch = self.shape[0]
            if self.coords.numel() == 0:
                layout = [slice(0, 0) for _ in range(batch)]
            else:
                seq_len = torch.bincount(self.coords[:, 0], minlength=batch)
                offset = torch.cumsum(seq_len, dim=0)
                layout = [slice(int(offset[i] - seq_len[i]), int(offset[i])) for i in range(batch)]
            self.register_spatial_cache("layout", layout)
        return layout

    @property
    def spatial_shape(self):
        spatial_shape = self.get_spatial_cache("shape")
        if spatial_shape is None:
            if self.coords is None or self.coords.numel() == 0 or self.coords.shape[0] == 0:
                spatial_shape = torch.Size((0, 0, 0))
            else:
                spatial_shape = torch.Size((self.coords[:, 1:].max(0)[0] + 1).tolist())
            self.register_spatial_cache("shape", spatial_shape)
        return spatial_shape

    @property
    def seqlen(self):
        seqlen = self.get_spatial_cache("seqlen")
        if seqlen is None:
            seqlen = torch.tensor([item.stop - item.start for item in self.layout], dtype=torch.long, device=self.device)
            self.register_spatial_cache("seqlen", seqlen)
        return seqlen

    @property
    def batch_boardcast_map(self):
        mapping = self.get_spatial_cache("batch_boardcast_map")
        if mapping is None:
            mapping = torch.repeat_interleave(torch.arange(len(self.layout), device=self.device), self.seqlen)
            self.register_spatial_cache("batch_boardcast_map", mapping)
        return mapping

    def to(self, *args, **kwargs):
        device = None
        dtype = None
        if len(args) == 2:
            device, dtype = args
        elif len(args) == 1:
            if isinstance(args[0], torch.dtype):
                dtype = args[0]
            else:
                device = args[0]
        if "dtype" in kwargs:
            dtype = kwargs["dtype"]
        if "device" in kwargs:
            device = kwargs["device"]
        non_blocking = kwargs.get("non_blocking", False)
        copy = kwargs.get("copy", False)
        feats = self.feats.to(device=device, dtype=dtype, non_blocking=non_blocking, copy=copy)
        coords = self.coords.to(device=device, non_blocking=non_blocking, copy=copy)
        return self.replace(feats, coords)

    def cpu(self):
        return self.replace(self.feats.cpu(), self.coords.cpu())

    def cuda(self):
        return self.replace(self.feats.cuda(), self.coords.cuda())

    def unbind(self, dim):
        return [self.replace(feats) for feats in self.feats.unbind(dim)]

    def replace(self, feats, coords=None):
        new_data = {
            "feats": feats,
            "coords": self.data["coords"] if coords is None else coords,
        }
        shape = torch.Size([self._shape[0], *feats.shape[1:]]) if self._shape is not None else None
        return SparseTensor(new_data, shape=shape, scale=self._scale, spatial_cache=self._spatial_cache)

    def __elemwise__(self, other, op):
        if isinstance(other, torch.Tensor):
            # The pipeline has one sample. Modulation is [1, C]; broadcasting
            # directly avoids a device-to-host shape query and an N x C gather.
            if other.ndim <= 2 and self.shape[0] == 1:
                return self.replace(op(self.feats, other))
            try:
                other = torch.broadcast_to(other, self.shape)
                other = other[self.batch_boardcast_map]
            except Exception:
                pass
        if isinstance(other, VarLenTensor):
            other = other.feats
        return self.replace(op(self.feats, other))

    def __add__(self, other):
        return self.__elemwise__(other, torch.add)

    def __radd__(self, other):
        return self.__elemwise__(other, torch.add)

    def __sub__(self, other):
        return self.__elemwise__(other, torch.sub)

    def __rsub__(self, other):
        return self.__elemwise__(other, lambda x, y: torch.sub(y, x))

    def __mul__(self, other):
        return self.__elemwise__(other, torch.mul)

    def __rmul__(self, other):
        return self.__elemwise__(other, torch.mul)

    def __truediv__(self, other):
        return self.__elemwise__(other, torch.div)

    def register_spatial_cache(self, key, value):
        scale_key = str(self._scale)
        if scale_key not in self._spatial_cache:
            self._spatial_cache[scale_key] = {}
        self._spatial_cache[scale_key][key] = value

    def get_spatial_cache(self, key=None):
        level = self._spatial_cache.get(str(self._scale), {})
        if key is None:
            return level
        return level.get(key, None)

    def __repr__(self):
        return f"SparseTensor(shape={self.shape}, dtype={self.dtype}, device={self.device})"


def sparse_cat(inputs, dim=0):
    if dim == 0:
        raise RuntimeError("texture sampling concatenates the shape latent on the channel dimension only")
    return inputs[0].replace(torch.cat([item.feats for item in inputs], dim=dim))


class SparseLinear(nn.Linear):
    def forward(self, x):
        return x.replace(super().forward(x.feats))


class SparseConv3d(nn.Module):
    """flex_gemm submanifold convolution. Weight layout is (Co, Kd, Kh, Kw, Ci)."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, dilation=1, padding=None, bias=True, indice_key=None):
        super().__init__()
        del indice_key
        if stride != 1 or padding is not None:
            raise RuntimeError("flex_gemm only supports submanifold convolution with stride=1 and padding=None")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = (kernel_size, kernel_size, kernel_size) if isinstance(kernel_size, int) else tuple(kernel_size)
        self.stride = (stride, stride, stride)
        self.dilation = (dilation, dilation, dilation) if isinstance(dilation, int) else tuple(dilation)
        self.weight = nn.Parameter(torch.empty(out_channels, *self.kernel_size, in_channels))
        if bias:
            self.bias = nn.Parameter(torch.empty(out_channels))
        else:
            self.register_parameter("bias", None)

    def forward(self, x):
        if x.coords.shape[0] == 0:
            return x.replace(x.feats.new_zeros((0, self.out_channels)))
        flex_gemm.ops.spconv.set_algorithm(_FLEX_GEMM_ALGO)
        flex_gemm.ops.spconv.set_hashmap_ratio(_FLEX_GEMM_HASHMAP_RATIO)
        _, kd, kh, kw, _ = self.weight.shape
        cache_key = f"SubMConv3d_neighbor_cache_{kw}x{kh}x{kd}_dilation{self.dilation}"
        neighbor_cache = x.get_spatial_cache(cache_key)
        out, neighbor_cache_out = sparse_submanifold_conv3d(
            x.feats,
            x.coords,
            torch.Size([*x.shape, *x.spatial_shape]),
            self.weight,
            self.bias,
            neighbor_cache,
            self.dilation,
        )
        if neighbor_cache is None:
            x.register_spatial_cache(cache_key, neighbor_cache_out)
        return x.replace(out)


class SparseGELU(nn.GELU):
    def forward(self, x):
        return x.replace(super().forward(x.feats))


class SparseSpatial2Channel(nn.Module):
    def __init__(self, factor=2):
        super().__init__()
        self.factor = factor

    def forward(self, x):
        dim = x.coords.shape[-1] - 1
        cache = x.get_spatial_cache(f"spatial2channel_{self.factor}")
        if cache is None:
            coord = list(x.coords.unbind(dim=-1))
            for axis in range(dim):
                coord[axis + 1] = coord[axis + 1] // self.factor
            subidx = x.coords[:, 1:] % self.factor
            subidx = sum(subidx[..., axis] * self.factor ** axis for axis in range(dim))
            max_size = [(size + self.factor - 1) // self.factor for size in x.spatial_shape]
            offset = torch.cumprod(torch.tensor(max_size[::-1]), 0).tolist()[::-1] + [1]
            code = sum(item * scale for item, scale in zip(coord, offset))
            code, idx = code.unique(return_inverse=True)
            new_coords = torch.stack(
                [code // offset[0]] + [(code // offset[axis + 1]) % max_size[axis] for axis in range(dim)],
                dim=-1,
            )
        else:
            new_coords, idx, subidx = cache
            max_size = None
        packed = self.factor ** dim
        new_feats = torch.zeros(new_coords.shape[0] * packed, x.feats.shape[1], device=x.feats.device, dtype=x.feats.dtype)
        new_feats[idx * packed + subidx] = x.feats
        new_shape = None if x._shape is None else torch.Size([x._shape[0], x._shape[1] * packed])
        out = SparseTensor(new_feats.reshape(new_coords.shape[0], -1), new_coords, new_shape)
        out._scale = tuple(scale * self.factor for scale in x._scale)
        out._spatial_cache = x._spatial_cache
        if cache is None:
            x.register_spatial_cache(f"spatial2channel_{self.factor}", (new_coords, idx, subidx))
            out.register_spatial_cache(f"channel2spatial_{self.factor}", (x.coords, idx, subidx))
            out.register_spatial_cache("shape", torch.Size(max_size))
        return out


class SparseChannel2Spatial(nn.Module):
    def __init__(self, factor=2):
        super().__init__()
        self.factor = factor

    def forward(self, x, subdivision=None):
        if subdivision is not None:
            raise RuntimeError("PBR decoding does not predict subdivision")
        dim = x.coords.shape[-1] - 1
        cache = x.get_spatial_cache(f"channel2spatial_{self.factor}")
        if cache is None:
            num_sub = self.factor ** dim
            new_coords = x.coords.clone().detach()
            new_coords[:, 1:] *= self.factor
            new_coords = torch.repeat_interleave(new_coords, num_sub, dim=0)
            subidx = torch.arange(num_sub, device=x.device).repeat(x.coords.shape[0])
            for axis in range(dim):
                new_coords[:, axis + 1] += subidx // self.factor ** axis % self.factor
            idx = torch.repeat_interleave(torch.arange(x.coords.shape[0], device=x.device), num_sub, dim=0)
        else:
            new_coords, idx, subidx = cache
        packed = self.factor ** dim
        flat = x.feats.reshape(x.feats.shape[0] * packed, -1)
        new_feats = flat[idx * packed + subidx]
        new_shape = None if x._shape is None else torch.Size([x._shape[0], x._shape[1] // packed])
        out = SparseTensor(new_feats, new_coords, new_shape)
        out._scale = tuple(scale / self.factor for scale in x._scale)
        if cache is not None:
            out._spatial_cache = x._spatial_cache
        return out


def _seqlen_of(x):
    return [x.layout[i].stop - x.layout[i].start for i in range(x.shape[0])]


def _cu_seqlens(seqlen, device):
    return torch.cat([torch.tensor([0]), torch.cumsum(torch.tensor(seqlen), dim=0)]).int().to(device)


def sparse_scaled_dot_product_attention(*args):
    # Every mesh in this pipeline is a single sequence. Fixed-length Flash
    # Attention avoids constructing and uploading cu_seqlens at every layer.
    if args[0].shape[0] == 1:
        q = args[0]
        if len(args) == 1:
            out = flash_attn.flash_attn_qkvpacked_func(q.feats.unsqueeze(0)).squeeze(0)
        elif len(args) == 2:
            kv = args[1]
            kv = kv if isinstance(kv, torch.Tensor) else kv.feats.unsqueeze(0)
            out = flash_attn.flash_attn_kvpacked_func(q.feats.unsqueeze(0), kv).squeeze(0)
        else:
            k, v = args[1:]
            if not isinstance(k, torch.Tensor):
                k, v = k.feats.unsqueeze(0), v.feats.unsqueeze(0)
            out = flash_attn.flash_attn_func(q.feats.unsqueeze(0), k, v).squeeze(0)
        return q.replace(out)

    if len(args) == 1:
        qkv = args[0]
        q_seqlen = _seqlen_of(qkv)
        out = flash_attn.flash_attn_varlen_qkvpacked_func(qkv.feats, _cu_seqlens(q_seqlen, qkv.device), max(q_seqlen))
        return qkv.replace(out)
    if len(args) == 2:
        q, kv = args
        q_seqlen = _seqlen_of(q)
        if isinstance(kv, torch.Tensor):
            batch, length, _, heads, channels = kv.shape
            kv_seqlen = [length] * batch
            kv = kv.reshape(batch * length, 2, heads, channels)
        else:
            kv_seqlen = _seqlen_of(kv)
            kv = kv.feats
        out = flash_attn.flash_attn_varlen_kvpacked_func(
            q.feats,
            kv,
            _cu_seqlens(q_seqlen, q.device),
            _cu_seqlens(kv_seqlen, q.device),
            max(q_seqlen),
            max(kv_seqlen),
        )
        return q.replace(out)
    if len(args) != 3:
        raise RuntimeError("the texture DiT only uses packed QKV for self-attn, or Q/K/V for cross-attn")
    q, k, v = args
    q_seqlen = _seqlen_of(q)
    if isinstance(k, torch.Tensor):
        batch, length, heads, channels = k.shape
        kv_seqlen = [length] * batch
        k = k.reshape(batch * length, heads, channels)
        v = v.reshape(batch * length, heads, v.shape[-1])
    else:
        kv_seqlen = _seqlen_of(k)
        k = k.feats
        v = v.feats
    out = flash_attn.flash_attn_varlen_func(
        q.feats,
        k,
        v,
        _cu_seqlens(q_seqlen, q.device),
        _cu_seqlens(kv_seqlen, q.device),
        max(q_seqlen),
        max(kv_seqlen),
    )
    return q.replace(out)


class SparseMultiHeadRMSNorm(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.scale = dim ** 0.5
        self.gamma = nn.Parameter(torch.ones(heads, dim))

    def forward(self, x):
        x_dtype = x.dtype
        x = x.float()
        if isinstance(x, VarLenTensor):
            x = x.replace(F.normalize(x.feats, dim=-1) * self.gamma * self.scale)
        else:
            x = F.normalize(x, dim=-1) * self.gamma * self.scale
        return x.to(x_dtype)


class SparseRotaryPositionEmbedder(nn.Module):
    def __init__(self, head_dim, dim=3, rope_freq=(1.0, 10000.0)):
        super().__init__()
        if head_dim % 2 != 0:
            raise RuntimeError("head dim must be even")
        self.head_dim = head_dim
        self.dim = dim
        self.rope_freq = rope_freq
        freq_dim = head_dim // 2 // dim
        freqs = torch.arange(freq_dim, dtype=torch.float32) / freq_dim
        self.freqs = rope_freq[0] / (rope_freq[1] ** freqs)

    def _get_phases(self, indices):
        self.freqs = self.freqs.to(indices.device)
        phases = torch.outer(indices, self.freqs)
        return torch.polar(torch.ones_like(phases), phases)

    def _rotary_embedding(self, x, phases):
        x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
        rotated = x_complex * phases.unsqueeze(-2)
        return torch.view_as_real(rotated).reshape(*rotated.shape[:-1], -1).to(x.dtype)

    def forward(self, q, k=None):
        if q.coords.shape[-1] != self.dim + 1:
            raise RuntimeError("the last dimension of RoPE coordinates must be batch + xyz")
        cache_name = f"rope_phase_{self.dim}d_freq{self.rope_freq[0]}-{self.rope_freq[1]}_hd{self.head_dim}"
        phases = q.get_spatial_cache(cache_name)
        if phases is None:
            coords = q.coords[..., 1:]
            phases = self._get_phases(coords.reshape(-1)).reshape(*coords.shape[:-1], -1)
            if phases.shape[-1] < self.head_dim // 2:
                pad = self.head_dim // 2 - phases.shape[-1]
                ones = torch.ones(*phases.shape[:-1], pad, device=phases.device)
                zeros = torch.zeros(*phases.shape[:-1], pad, device=phases.device)
                phases = torch.cat([phases, torch.polar(ones, zeros)], dim=-1)
            q.register_spatial_cache(cache_name, phases)
        q_embed = q.replace(self._rotary_embedding(q.feats, phases))
        if k is None:
            return q_embed
        return q_embed, k.replace(self._rotary_embedding(k.feats, phases))


class SparseMultiHeadAttention(nn.Module):
    def __init__(self, channels, num_heads, ctx_channels=None, type="self", qkv_bias=True, use_rope=False, qk_rms_norm=False):
        super().__init__()
        if channels % num_heads != 0:
            raise RuntimeError("channels must be divisible by num_heads")
        self.channels = channels
        self.head_dim = channels // num_heads
        self.ctx_channels = channels if ctx_channels is None else ctx_channels
        self.num_heads = num_heads
        self._type = type
        self.use_rope = use_rope
        self.qk_rms_norm = qk_rms_norm
        if type == "self":
            self.to_qkv = nn.Linear(channels, channels * 3, bias=qkv_bias)
        elif type == "cross":
            self.to_q = nn.Linear(channels, channels, bias=qkv_bias)
            self.to_kv = nn.Linear(self.ctx_channels, channels * 2, bias=qkv_bias)
        else:
            raise RuntimeError(f"unknown attention type: {type}")
        if qk_rms_norm:
            self.q_rms_norm = SparseMultiHeadRMSNorm(self.head_dim, num_heads)
            self.k_rms_norm = SparseMultiHeadRMSNorm(self.head_dim, num_heads)
        self.to_out = nn.Linear(channels, channels)
        if use_rope:
            self.rope = SparseRotaryPositionEmbedder(self.head_dim)

    @staticmethod
    def _linear(module, x):
        if isinstance(x, VarLenTensor):
            return x.replace(module(x.feats))
        return module(x)

    @staticmethod
    def _reshape_chs(x, shape):
        if isinstance(x, VarLenTensor):
            return x.reshape(*shape)
        return x.reshape(*x.shape[:2], *shape)

    def _fused_pre(self, x, num_fused):
        feats = x.feats.unsqueeze(0) if isinstance(x, VarLenTensor) else x
        feats = feats.reshape(*feats.shape[:2], num_fused, self.num_heads, -1)
        if isinstance(x, VarLenTensor):
            return x.replace(feats.squeeze(0))
        return feats

    @staticmethod
    def _strip_minus_one_padding(context):
        if not isinstance(context, torch.Tensor) or context.dim() != 3:
            return context
        valid = (context != -1).any(dim=-1)
        if bool(valid.all()):
            return context
        chunks = []
        lengths = []
        for index in range(context.shape[0]):
            mask = valid[index]
            if not bool(mask.any()):
                raise ValueError("this cross-attn row is all -1 padding")
            chunks.append(context[index, mask])
            lengths.append(int(mask.sum().item()))
        return VarLenTensor(torch.cat(chunks, dim=0), VarLenTensor.layout_from_seqlen(lengths))

    def forward(self, x, context=None):
        if self._type == "self":
            qkv = self._fused_pre(self._linear(self.to_qkv, x), 3)
            if self.qk_rms_norm or self.use_rope:
                q, k, v = qkv.unbind(dim=-3)
                if self.qk_rms_norm:
                    q = self.q_rms_norm(q)
                    k = self.k_rms_norm(k)
                if self.use_rope:
                    q, k = self.rope(q, k)
                qkv = qkv.replace(torch.stack([q.feats, k.feats, v.feats], dim=1))
            hidden = sparse_scaled_dot_product_attention(qkv)
        else:
            if context is None:
                raise RuntimeError("cross-attention requires an image condition")
            q = self._reshape_chs(self._linear(self.to_q, x), (self.num_heads, -1))
            if isinstance(context, tuple):
                k, v = context
                if self.qk_rms_norm:
                    q = self.q_rms_norm(q)
                hidden = sparse_scaled_dot_product_attention(q, k, v)
            elif self.qk_rms_norm:
                context = self._strip_minus_one_padding(context)
                kv = self._fused_pre(self._linear(self.to_kv, context), 2)
                q = self.q_rms_norm(q)
                k, v = kv.unbind(dim=-3)
                k = self.k_rms_norm(k)
                hidden = sparse_scaled_dot_product_attention(q, k, v)
            else:
                context = self._strip_minus_one_padding(context)
                kv = self._fused_pre(self._linear(self.to_kv, context), 2)
                hidden = sparse_scaled_dot_product_attention(q, kv)
        hidden = self._reshape_chs(hidden, (-1,))
        return self._linear(self.to_out, hidden)


class SparseFeedForwardNet(nn.Module):
    def __init__(self, channels, mlp_ratio):
        super().__init__()
        hidden = int(channels * mlp_ratio)
        self.mlp = nn.Sequential(
            SparseLinear(channels, hidden),
            SparseGELU(approximate="tanh"),
            SparseLinear(hidden, channels),
        )

    def forward(self, x):
        return self.mlp(x)


class ModulatedSparseTransformerCrossBlock(nn.Module):
    def __init__(self, channels, ctx_channels, num_heads, mlp_ratio, use_rope, qk_rms_norm, qk_rms_norm_cross):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels, elementwise_affine=False, eps=1e-6)
        self.norm2 = nn.LayerNorm(channels, elementwise_affine=True, eps=1e-6)
        self.norm3 = nn.LayerNorm(channels, elementwise_affine=False, eps=1e-6)
        self.self_attn = SparseMultiHeadAttention(
            channels,
            num_heads=num_heads,
            type="self",
            use_rope=use_rope,
            qk_rms_norm=qk_rms_norm,
        )
        self.cross_attn = SparseMultiHeadAttention(
            channels,
            ctx_channels=ctx_channels,
            num_heads=num_heads,
            type="cross",
            qk_rms_norm=qk_rms_norm_cross,
        )
        self.mlp = SparseFeedForwardNet(channels, mlp_ratio)
        self.modulation = nn.Parameter(torch.empty(6 * channels))

    def forward(self, x, mod, context):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (self.modulation + mod).chunk(6, dim=1)
        hidden = x.replace(self.norm1(x.feats))
        hidden = hidden * (1 + scale_msa) + shift_msa
        hidden = self.self_attn(hidden)
        x = x + hidden * gate_msa
        hidden = x.replace(self.norm2(x.feats))
        hidden = self.cross_attn(hidden, context)
        x = x + hidden
        hidden = x.replace(self.norm3(x.feats))
        hidden = hidden * (1 + scale_mlp) + shift_mlp
        hidden = self.mlp(hidden)
        return x + hidden * gate_mlp


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256, t_scale=1000.0):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size
        self.t_scale = t_scale

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(-np.log(max_period) * torch.arange(start=0, end=half) / half).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t = t * self.t_scale
        if float(t.max()) > 1000.0:
            raise RuntimeError(f"t is outside [0, 1]; the scaled value is {float(t.max())}")
        freq = self.timestep_embedding(t, self.frequency_embedding_size).to(dtype=self.mlp[0].weight.dtype)
        return self.mlp(freq)


class SLatFlowModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if cfg.get("use_lrca") or cfg.get("pe_mode") != "rope" or not cfg.get("share_mod") or cfg.get("use_checkpoint"):
            raise RuntimeError("this inference implementation only supports a DiT with RoPE, share_mod, and LRCA and checkpoint disabled")
        self.resolution = int(cfg["resolution"])
        self.in_channels = int(cfg["in_channels"])
        self.out_channels = int(cfg["out_channels"])
        self.force_dtype = {
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
            "float32": torch.float32,
            "fp32": torch.float32,
        }[cfg["dtype"]]
        self.share_mod = True
        model_channels = int(cfg["model_channels"])
        self.t_embedder = TimestepEmbedder(model_channels)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(model_channels, 6 * model_channels, bias=True))
        self.input_layer = SparseLinear(self.in_channels, model_channels)
        self.blocks = nn.ModuleList(
            [
                ModulatedSparseTransformerCrossBlock(
                    model_channels,
                    int(cfg["cond_channels"]),
                    num_heads=int(cfg["num_heads"]),
                    mlp_ratio=float(cfg["mlp_ratio"]),
                    use_rope=True,
                    qk_rms_norm=bool(cfg["qk_rms_norm"]),
                    qk_rms_norm_cross=bool(cfg["qk_rms_norm_cross"]),
                )
                for _ in range(int(cfg["num_blocks"]))
            ]
        )
        self.out_layer = SparseLinear(model_channels, self.out_channels)

    def forward(self, x, t, cond, concat_cond=None):
        if concat_cond is not None:
            x = sparse_cat([x, concat_cond], dim=-1)
        hidden = self.input_layer(x)
        time_embed = self.adaLN_modulation(self.t_embedder(t))
        if (hasattr(self, "_dense_block") and isinstance(cond, list)
                and isinstance(cond[0][0], torch.Tensor) and x.shape[0] == 1):
            hidden = forward_dense(self, hidden, time_embed, cond)
        else:
            for index, block in enumerate(self.blocks):
                hidden = block(hidden, time_embed, cond[index] if isinstance(cond, list) else cond)
        hidden = hidden.replace(F.layer_norm(hidden.feats, hidden.feats.shape[-1:]))
        return self.out_layer(hidden)

    def prepare_condition(self, cond):
        """Image K/V is invariant across all twelve Euler steps, including K RMSNorm."""
        cond = SparseMultiHeadAttention._strip_minus_one_padding(cond)
        prepared = []
        for block in self.blocks:
            attn = block.cross_attn
            kv = attn._fused_pre(attn._linear(attn.to_kv, cond), 2)
            k, v = kv.unbind(dim=-3)
            if attn.qk_rms_norm:
                k = attn.k_rms_norm(k)
            prepared.append((k, v))
        return prepared


class SparseResBlockS2C3d(nn.Module):
    def __init__(self, channels, out_channels):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels, elementwise_affine=True, eps=1e-6)
        self.norm2 = nn.LayerNorm(out_channels, elementwise_affine=False, eps=1e-6)
        self.conv1 = SparseConv3d(channels, out_channels // 8, 3)
        self.conv2 = SparseConv3d(out_channels, out_channels, 3)
        self.updown = SparseSpatial2Channel(2)
        self.skip_connection = lambda x: x.replace(
            x.feats.reshape(x.feats.shape[0], out_channels, channels * 8 // out_channels).mean(dim=-1)
        )

    def forward(self, x):
        hidden = x.replace(F.silu(self.norm1(x.feats)))
        hidden = self.updown(self.conv1(hidden))
        x = self.updown(x)
        hidden = hidden.replace(F.silu(self.norm2(hidden.feats)))
        return self.conv2(hidden) + self.skip_connection(x)


class SparseResBlockC2S3d(nn.Module):
    def __init__(self, channels, out_channels):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels, elementwise_affine=True, eps=1e-6)
        self.norm2 = nn.LayerNorm(out_channels, elementwise_affine=False, eps=1e-6)
        self.conv1 = SparseConv3d(channels, out_channels * 8, 3)
        self.conv2 = SparseConv3d(out_channels, out_channels, 3)
        self.updown = SparseChannel2Spatial(2)
        self.skip_connection = lambda x: x.replace(x.feats.repeat_interleave(out_channels // (channels // 8), dim=1))

    def forward(self, x, subdiv=None):
        hidden = x.replace(F.silu(self.norm1(x.feats)))
        hidden = self.conv1(hidden)
        subdiv_binarized = None if subdiv is None else subdiv.replace(subdiv.feats > 0)
        hidden = self.updown(hidden, subdiv_binarized)
        x = self.updown(x, subdiv_binarized)
        if hidden.coords.shape[0] == 0:
            return hidden
        hidden = hidden.replace(F.silu(self.norm2(hidden.feats)))
        return self.conv2(hidden) + self.skip_connection(x)


class SparseConvNeXtBlock3d(nn.Module):
    def __init__(self, channels, mlp_ratio=4.0):
        super().__init__()
        hidden = int(channels * mlp_ratio)
        self.norm = nn.LayerNorm(channels, elementwise_affine=True, eps=1e-6)
        self.conv = SparseConv3d(channels, channels, 3)
        self.mlp = nn.Sequential(nn.Linear(channels, hidden), nn.SiLU(), nn.Linear(hidden, channels))

    def forward(self, x):
        hidden = self.conv(x)
        hidden = hidden.replace(self.mlp(self.norm(hidden.feats)))
        return hidden + x


def _append_stage(blocks, channels, out_channels, count, same_block, change_block):
    stage = nn.ModuleList([same_block(channels) for _ in range(count)])
    if change_block is not None:
        stage.append(change_block(channels, out_channels))
    blocks.append(stage)


class ShapeVaeEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if cfg["encoder_in_type"] != "unsigned_intersected":
            raise RuntimeError(f"only unsigned_intersected is supported, got {cfg['encoder_in_type']}")
        channels = [int(item) for item in cfg["encoder_model_channels"]]
        counts = [int(item) for item in cfg["encoder_num_blocks"]]
        self.input_layer = SparseLinear(int(cfg["encoder_in_channels"]), channels[0])
        self.to_latent = SparseLinear(channels[-1], 2 * int(cfg["encoder_latent_channels"]))
        self.blocks = nn.ModuleList()
        for index, count in enumerate(counts):
            _append_stage(
                self.blocks,
                channels[index],
                None if index == len(counts) - 1 else channels[index + 1],
                count,
                SparseConvNeXtBlock3d,
                None if index == len(counts) - 1 else SparseResBlockS2C3d,
            )

    def forward(self, vertices, intersected, sample_posterior=False, only_z=False):
        occupied = intersected.feats.to(dtype=vertices.feats.dtype)
        x = vertices.replace(torch.cat([vertices.feats - 0.5, occupied - 0.5], dim=1))
        hidden = self.input_layer(x)
        for stage in self.blocks:
            for block in stage:
                hidden = block(hidden)
        hidden = hidden.replace(F.layer_norm(hidden.feats, hidden.feats.shape[-1:]))
        hidden = self.to_latent(hidden)
        mean, logvar = hidden.feats.chunk(2, dim=-1)
        if sample_posterior:
            std = torch.exp(0.5 * logvar)
            z = mean + std * torch.randn_like(std)
        else:
            z = mean
        z = hidden.replace(z)
        if only_z:
            return z
        return z, mean, logvar


class PBRVaeDecoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        channels = [int(item) for item in cfg["decoder_model_channels"]]
        counts = [int(item) for item in cfg["decoder_num_blocks"]]
        self.resolution = int(cfg["decoder_resolution"])
        self.out_channels = int(cfg["decoder_out_channels"])
        self.from_latent = SparseLinear(int(cfg["decoder_latent_channels"]), channels[0])
        self.output_layer = SparseLinear(channels[-1], self.out_channels)
        self.blocks = nn.ModuleList()
        for index, count in enumerate(counts):
            _append_stage(
                self.blocks,
                channels[index],
                None if index == len(counts) - 1 else channels[index + 1],
                count,
                SparseConvNeXtBlock3d,
                None if index == len(counts) - 1 else SparseResBlockC2S3d,
            )

    def _forward(self, x):
        if x.coords.shape[0] == 0:
            return x, None, None
        hidden = self.from_latent(x)
        for index, stage in enumerate(self.blocks):
            for block_index, block in enumerate(stage):
                if index < len(self.blocks) - 1 and block_index == len(stage) - 1:
                    hidden = block(hidden, subdiv=None)
                else:
                    hidden = block(hidden)
                if hidden.coords.shape[0] == 0:
                    return hidden, None, None
        hidden = hidden.replace(F.layer_norm(hidden.feats, hidden.feats.shape[-1:]))
        return self.output_layer(hidden), None, None

    def _iter_latent_chunks(self, x, num_chunks, padding):
        upsample_ratio = 2 ** (len(self.blocks) - 1)
        sub_resolution = self.resolution // upsample_ratio // num_chunks
        if sub_resolution % padding != 0:
            raise RuntimeError("sub_resolution must be divisible by padding")
        chunk_extent = self.resolution // num_chunks
        for i in range(num_chunks):
            for j in range(num_chunks):
                for k in range(num_chunks):
                    start_x = max(0, i * sub_resolution - padding)
                    end_x = min((i + 1) * sub_resolution + padding, self.resolution)
                    start_y = max(0, j * sub_resolution - padding)
                    end_y = min((j + 1) * sub_resolution + padding, self.resolution)
                    start_z = max(0, k * sub_resolution - padding)
                    end_z = min((k + 1) * sub_resolution + padding, self.resolution)
                    mask = torch.logical_and(
                        torch.logical_and(
                            torch.logical_and(x.coords[:, 1] >= start_x, x.coords[:, 1] < end_x),
                            torch.logical_and(x.coords[:, 2] >= start_y, x.coords[:, 2] < end_y),
                        ),
                        torch.logical_and(x.coords[:, 3] >= start_z, x.coords[:, 3] < end_z),
                    )
                    if int(mask.sum()) == 0:
                        continue
                    coords = x.coords[mask].clone()
                    coords[:, 1:] = coords[:, 1:] - torch.tensor([start_x, start_y, start_z], device=coords.device).view(1, 3)
                    chunk = SparseTensor(x.feats[mask], coords, torch.Size([1, x.feats.shape[-1]]))
                    chunk._parent_mask = mask
                    clip_end_x = self.resolution if i + 1 == num_chunks else (i + 1) * chunk_extent
                    clip_end_y = self.resolution if j + 1 == num_chunks else (j + 1) * chunk_extent
                    clip_end_z = self.resolution if k + 1 == num_chunks else (k + 1) * chunk_extent
                    chunk.bounds = {
                        "original": (
                            i * sub_resolution * upsample_ratio,
                            (i + 1) * sub_resolution * upsample_ratio,
                            j * sub_resolution * upsample_ratio,
                            (j + 1) * sub_resolution * upsample_ratio,
                            k * sub_resolution * upsample_ratio,
                            (k + 1) * sub_resolution * upsample_ratio,
                        ),
                        "clip": (
                            i * chunk_extent,
                            clip_end_x,
                            j * chunk_extent,
                            clip_end_y,
                            k * chunk_extent,
                            clip_end_z,
                        ),
                        "offsets": (start_x * upsample_ratio, start_y * upsample_ratio, start_z * upsample_ratio),
                    }
                    yield chunk

    def _mask_matching_coords(self, full_xyz, subset_xyz):
        stride = int(self.resolution)

        def pack(coords):
            coords = coords.long()
            return (coords[:, 0] * stride + coords[:, 1]) * stride + coords[:, 2]

        return torch.isin(pack(full_xyz), pack(subset_xyz))

    def _slice_channel2spatial_cache(self, x, mask, origin):
        cache = getattr(x, "_spatial_cache", None)
        if not cache:
            return None
        parent_keep = mask
        shift = torch.tensor(origin, device=mask.device, dtype=torch.int64)
        scale = x._scale
        factor = 2
        sliced = {}
        found = False
        for _ in range(len(self.blocks) - 1):
            entry = cache.get(str(scale), {}).get(f"channel2spatial_{factor}")
            if entry is None:
                break
            fine_coords, idx, subidx = entry
            child_keep = parent_keep[idx.long()]
            new_fine = fine_coords[child_keep].clone()
            if new_fine.shape[0] == 0:
                break
            inverse = parent_keep.to(torch.long).cumsum(0) - 1
            new_idx = inverse[idx.long()[child_keep]]
            shift = shift * factor
            new_fine[:, 1:] = new_fine[:, 1:] - shift.to(dtype=new_fine.dtype, device=new_fine.device).view(1, 3)
            sliced.setdefault(str(scale), {})[f"channel2spatial_{factor}"] = (
                new_fine,
                new_idx.to(dtype=idx.dtype),
                subidx[child_keep].clone(),
            )
            parent_keep = child_keep
            scale = tuple(item / factor for item in scale)
            found = True
        return sliced if found else None

    def _iter_cached_chunks(self, x, num_chunks, padding):
        upsample_ratio = 2 ** (len(self.blocks) - 1)
        for chunk in self._iter_latent_chunks(x, num_chunks, padding):
            start = tuple(int(value) // upsample_ratio for value in chunk.bounds["offsets"])
            mask = chunk._parent_mask
            sliced = self._slice_channel2spatial_cache(x, mask, start)
            if sliced is not None:
                chunk._scale = x._scale
                chunk._spatial_cache = sliced
            yield chunk

    def _crop_decoded(self, decoded, bounds):
        orig = bounds["original"]
        coords = decoded.coords
        keep = torch.logical_and(
            torch.logical_and(
                torch.logical_and(coords[:, 1] >= orig[0], coords[:, 1] < orig[1]),
                torch.logical_and(coords[:, 2] >= orig[2], coords[:, 2] < orig[3]),
            ),
            torch.logical_and(coords[:, 3] >= orig[4], coords[:, 3] < orig[5]),
        )
        if not bool(keep.any()):
            return None
        return SparseTensor(decoded.feats[keep], coords[keep])

    def forward_by_chunks(self, x, num_chunks, padding):
        if x.shape[0] != 1:
            raise RuntimeError("chunked decoding only supports batch=1")
        coords_out = []
        feats_out = []
        for chunk in self._iter_cached_chunks(x, num_chunks, padding):
            if chunk.coords.shape[0] == 0:
                continue
            decoded, _, _ = self._forward(chunk)
            if decoded.coords.shape[0] == 0:
                continue
            coords = decoded.coords.clone()
            coords[:, 1:] = coords[:, 1:] + torch.tensor(chunk.bounds["offsets"], device=coords.device).view(1, 3)
            cropped = self._crop_decoded(SparseTensor(decoded.feats, coords), chunk.bounds)
            if cropped is None:
                continue
            coords_out.append(cropped.coords)
            feats_out.append(cropped.feats)
        if not coords_out:
            empty_coords = torch.zeros((0, 4), dtype=x.coords.dtype, device=x.coords.device)
            empty_feats = torch.zeros((0, x.feats.shape[-1]), dtype=x.feats.dtype, device=x.feats.device)
            return SparseTensor(empty_feats, empty_coords), None, None
        return SparseTensor(torch.cat(feats_out), torch.cat(coords_out)), None, None

    def forward(self, x, num_chunks=-1, padding=-1):
        if num_chunks > 0 and padding > 0:
            print(
                f"decoding {x.coords.shape[0]} tokens in resolution {self.resolution} "
                f"by chunks with {num_chunks} chunks and padding {padding}"
            )
            decoded = self.forward_by_chunks(x, num_chunks, padding)
            if os.environ.get("TEXTURE_RELEASE_CACHE", "0") == "1":
                torch.cuda.empty_cache()
            return decoded
        return self._forward(x)


class ShapeLatentEncoder(nn.Module):
    def __init__(self, encoder, mean, std):
        super().__init__()
        self.encoder = encoder
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32))

    def encode(self, vertices, intersected, sample_posterior=False, only_z=False):
        return self.encoder(vertices, intersected, sample_posterior=sample_posterior, only_z=only_z)

    def normalize(self, x):
        std = self.std.to(dtype=x.dtype)[None]
        mean = self.mean.to(dtype=x.dtype)[None]
        return (x - mean) / std


class PBRLatentDecoder(nn.Module):
    def __init__(self, decoder, mean, std):
        super().__init__()
        self.decoder = decoder
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32))

    def decode(self, x, num_chunks=-1, padding=-1):
        return self.decoder(x, num_chunks=num_chunks, padding=padding)

    def denormalize(self, x):
        std = self.std.to(dtype=x.dtype)[None]
        mean = self.mean.to(dtype=x.dtype)[None]
        return x * std + mean


def _dinov3_layers(model):
    if int(transformers.__version__.split(".")[0]) < 5:
        return model.layer
    return model.model.layer


def _build_processor(config):
    name = config["image_processor_type"]
    processor_cls = getattr(transformers, name, None)
    if processor_cls is None:
        processor_cls = getattr(transformers, name + "Fast", None)
    if processor_cls is None:
        raise AttributeError(f"transformers has no image processor named {name}")
    return processor_cls.from_dict(config)


# DINOv3 reference-image conditioning:
# https://github.com/facebookresearch/dinov3
# The backbone implementation is imported from Transformers. Separately supplied
# DINOv3 materials retain the DINOv3 License, reproduced in THIRD_PARTY_LICENSES.md.
class Dinov3ImageEncoder(nn.Module):
    def __init__(self, dino_model, processor, image_size):
        super().__init__()
        self.dino_model = dino_model
        self.processor = processor
        self.image_size = int(image_size)
        self.dino_model.eval()

    def reset_image_size(self, image_size):
        self.image_size = int(image_size)

    @torch.inference_mode()
    def encode_image(self, images):
        pixel_values = self.processor.preprocess(
            images,
            return_tensors="pt",
            do_convert_rgb=True,
            do_rescale=True,
            do_resize=True,
            size=self.image_size,
            crop_size=self.image_size,
        ).pixel_values
        pixel_values = pixel_values.to(self.dino_model.embeddings.patch_embeddings.weight)
        hidden = self.dino_model.embeddings(pixel_values, bool_masked_pos=None)
        position = self.dino_model.rope_embeddings(pixel_values)
        for layer in _dinov3_layers(self.dino_model):
            hidden = layer(hidden, position_embeddings=position)
        return F.layer_norm(hidden, hidden.shape[-1:])


# External BiRefNet architecture:
# Copyright (c) 2024 ZhengPeng. MIT License.
# https://github.com/ZhengPeng7/BiRefNet
# This adapter loads architecture files from the checkpoint directory. The
# architecture's MIT text is in THIRD_PARTY_LICENSES.md. The supplied pretrained
# weights are BRIA RMBG-2.0 (https://huggingface.co/briaai/RMBG-2.0), which BRIA
# distributes under CC BY-NC 4.0 for non-commercial use. Commercial use requires
# a separate BRIA agreement. The checkpoint includes the applicable license texts.
class RMBG2(nn.Module):
    """BRIA RMBG-2.0 on BiRefNet. Texture preprocessing calls this only when the image has no usable alpha."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.size = 1024
        self.register_buffer("imagenet_mean", torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1))
        self.register_buffer("imagenet_std", torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1))

    @classmethod
    def from_pretrained(cls, model_dir):
        orig_init = PreTrainedModel.__init__

        def _init_with_tied_keys(self, *args, **kwargs):
            orig_init(self, *args, **kwargs)
            if not hasattr(self, "all_tied_weights_keys"):
                self.all_tied_weights_keys = {}

        PreTrainedModel.__init__ = _init_with_tied_keys
        disable_progress_bar()
        try:
            backbone = transformers.AutoModelForImageSegmentation.from_pretrained(model_dir, trust_remote_code=True)
        finally:
            PreTrainedModel.__init__ = orig_init
        if not hasattr(backbone, "all_tied_weights_keys"):
            backbone.all_tied_weights_keys = {}
        backbone.eval()
        return cls(backbone)

    @staticmethod
    def to_tensor(image, device):
        if isinstance(image, str):
            image = PIL.Image.open(image)
        image = image.convert("RGBA")
        tensor = torch.from_numpy(np.array(image, copy=True))
        tensor = tensor.to(device=device, dtype=torch.float32).div_(255.0)
        return tensor.permute(2, 0, 1).unsqueeze(0).contiguous()

    @staticmethod
    def to_pil(rgba):
        array = (rgba[0].permute(1, 2, 0).clamp(0, 1) * 255.0).round().to(torch.uint8).cpu().numpy()
        return PIL.Image.fromarray(array, mode="RGBA")

    @torch.inference_mode()
    def forward(self, rgba):
        rgb = rgba[:, :3].float().clamp(0, 1)
        _, _, height, width = rgb.shape
        x = F.interpolate(rgb, size=(self.size, self.size), mode="bilinear", align_corners=False).clone()
        x = (x - self.imagenet_mean) / self.imagenet_std
        pred = self.backbone(x.to(dtype=next(self.backbone.parameters()).dtype))[-1].float().sigmoid()
        alpha = F.interpolate(pred, size=(height, width), mode="bilinear", align_corners=False).clamp(0, 1)
        return torch.cat([rgb, alpha], 1).contiguous()


def _resize_keep_alpha(image, scale):
    width = max(1, int(image.width * scale))
    height = max(1, int(image.height * scale))
    if image.mode == "RGBA":
        rgb = image.convert("RGB").resize((width, height), PIL.Image.Resampling.LANCZOS)
        alpha = image.getchannel("A").resize((width, height), PIL.Image.Resampling.LANCZOS)
        rgb.putalpha(alpha)
        return rgb
    return image.resize((width, height), PIL.Image.Resampling.LANCZOS)


def _pixal3d_crop(image, background_color, foreground_ratio):
    """Texture crop: box by alpha and composite the foreground onto black."""
    if image.mode != "RGBA":
        image = image.convert("RGBA")
    array = np.array(image)
    alpha = array[:, :, 3]
    foreground = np.argwhere(alpha > 0.8 * 255)
    if foreground.size == 0:
        raise ValueError("no foreground in the image")
    bbox = (
        np.min(foreground[:, 1]),
        np.min(foreground[:, 0]),
        np.max(foreground[:, 1]),
        np.max(foreground[:, 0]),
    )
    center = ((bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2)
    size = int(max(bbox[2] - bbox[0], bbox[3] - bbox[1]) / foreground_ratio)
    crop_box = (
        center[0] - size // 2,
        center[1] - size // 2,
        center[0] + size // 2,
        center[1] + size // 2,
    )
    cropped = np.array(image.crop(crop_box)).astype(np.float32) / 255.0
    rgb = cropped[:, :, :3]
    alpha = cropped[:, :, 3:4]
    background = np.array(background_color, dtype=np.float32) / 255.0
    rgb = rgb * alpha + background * (1.0 - alpha)
    rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    alpha = (np.clip(alpha[:, :, 0], 0, 1) * 255).astype(np.uint8)
    return PIL.Image.fromarray(np.concatenate([rgb, alpha[:, :, None]], axis=2), mode="RGBA")



_BLENDER_UV_SERVE = r'''
_ARRAY_IMPORT = """
import numpy as np
vertices = request['vertices'][:, [0,2,1]].copy()
vertices[:,1] *= -1
me = bpy.data.meshes.new('InputMesh')
me.vertices.add(len(vertices))
me.vertices.foreach_set('co', vertices.ravel())
faces = request['faces']
me.loops.add(faces.size)
me.loops.foreach_set('vertex_index', faces.ravel())
me.polygons.add(len(faces))
me.polygons.foreach_set('loop_start', np.arange(len(faces),dtype=np.int32)*3)
me.polygons.foreach_set('loop_total', np.full(len(faces),3,dtype=np.int32))
me.polygons.foreach_set('use_smooth', np.ones(len(faces),dtype=bool))
me.update()
obj = bpy.data.objects.new('InputMesh',me)
bpy.context.collection.objects.link(obj)
"""
_ARRAY_EXPORT = """
import numpy as np
me = obj.data
positions = np.empty((len(me.vertices),3),dtype=np.float32)
me.vertices.foreach_get('co',positions.ravel())
positions = positions[:,[0,2,1]].copy()
positions[:,2] *= -1
indices = np.empty(len(me.loops),dtype=np.int32)
me.loops.foreach_get('vertex_index',indices)
uv = np.empty((len(me.loops),2),dtype=np.float32)
me.uv_layers.active.data.foreach_get('uv',uv.ravel())
# Shared vertex/UV pairs preserve geometric connectivity across chart interiors.
# The final pipeline recalculates normals from the prepared surface.
key = np.empty(len(indices),dtype=[('vertex','i4'),('uv','f4',2)])
key['vertex']=indices; key['uv']=uv
_, first, inverse = np.unique(key,return_index=True,return_inverse=True)
array_result = dict(vertices=positions[indices[first]],
                    faces=inverse.reshape(-1,3).astype(np.int32),uv=uv[first])
"""


def _serve(address):
    import bpy
    import ctypes
    import json
    import os
    import signal
    import traceback
    from multiprocessing.connection import Client
    parent = os.getppid()
    libc = ctypes.CDLL(None, use_errno=True)
    libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
    libc.prctl.restype = ctypes.c_int
    if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), 'prctl PR_SET_PDEATHSIG')
    if os.getppid() != parent:
        os.kill(os.getpid(), signal.SIGKILL)
    conn = Client(address, family='AF_UNIX')
    while True:
        try: request = conn.recv()
        except EOFError: break
        try:
            expr = request['expression'].replace('__INPUT_PATH__', json.dumps(request['src']))
            expr = expr.replace('__OUTPUT_PATH__', json.dumps(request['dst']))
            expr = expr.replace('sys.exit(0)', '')
            namespace = {}
            if 'vertices' in request:
                namespace['request'] = request
                expr = expr.replace('bpy.ops.import_scene.gltf(filepath=input_path)', _ARRAY_IMPORT)
                expr = expr[:expr.index("if not obj.data.materials:")] + _ARRAY_EXPORT
            exec(compile(expr, '<uv-unwrap>', 'exec'), namespace)
            # Discard orphaned geometry/materials, rather than accumulating it.
            for collection in (bpy.data.meshes, bpy.data.materials, bpy.data.images):
                for item in list(collection):
                    if item.users == 0: collection.remove(item)
            conn.send(namespace.get('array_result', {'ok': True}))
        except BaseException:
            conn.send({'error': traceback.format_exc()})
    conn.close()

import sys
_serve(sys.argv[sys.argv.index('--') + 1])
'''

_uv_workers = {}
_uv_workers_lock = threading.Lock()
_parent_signals_installed = False
_previous_signals = {}


class _BlenderWorkerExited(Exception):
    """The resident Blender process has exited."""


def _close_uv_workers():
    for worker in list(_uv_workers.values()):
        worker.close()


def _on_parent_signal(signum, frame):
    _close_uv_workers()
    previous = _previous_signals.get(signum, signal.SIG_DFL)
    if callable(previous) and previous is not _on_parent_signal:
        previous(signum, frame)
        return
    signal.signal(signum, signal.SIG_DFL)
    os.kill(os.getpid(), signum)


def _install_parent_signals():
    global _parent_signals_installed
    if _parent_signals_installed or threading.current_thread() is not threading.main_thread():
        return
    for sig in (signal.SIGTERM, signal.SIGINT):
        previous = signal.getsignal(sig)
        if previous is signal.SIG_IGN:
            continue
        _previous_signals[sig] = previous
        signal.signal(sig, _on_parent_signal)
    _parent_signals_installed = True


class BlenderUVWorker:
    """Resident Blender process. The serve loop runs inside Blender via --python-expr."""

    def __init__(self, executable):
        _install_parent_signals()
        self.lock = threading.Lock()
        self.directory = tempfile.mkdtemp(prefix="texture_uv_")
        address = os.path.join(self.directory, "worker.sock")
        self.listener = Listener(address, family="AF_UNIX")
        self.listener._listener._socket.settimeout(120)
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = ""
        self.log = open(os.path.join(self.directory, "blender.log"), "w+")
        self.process = subprocess.Popen(
            [executable, "--background", "--factory-startup", "--python-expr", _BLENDER_UV_SERVE, "--", address],
            env=env, stdin=subprocess.DEVNULL, stdout=self.log, stderr=subprocess.STDOUT,
        )
        try:
            self.connection = self.listener.accept()
        except Exception:
            self.close()
            raise
        finally:
            self.listener.close()
        atexit.register(self.close)

    def _exited(self):
        return self.process is None or self.process.poll() is not None

    def _request(self, request):
        with self.lock:
            if self._exited():
                self.close()
                raise _BlenderWorkerExited()
            try:
                self.connection.send(request)
                if not self.connection.poll(180):
                    self.close()
                    raise TimeoutError("Blender UV request exceeded 180 seconds")
                result = self.connection.recv()
            except _BlenderWorkerExited:
                raise
            except TimeoutError:
                raise
            except (EOFError, ConnectionError):
                self.close()
                raise _BlenderWorkerExited() from None
            if result.get("error"):
                raise RuntimeError(result["error"])
            return result

    def run_glb(self, expression, src, dst):
        return self._request(dict(expression=expression, src=src, dst=dst))

    def run_mesh(self, expression, mesh):
        result = self._request(dict(
            expression=expression, src="", dst="",
            vertices=np.asarray(mesh.vertices, dtype=np.float32),
            faces=np.asarray(mesh.faces, dtype=np.int32),
        ))
        return trimesh.Trimesh(
            vertices=result["vertices"], faces=result["faces"],
            visual=trimesh.visual.TextureVisuals(uv=result["uv"]), process=False,
        )

    def close(self):
        if getattr(self, "process", None) is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            self.process = None
        if getattr(self, "connection", None) is not None:
            self.connection.close()
            self.connection = None
        if getattr(self, "log", None) is not None:
            self.log.close()
            self.log = None
        shutil.rmtree(self.directory, ignore_errors=True)


def get_worker(executable):
    executable = os.path.abspath(executable)
    with _uv_workers_lock:
        worker = _uv_workers.get(executable)
        if worker is not None and worker._exited():
            worker.close()
            worker = None
        if worker is None:
            worker = _uv_workers[executable] = BlenderUVWorker(executable)
        return worker


def _call_worker(executable, method, *args):
    for attempt in range(2):
        try:
            return getattr(get_worker(executable), method)(*args)
        except _BlenderWorkerExited:
            if attempt == 1:
                raise RuntimeError("Blender UV process exited") from None


def uv_unwrap_blender(blender_path: str, input_glb_path: str, output_glb_path: str, _mesh=None):
    blender_path = os.path.abspath(os.path.normpath(blender_path))
    input_glb_path = os.path.abspath(os.path.normpath(input_glb_path))
    output_glb_path = os.path.abspath(os.path.normpath(output_glb_path))
    expr = """
import bpy
import bmesh
import math
import os
import sys
from mathutils import Vector

BLENDER_VERSION_LESS_THAN_5_0 = bpy.app.version < (5, 0, 0)
RESOLUTION = 4096
input_path = __INPUT_PATH__
output_path = __OUTPUT_PATH__

def get_selected_overlap_uv_faces():
    if bpy.context.mode != 'EDIT_MESH':
        return None
    obj = bpy.context.active_object
    if not obj or obj.type != 'MESH':
        return None
    bpy.ops.object.mode_set(mode='EDIT')
    me = obj.data
    bm = bmesh.from_edit_mesh(me)
    bm.faces.ensure_lookup_table()
    if not me.uv_layers:
        return None
    uv_layer = bm.loops.layers.uv.active
    if not uv_layer:
        return None
    overlapping_faces = []
    for face in bm.faces:
        if BLENDER_VERSION_LESS_THAN_5_0:
            uv_selected = any(loop[uv_layer].select for loop in face.loops)
        else:
            uv_selected = face.uv_select or any(
                loop.uv_select_vert or loop.uv_select_edge for loop in face.loops)
        if uv_selected:
            # Repair only needs indices; bounds/centers were never consumed.
            overlapping_faces.append({'face_index': face.index})
    return overlapping_faces

def get_overlap_groups_from_selection():
    if bpy.context.mode != 'EDIT_MESH':
        bpy.ops.object.mode_set(mode='EDIT')
    original_sync = bpy.context.tool_settings.use_uv_select_sync
    bpy.context.tool_settings.use_uv_select_sync = False
    try:
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.uv.select_all(action='SELECT')
        bpy.ops.uv.select_overlap()
        overlapping_faces = get_selected_overlap_uv_faces()
    finally:
        bpy.context.tool_settings.use_uv_select_sync = original_sync
    if not overlapping_faces:
        return []
    return [{
        'group_id': 0,
        'face_count': len(overlapping_faces),
        'faces': overlapping_faces,
    }]

def verify_uv_overlap_count():
    try:
        if bpy.context.mode != 'EDIT_MESH':
            bpy.ops.object.mode_set(mode='EDIT')
        original_sync = bpy.context.tool_settings.use_uv_select_sync
        bpy.context.tool_settings.use_uv_select_sync = False
        try:
            bpy.ops.mesh.select_all(action='SELECT')
            bpy.ops.uv.select_all(action='SELECT')
            bpy.ops.uv.select_overlap()
            overlapping_faces = get_selected_overlap_uv_faces()
        finally:
            bpy.context.tool_settings.use_uv_select_sync = original_sync
        return len(overlapping_faces) if overlapping_faces else 0
    except Exception as e:
        print(f"failed to count overlapping UVs: {e}")
        return -1

def mark_seam_for_overlapping_faces(bm, overlap_data, me):
    processed_faces = set()
    all_faces_to_process = []
    for group in overlap_data['overlap_groups']:
        for face_info in group['faces']:
            face_index = face_info['face_index']
            if face_index not in processed_faces and face_index < len(bm.faces):
                face = bm.faces[face_index]
                if not face.hide and face.is_valid:
                    all_faces_to_process.append(face)
                    processed_faces.add(face_index)
    if not all_faces_to_process:
        return 0
    try:
        bpy.ops.mesh.select_all(action='DESELECT')
        for face in all_faces_to_process:
            face.select = True
        bmesh.update_edit_mesh(me)
        bpy.ops.mesh.mark_seam(clear=False)
        return len(all_faces_to_process)
    except Exception as e:
        print(f"failed to mark seams: {e}")
        return 0

def mark_seams_for_overlapping_uvs(overlap_data, obj):
    if not overlap_data or 'overlap_groups' not in overlap_data or not overlap_data['overlap_groups']:
        return {'success': False, 'marked_count': 0}
    try:
        if bpy.context.mode != 'EDIT_MESH':
            bpy.ops.object.mode_set(mode='EDIT')
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        me = obj.data
        bm = bmesh.from_edit_mesh(me)
        bm.faces.ensure_lookup_table()
        if not me.uv_layers:
            return {'success': False, 'marked_count': 0}
        marked_count = mark_seam_for_overlapping_faces(bm, overlap_data, me)
        bmesh.update_edit_mesh(me)
        return {'success': True, 'marked_count': marked_count}
    except Exception as e:
        print(f"failed while marking seams: {e}")
        return {'success': False, 'marked_count': 0}
    finally:
        if 'bm' in locals():
            bm.free()

def re_unwrap_with_seams(obj):
    try:
        if bpy.context.mode != 'EDIT_MESH':
            bpy.ops.object.mode_set(mode='EDIT')
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.uv.smart_project(
            margin_method='ADD',
            island_margin=4.0 / float(RESOLUTION),
            angle_limit=math.radians(50),
            scale_to_bounds=True,
        )
        return True
    except Exception as e:
        print(f"failed to unwrap UVs again: {e}")
        return False

def clear_all_seams(obj):
    try:
        if bpy.context.mode != 'EDIT_MESH':
            bpy.ops.object.mode_set(mode='EDIT')
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bpy.ops.mesh.select_all(action='SELECT')
        bpy.ops.mesh.mark_seam(clear=True)
        return True
    except Exception as e:
        print(f"failed to clear seams: {e}")
        return False

for scene_obj in list(bpy.data.objects):
    bpy.data.objects.remove(scene_obj, do_unlink=True)
bpy.ops.import_scene.gltf(filepath=input_path)
meshes = [scene_obj for scene_obj in bpy.context.scene.objects if scene_obj.type == 'MESH']
if not meshes:
    raise RuntimeError('no mesh objects')
bpy.ops.object.select_all(action='DESELECT')
for scene_obj in meshes:
    scene_obj.select_set(True)
bpy.context.view_layer.objects.active = meshes[0]
if len(meshes) > 1:
    bpy.ops.object.join()
obj = bpy.context.view_layer.objects.active
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.mesh.remove_doubles()
bpy.ops.object.mode_set(mode='OBJECT')
while obj.data.uv_layers:
    obj.data.uv_layers.remove(obj.data.uv_layers[0])
bpy.ops.object.mode_set(mode='EDIT')
obj.data.uv_layers.new(name='NewUV')
obj.data.uv_layers.active_index = len(obj.data.uv_layers) - 1
bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.uv.smart_project(
    margin_method='ADD',
    island_margin=4.0 / float(RESOLUTION),
    angle_limit=math.radians(50),
    scale_to_bounds=True,
)
overlap_groups = get_overlap_groups_from_selection()
initial_overlap = len(overlap_groups[0]['faces']) if overlap_groups else 0
print(f"overlapping uv faces: {initial_overlap}")
if overlap_groups and initial_overlap > 0:
    mark_result = mark_seams_for_overlapping_uvs({'overlap_groups': overlap_groups}, obj)
    if mark_result['success'] and re_unwrap_with_seams(obj):
        final_overlap = verify_uv_overlap_count()
        print(f"overlapping uv faces after reunwrap: {final_overlap}")
        if final_overlap == 0:
            clear_all_seams(obj)
if bpy.context.mode != 'OBJECT':
    bpy.ops.object.mode_set(mode='OBJECT')
if not obj.data.materials:
    obj.data.materials.append(bpy.data.materials.new(name='EmptyMaterial'))
os.makedirs(os.path.dirname(os.path.abspath(os.path.normpath(output_path))), exist_ok=True)
bpy.ops.object.select_all(action='SELECT')
bpy.ops.export_scene.gltf(filepath=output_path, export_format='GLB', use_selection=False)
sys.exit(0)
"""
    if os.environ.get("TEXTURE_UV_REPAIR", "original") == "skip_redundant":
        first = expr.index("overlap_groups = get_overlap_groups_from_selection()")
        last = expr.index("if bpy.context.mode != 'OBJECT':", first)
        expr = expr[:first] + expr[last:]
    if _mesh is not None:
        return _call_worker(blender_path, "run_mesh", expr, _mesh)
    if os.environ.get("TEXTURE_UV_BACKEND", "resident") == "resident":
        _call_worker(blender_path, "run_glb", expr, input_glb_path, output_glb_path)
        if not os.path.isfile(output_glb_path):
            raise FileNotFoundError(output_glb_path)
        return
    expr = expr.replace("__INPUT_PATH__", json.dumps(input_glb_path))
    expr = expr.replace("__OUTPUT_PATH__", json.dumps(output_glb_path))
    if not os.path.isfile(input_glb_path):
        raise FileNotFoundError(input_glb_path)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = ""
    ret = subprocess.run(
        [blender_path, "--background", "--python-expr", expr],
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if ret.returncode != 0:
        raise RuntimeError(
            f"Failed to uv unwrap glb with return code {ret.returncode}\n"
            f"input_glb_path: {input_glb_path}\n"
            f"output_glb_path: {output_glb_path}\n"
            f"stdout: {ret.stdout}\n"
            f"stderr: {ret.stderr}\n"
        )
    if not os.path.isfile(output_glb_path):
        raise FileNotFoundError(output_glb_path)



def _mesh_has_uv(mesh):
    uv = getattr(getattr(mesh, "visual", None), "uv", None)
    return uv is not None and len(np.asarray(uv)) > 0


def _load_uv_trimesh(path):
    loaded = trimesh.load(path, force="mesh", process=False)
    if isinstance(loaded, trimesh.Scene):
        loaded = loaded.dump(concatenate=True)
    if not isinstance(loaded, trimesh.Trimesh):
        raise TypeError(f"expected a Trimesh, loading {path} produced {type(loaded)}")
    return loaded


def _uv_unwrap_trimesh(mesh, blender_path):
    if os.environ.get("TEXTURE_UV_BACKEND", "resident") == "arrays":
        return uv_unwrap_blender(blender_path, "", "", _mesh=mesh)
    tmp_dir = tempfile.mkdtemp()
    try:
        src = os.path.join(tmp_dir, "src.glb")
        dst = os.path.join(tmp_dir, "uv.glb")
        mesh.export(src)
        uv_unwrap_blender(blender_path, src, dst)
        return _load_uv_trimesh(dst)
    finally:
        shutil.rmtree(tmp_dir)


def _decimate_like_tool(mesh, num_faces):
    """Same cleanup and decimation as scripts/tools/build_decimated_uv_mesh.py."""
    surface = trimesh.Trimesh(
        vertices=np.asarray(mesh.vertices, dtype=np.float32),
        faces=np.asarray(mesh.faces),
        process=False,
    )
    surface.merge_vertices(merge_tex=False, merge_norm=False)
    surface.update_faces(surface.nondegenerate_faces())
    surface.update_faces(surface.unique_faces())
    if len(surface.faces) <= int(num_faces):
        return surface
    mr_mesh = mrmeshnumpy.meshFromFacesVerts(np.asarray(surface.faces), np.asarray(surface.vertices))
    settings = mrmeshpy.DecimateSettings()
    settings.strategy = mrmeshpy.DecimateStrategy.MinimizeError
    settings.maxError = np.inf
    settings.optimizeVertexPos = False
    settings.maxDeletedFaces = int(mr_mesh.topology.numValidFaces()) - int(num_faces)
    settings.packMesh = True
    n_faces = int(mr_mesh.topology.numValidFaces())
    if n_faces >= 2_000_000:
        n_cpu = os.cpu_count() or 8
        settings.subdivideParts = max(2, min(16, n_cpu // 2))
        settings.decimateBetweenParts = True
        settings.minFacesInPart = 20_000
    mrmeshpy.decimateMesh(mr_mesh, settings)
    vertices = mrmeshnumpy.getNumpyVerts(mr_mesh)
    faces = mrmeshnumpy.getNumpyFaces(mr_mesh.topology)
    return trimesh.Trimesh(
        vertices=np.ascontiguousarray(vertices, dtype=np.float32),
        faces=np.ascontiguousarray(faces),
        process=False,
    )


def prepare_texturing_surface(mesh, num_faces, blender_path):
    """Decimate when over the face budget, then Blender-unwrap when UV is missing."""
    faces_ok = len(mesh.faces) <= int(num_faces)
    if faces_ok and _mesh_has_uv(mesh):
        return mesh
    if not blender_path:
        blender_path = shutil.which("blender")
    if not blender_path:
        raise FileNotFoundError("blender not found, pass blender_path")
    if not faces_ok:
        tqdm.write(f"decimate {len(mesh.faces)} faces to {int(num_faces)}, then uv unwrap")
        mesh = _decimate_like_tool(mesh, num_faces)
    else:
        tqdm.write(f"uv unwrap {len(mesh.faces)} faces")
    return _uv_unwrap_trimesh(mesh, blender_path)


def load_mesh(mesh):
    if isinstance(mesh, trimesh.Trimesh):
        return mesh
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)
        if not isinstance(mesh, trimesh.Trimesh):
            raise TypeError(f"scene does not contain a single Trimesh, got {type(mesh)}")
        return mesh
    loaded = trimesh.load(mesh, force="mesh", process=False)
    if isinstance(loaded, trimesh.Scene):
        loaded = loaded.dump(concatenate=True)
    if not isinstance(loaded, trimesh.Trimesh):
        raise TypeError(f"expected a Trimesh, loading {mesh} produced {type(loaded)}")
    return loaded


def preprocess_mesh(mesh):
    """Texture surface preprocessing, preserving UVs."""
    vertices = np.array(mesh.vertices, dtype=np.float32, copy=True)
    vmin = vertices.min(axis=0)
    vmax = vertices.max(axis=0)
    center = (vmin + vmax) / 2.0
    scale = 0.99999 / float((vmax - vmin).max())
    vertices = (vertices - center) * scale
    tmp = vertices[:, 1].copy()
    vertices[:, 1] = -vertices[:, 2]
    vertices[:, 2] = tmp
    if not (np.all(vertices >= -0.5) and np.all(vertices <= 0.5)):
        raise ValueError("normalized vertices are outside [-0.5, 0.5]")
    visual_in = getattr(mesh, "visual", None)
    uv = getattr(visual_in, "uv", None)
    faces = np.array(mesh.faces, copy=True)
    if uv is None:
        return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    return trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        process=False,
        visual=trimesh.visual.TextureVisuals(
            uv=np.array(uv, copy=True),
            material=getattr(visual_in, "material", None),
        ),
    )


def _cfg_prediction(sample, pred_pos, pred_neg, strength, t, guidance_rescale, sigma_min):
    pred = strength * pred_pos + (1.0 - strength) * pred_neg
    if guidance_rescale <= 0:
        return pred
    scale_t = sigma_min + (1.0 - sigma_min) * t
    x0_pos = (1.0 - sigma_min) * sample - scale_t * pred_pos
    x0_cfg = (1.0 - sigma_min) * sample - scale_t * pred
    std_pos = x0_pos.feats.std(dim=-1, keepdim=True).clamp_min(1e-6)
    std_cfg = x0_cfg.feats.std(dim=-1, keepdim=True).clamp_min(1e-6)
    x0_rescaled = x0_cfg.replace(x0_cfg.feats * (std_pos / std_cfg))
    x0 = x0_rescaled * guidance_rescale + x0_cfg * (1.0 - guidance_rescale)
    return ((1.0 - sigma_min) * sample - x0) / scale_t


def sample_tex_slat(
    denoiser,
    shape_slat,
    cond,
    neg_cond,
    seed,
    device,
    steps=12,
    guidance_scale=1.0,
    guidance_rescale=0.0,
    guidance_interval=(0.6, 0.9),
    rescale_t=3.0,
    sigma_min=1e-5,
):
    """Official FlowEuler. Time stays in [0, 1], and replace keeps the shape latent occupancy cache."""
    steps = int(steps)
    guidance_scale = float(guidance_scale)
    guidance_rescale = float(guidance_rescale)
    guidance_interval = tuple(guidance_interval)
    rescale_t = float(rescale_t)
    sigma_min = float(sigma_min)
    if seed is not None:
        torch.manual_seed(int(seed))
    dtype = next(denoiser.parameters()).dtype
    noise_channels = int(denoiser.in_channels) - int(shape_slat.feats.shape[-1])
    shape_cond = shape_slat.replace(shape_slat.feats.to(dtype=dtype))
    sample = shape_slat.replace(torch.randn(shape_slat.coords.shape[0], noise_channels, device=device, dtype=dtype))
    cond = cond.to(dtype=dtype)
    neg_cond = neg_cond.to(dtype=dtype)
    if hasattr(denoiser, "prepare_condition"):
        cond = denoiser.prepare_condition(cond)
        if guidance_scale != 1.0:
            neg_cond = denoiser.prepare_condition(neg_cond)
    t_seq = np.linspace(1.0, 0.0, steps + 1)
    t_seq = rescale_t * t_seq / (1.0 + (rescale_t - 1.0) * t_seq)
    for t, t_prev in tqdm(list(zip(t_seq[:-1], t_seq[1:])), desc="Sampling texture SLat", leave=False):
        t = float(t)
        t_prev = float(t_prev)
        strength = guidance_scale if guidance_interval[0] <= t <= guidance_interval[1] else 1.0
        t_model = torch.tensor([t], device=device, dtype=dtype)
        if strength == 1.0:
            pred = denoiser(sample, t_model, cond, concat_cond=shape_cond)
        elif strength == 0.0:
            pred = denoiser(sample, t_model, neg_cond, concat_cond=shape_cond)
        else:
            pred_pos = denoiser(sample, t_model, cond, concat_cond=shape_cond)
            pred_neg = denoiser(sample, t_model, neg_cond, concat_cond=shape_cond)
            pred = _cfg_prediction(sample, pred_pos, pred_neg, strength, t, guidance_rescale, sigma_min)
        sample = sample.replace(sample.feats - (t - t_prev) * pred.feats)
    return sample


def _inpaint_telea(image, hole, radius):
    return cv2.inpaint(np.ascontiguousarray(image), hole, int(radius), cv2.INPAINT_TELEA)


def _parallel_telea(base, metallic, roughness, alpha, hole):
    """One TELEA call does not scale with OpenCV threads, so the four maps run concurrently."""
    previous_threads = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            base_future = pool.submit(_inpaint_telea, base, hole, 3)
            metallic_future = pool.submit(_inpaint_telea, metallic, hole, 1)
            roughness_future = pool.submit(_inpaint_telea, roughness, hole, 1)
            alpha_future = pool.submit(_inpaint_telea, alpha, hole, 1)
            return (
                base_future.result(),
                metallic_future.result()[..., None],
                roughness_future.result()[..., None],
                alpha_future.result()[..., None],
            )
    finally:
        cv2.setNumThreads(previous_threads)


def _gpu_inpaint(quant, hole):
    """CV-CUDA TELEA on the producer stream; sampled texels stay byte-exact.

    Diffusion into UV padding differs from OpenCV. The exact CPU path remains
    available via inpaint_backend='opencv'. CV-CUDA is an optional dependency.
    """
    import cvcuda

    stream = cvcuda.as_stream(torch.cuda.current_stream())
    mask = cvcuda.as_tensor(hole[None, ..., None].contiguous(), layout="NHWC")
    filled = []
    for first, last, radius in ((0, 3, 3), (3, 4, 1), (4, 5, 1), (5, 6, 1)):
        src = quant[..., first:last].unsqueeze(0).contiguous()
        dst = torch.empty_like(src)
        cvcuda.inpaint_into(cvcuda.as_tensor(dst, layout="NHWC"),
                            cvcuda.as_tensor(src, layout="NHWC"), mask, float(radius), stream=stream)
        filled.append(dst[0])
    return torch.cat(filled, dim=-1).cpu().numpy()


def _webp_texture(image):
    """Save this texture as lossless WebP with exact alpha."""
    save = image.save

    def save_webp(fp, format=None, **kwargs):
        save(fp, format="WEBP", lossless=True, quality=0, exact=True)

    image.save = save_webp
    return image


def _bind_webp_glb_export(mesh):
    """GLB and GLTF exports store textures with EXT_texture_webp."""
    def export(file_obj=None, file_type=None, **kwargs):
        kind = str(file_type).lower() if file_type is not None else None
        if kind is None:
            path = os.fspath(file_obj) if isinstance(file_obj, os.PathLike) else file_obj
            if isinstance(path, str):
                kind = os.path.splitext(path)[1].lower().lstrip(".")
        if kind in {"glb", "gltf"}:
            kwargs["extension_webp"] = True
        return trimesh.Trimesh.export(mesh, file_obj, file_type, **kwargs)

    mesh.export = export
    return mesh


_raster_contexts = threading.local()


def _raster_context(device):
    # nvdiffrast contexts belong to their CUDA device and calling thread.
    index = torch.device(device).index
    index = torch.cuda.current_device() if index is None else index
    contexts = getattr(_raster_contexts, "contexts", None)
    if contexts is None:
        contexts = _raster_contexts.contexts = {}
    if index not in contexts:
        contexts[index] = dr.RasterizeCudaContext(device=index)
    return contexts[index]


def postprocess_textured_mesh(mesh, pbr_voxel, voxel_resolution, texture_size, device, inpaint_backend="cvcuda"):
    """Restore the textured surface from the voxel prediction."""
    vertices = np.array(mesh.vertices, dtype=np.float32, copy=True)
    faces = np.array(mesh.faces, dtype=np.int32, copy=True)
    vertices_torch = torch.from_numpy(vertices).float().to(device)
    faces_torch = torch.from_numpy(faces).int().to(device)
    uv = getattr(getattr(mesh, "visual", None), "uv", None)
    if uv is None or len(np.asarray(uv)) == 0:
        raise RuntimeError("mesh is missing UV")
    uvs = np.array(uv, dtype=np.float32, copy=True)
    uvs[:, 1] = 1.0 - uvs[:, 1]
    uvs_torch = torch.from_numpy(uvs).float().to(device)

    ctx = _raster_context(device)
    uvs_clip = torch.cat(
        [uvs_torch * 2.0 - 1.0, torch.zeros_like(uvs_torch[:, :1]), torch.ones_like(uvs_torch[:, :1])],
        dim=-1,
    ).unsqueeze(0)
    rast, _ = dr.rasterize(ctx, uvs_clip, faces_torch, resolution=[texture_size, texture_size])
    mask = rast[0, ..., 3] > 0
    pos = dr.interpolate(vertices_torch.unsqueeze(0), rast, faces_torch)[0][0]
    attrs = torch.zeros(texture_size, texture_size, pbr_voxel.feats.shape[1], device=device)
    attrs[mask] = flex_gemm.ops.grid_sample.grid_sample_3d(
        pbr_voxel.feats,
        pbr_voxel.coords,
        shape=torch.Size([*pbr_voxel.shape, *pbr_voxel.spatial_shape]),
        grid=((pos[mask] + 0.5) * voxel_resolution).reshape(1, -1, 3),
        mode="trilinear",
    )

    quant = (attrs[..., :6] * 255).clamp(0, 255).to(torch.uint8)
    hole = (~mask).to(torch.uint8)
    if inpaint_backend not in {"cvcuda", "opencv"}:
        raise ValueError(f"unknown inpaint_backend: {inpaint_backend}")
    if inpaint_backend == "cvcuda":
        try:
            packed = _gpu_inpaint(quant, hole)
        except ImportError:
            inpaint_backend = "opencv"
    if inpaint_backend == "opencv":
        packed = torch.cat([quant, hole.unsqueeze(-1)], dim=-1).cpu().numpy()
        base_color, metallic, roughness, alpha = _parallel_telea(
            packed[..., :3], packed[..., 3], packed[..., 4], packed[..., 5],
            np.ascontiguousarray(packed[..., 6]))
    else:
        base_color, metallic, roughness, alpha = packed[..., :3], packed[..., 3:4], packed[..., 4:5], packed[..., 5:6]
    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=_webp_texture(PIL.Image.fromarray(np.concatenate([base_color, alpha], axis=-1))),
        baseColorFactor=np.array([255, 255, 255, 255], dtype=np.uint8),
        metallicRoughnessTexture=_webp_texture(PIL.Image.fromarray(np.concatenate([np.full_like(metallic, 255), roughness, metallic], axis=-1))),
        metallicFactor=1.0,
        roughnessFactor=1.0,
        alphaMode="OPAQUE",
        doubleSided=True,
    )
    vertices[:, 1], vertices[:, 2] = vertices[:, 2], -vertices[:, 1]
    uvs[:, 1] = 1.0 - uvs[:, 1]
    return _bind_webp_glb_export(trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        vertex_normals=None,
        process=False,
        visual=trimesh.visual.TextureVisuals(uv=uvs, material=material),
    ))


def unwrap_decoder_output(decoded):
    if isinstance(decoded, (tuple, list)):
        decoded = decoded[0]
    return decoded


class _InitLog:
    def __init__(self, total):
        self.total = int(total)
        self.index = 0
        self.width = len(str(self.total))

    def __call__(self, name, started):
        self.index += 1
        elapsed = time.perf_counter() - started
        tqdm.write(f"[{self.index:>{self.width}}/{self.total}] {name} {elapsed:.3f}s")


class TexturePipelineOutput(BaseOutput):
    image: PIL.Image.Image
    mesh: trimesh.Trimesh
    timings: dict

class TexturePipeline(DiffusionPipeline):
    """Image-conditioned mesh PBR texturing. Sampling follows the FlowEuler schedule."""

    def __init__(self, shape_encoder, vae, transformer, visual_condition, visual_background_remover):
        super().__init__()
        self._uv_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="texture_uv")
        self.register_modules(
            shape_encoder=shape_encoder,
            vae=vae,
            transformer=transformer,
            visual_condition=visual_condition,
            visual_background_remover=visual_background_remover,
        )

    @classmethod
    def from_pretrained(cls, model_path):
        disable_progress_bar()
        model_path = os.path.abspath(model_path)
        if not os.path.isdir(model_path):
            raise FileNotFoundError(f"model directory does not exist: {model_path}")
        if not torch.cuda.is_available():
            raise RuntimeError("PBR texture inference requires CUDA")
        log = _InitLog(13)

        started = time.perf_counter()
        shape_cfg = _read_json(os.path.join(model_path, "shape_encoder", "config.json"))
        shape_encoder = ShapeLatentEncoder(ShapeVaeEncoder(shape_cfg), shape_cfg["mean"], shape_cfg["std"])
        _copy_safetensors(
            shape_encoder.encoder,
            os.path.join(model_path, "shape_encoder", "diffusion_pytorch_model.safetensors"),
            "vae.encoder.",
        )
        shape_encoder.eval()
        log("load shape_encoder", started)

        started = time.perf_counter()
        vae_cfg = _read_json(os.path.join(model_path, "vae", "config.json"))
        vae = PBRLatentDecoder(PBRVaeDecoder(vae_cfg), vae_cfg["mean"], vae_cfg["std"])
        _copy_safetensors(
            vae.decoder,
            os.path.join(model_path, "vae", "diffusion_pytorch_model.safetensors"),
            "vae.decoder.",
        )
        vae.eval()
        log("load vae", started)

        started = time.perf_counter()
        dit_cfg = _read_json(os.path.join(model_path, "transformer", "config.json"))
        transformer = SLatFlowModel(dit_cfg)
        _copy_safetensors(
            transformer,
            os.path.join(model_path, "transformer", "diffusion_pytorch_model.safetensors"),
            "dit_model.",
        )
        transformer.to(dtype=transformer.force_dtype)
        transformer.eval()
        log("load transformer", started)

        started = time.perf_counter()
        dino_cfg = _read_json(os.path.join(model_path, "visual_condition", "config.json"))
        if int(dino_cfg["n_views"]) != 1 or dino_cfg.get("encode_camera") or not dino_cfg.get("use_layer_norm"):
            raise RuntimeError("this inference implementation only supports single-view DINOv3 without a camera and with LayerNorm")
        dino = DINOv3ViTModel(DINOv3ViTModel.config_class.from_dict(dino_cfg["dino_model_config"]))
        _copy_safetensors(
            dino,
            os.path.join(model_path, "visual_condition", "diffusion_pytorch_model.safetensors"),
            "dino_model.",
        )
        visual_condition = Dinov3ImageEncoder(dino, _build_processor(dino_cfg["image_preprocess_dino_config"]), dino_cfg["image_size"])
        visual_condition.eval()
        log("load visual_condition", started)

        started = time.perf_counter()
        visual_background_remover = RMBG2.from_pretrained(os.path.join(model_path, "visual_background_remover"))
        log("load visual_background_remover", started)

        pipe = cls(shape_encoder, vae, transformer, visual_condition, visual_background_remover)
        pipe._resident_cuda(log)
        pipe._compile_and_warmup(log)
        return pipe

    @staticmethod
    def _compile_module(module, name, dynamic=False):
        try:
            return torch.compile(module, mode="default", dynamic=dynamic, fullgraph=False)
        except Exception:
            return module

    def _compile_and_warmup(self, log):
        dynamo_config.cache_size_limit = max(int(getattr(dynamo_config, "cache_size_limit", 8)), 64)
        if os.environ.get("TEXTURE_COMPILE_DIT", "1") == "1":
            enable_dense_dit(self.transformer)

        started = time.perf_counter()
        self.visual_background_remover.backbone = self._compile_module(
            self.visual_background_remover.backbone, "visual_background_remover.backbone"
        )
        dino = self.visual_condition.dino_model
        dino.embeddings = self._compile_module(dino.embeddings, "visual_condition.embeddings")
        layers = _dinov3_layers(dino)
        for index in range(len(layers)):
            layers[index] = self._compile_module(layers[index], f"visual_condition.layer.{index}")
        log("compile wrappers", started)
        self._warmup_image_tower(log)
        self._warmup_uv_sphere(log)
        self._warmup_inpaint(log)
        self._warmup_mesh_backends(log)

    def _warmup_mesh_backends(self, log):
        started = time.perf_counter()
        if os.environ.get("TEXTURE_UV_BACKEND", "resident") != "process":
            blender = shutil.which("blender")
            if blender:
                get_worker(blender)
        if os.environ.get("TEXTURE_VOXEL_BACKEND", "cuda") == "cuda":
            sphere = trimesh.creation.icosphere(subdivisions=2, radius=.4)
            for resolution in (512,1024):
                mesh_to_flexible_dual_grid(torch.tensor(sphere.vertices).float(),
                    torch.tensor(sphere.faces).int(), grid_size=resolution, aabb=AABB)
            torch.cuda.synchronize()
        log("warmup mesh backends", started)

    def _warmup_inpaint(self, log):
        started = time.perf_counter()
        _raster_context(torch.device("cuda"))
        try:
            import cvcuda  # noqa: F401 -- Import checks that the CUDA backend can load.
        except ImportError:
            log("inpaint uses OpenCV fallback", started)
            return
        with torch.inference_mode():
            for size in (1024, 2048, 4096):
                quant = torch.full((size, size, 6), 128, device="cuda", dtype=torch.uint8)
                hole = torch.zeros((size, size), device="cuda", dtype=torch.uint8)
                hole[1::4, 1::4] = 1
                _gpu_inpaint(quant, hole)
        log("warmup GPU inpaint", started)

    def _resident_cuda(self, log):
        device = torch.device("cuda")
        started = time.perf_counter()
        self.shape_encoder.to(device=device, dtype=torch.float16).eval()
        self.vae.to(device=device, dtype=torch.float16).eval()
        self.transformer.to(device=device).eval()
        self.visual_condition.to(device=device, dtype=self.transformer.force_dtype).eval()
        self.visual_background_remover.to(device=device).eval()
        self.visual_background_remover.backbone.to(dtype=torch.float16)
        torch.cuda.synchronize()
        log("modules to cuda", started)

    def _warmup_image_tower(self, log):
        device = torch.device("cuda")
        rgba = torch.zeros(1, 4, 800, 600, device=device, dtype=torch.float32)
        rgba[:, 0, 80:720, 60:540] = 0.75
        rgba[:, 1, 80:720, 60:540] = 0.45
        rgba[:, 2, 80:720, 60:540] = 0.25
        rgba[:, 3, 80:720, 60:540] = 1.0
        image_size = self.visual_condition.image_size
        with torch.inference_mode():
            started = time.perf_counter()
            self.visual_background_remover(rgba)
            torch.cuda.synchronize()
            log("warmup visual_background_remover", started)

            # voxel 512 encodes at 512 and every other resolution encodes at 1024.
            for size in (image_size, 512 if image_size != 512 else 1024):
                self.visual_condition.reset_image_size(size)
                fake = PIL.Image.new("RGB", (size, size), (64, 64, 64))
                started = time.perf_counter()
                self.visual_condition.encode_image([fake])
                torch.cuda.synchronize()
                log(f"warmup visual_condition {size}", started)
            self.visual_condition.reset_image_size(image_size)

    def _warmup_uv_sphere(self, log):
        device = torch.device("cuda")
        sphere = preprocess_mesh(trimesh.creation.uv_sphere())
        resolution = int(self.vae.decoder.resolution)
        self._apply_resolution(resolution)
        fake = PIL.Image.new("RGB", (self.visual_condition.image_size, self.visual_condition.image_size), (64, 64, 64))
        with torch.inference_mode():
            started = time.perf_counter()
            cond = self.visual_condition.encode_image([fake])
            shape_slat = self._encode_shape(sphere, resolution, device)
            dtype = next(self.transformer.parameters()).dtype
            noise_channels = int(self.transformer.in_channels) - int(shape_slat.feats.shape[-1])
            shape_cond = shape_slat.replace(shape_slat.feats.to(dtype=dtype))
            sample = shape_slat.replace(
                torch.randn(shape_slat.coords.shape[0], noise_channels, device=device, dtype=dtype)
            )
            timestep = torch.tensor([1.0], device=device, dtype=dtype)
            cond = self.transformer.prepare_condition(cond.to(dtype=dtype))
            pred = self.transformer(sample, timestep, cond, concat_cond=shape_cond)
            latent = self.vae.denormalize(shape_slat.replace(pred.feats.to(dtype=next(self.vae.parameters()).dtype)))
            self._decode_texture(latent)
            torch.cuda.synchronize()
            log(f"warmup uv sphere {resolution}", started)

    def _decode_texture(self, latent):
        setting = os.environ.get("TEXTURE_DECODE_CHUNKS", "auto")
        automatic = setting == "auto"
        if automatic:
            # The full occupancy pyramid fits comfortably for ordinary 1024
            # meshes. Larger inputs retain the bounded-memory chunked path.
            chunks = 1 if self.vae.decoder.resolution == 1024 and latent.coords.shape[0] <= 24576 else 2
        else:
            chunks = int(setting)
            if chunks not in (1, 2, 4, 8):
                raise ValueError("TEXTURE_DECODE_CHUNKS must be auto, 1, 2, 4, or 8")
        try:
            return self.vae.decode(latent, num_chunks=chunks, padding=2)
        except torch.cuda.OutOfMemoryError:
            if not automatic or chunks != 1:
                raise
        # Leave the exception scope before retrying so failed intermediates
        # can be reclaimed. No occupancy or model outputs are cached here.
        torch.cuda.empty_cache()
        return self.vae.decode(latent, num_chunks=2, padding=2)

    def _apply_resolution(self, voxel_resolution):
        voxel_resolution = int(voxel_resolution)
        self.visual_condition.reset_image_size(512 if voxel_resolution == 512 else 1024)
        self.vae.decoder.resolution = voxel_resolution
        self.transformer.resolution = voxel_resolution // (2 ** (len(self.vae.decoder.blocks) - 1))
        return voxel_resolution

    def _prepare_image(self, image, device):
        if isinstance(image, str):
            image = PIL.Image.open(image)
        if image.mode not in ("RGB", "RGBA"):
            image = image.convert("RGBA" if str(image.mode).endswith("A") else "RGB")
        scale = min(1.0, 1024 / max(image.size))
        if scale < 1.0:
            image = _resize_keep_alpha(image, scale)
        has_alpha = image.mode == "RGBA" and image.getextrema()[3][0] < 255
        if not has_alpha:
            rgba = self.visual_background_remover(RMBG2.to_tensor(image, device))
            image = RMBG2.to_pil(rgba)
        image = _pixal3d_crop(image, background_color=(0, 0, 0), foreground_ratio=1.0)
        return image.convert("RGB")

    def _encode_shape(self, mesh, voxel_resolution, device):
        vertices = torch.from_numpy(np.asarray(mesh.vertices)).float()
        faces = torch.from_numpy(np.asarray(mesh.faces)).long()
        voxelize = o_voxel.convert.mesh_to_flexible_dual_grid
        if os.environ.get("TEXTURE_VOXEL_BACKEND", "cuda") == "cuda":
            voxelize = mesh_to_flexible_dual_grid
        voxel_indices, dual_vertices, intersected = voxelize(
            vertices,
            faces,
            grid_size=voxel_resolution,
            aabb=AABB,
            face_weight=1.0,
            boundary_weight=0.2,
            regularization_weight=1e-2,
            timing=False,
        )
        voxel_indices = voxel_indices.to(device)
        dual_vertices = dual_vertices.to(device)
        dtype = next(self.shape_encoder.parameters()).dtype
        coords = torch.cat([torch.zeros_like(voxel_indices[:, :1]), voxel_indices], dim=-1).to(dtype=torch.int32)
        feats = (dual_vertices * voxel_resolution - voxel_indices).to(dtype=dtype)
        dual = SparseTensor(feats=feats, coords=coords)
        intersected = dual.replace(intersected.to(device=device, dtype=dtype))
        shape_slat = self.shape_encoder.encode(dual, intersected, sample_posterior=False, only_z=True)
        return self.shape_encoder.normalize(shape_slat)

    @torch.inference_mode()
    def __call__(
        self,
        image,
        mesh,
        voxel_resolution=1024,
        texture_size=2048,
        num_faces=100000,
        blender_path=None,
        seed=666,
        inpaint_backend="cvcuda",
        overlap_uv=True,
    ):
        device = torch.device("cuda")
        voxel_resolution = self._apply_resolution(voxel_resolution)
        torch.cuda.synchronize()
        started = time.perf_counter()

        source = load_mesh(mesh)
        uv_future = None
        if overlap_uv and not _mesh_has_uv(source):
            # UV coordinates do not enter voxelization or either neural model.
            # Blender runs on a private copy while the unchanged geometry is
            # voxelized and textured; GLB stores the same float32 positions.
            if len(source.faces) > int(num_faces):
                source = _decimate_like_tool(source, num_faces)
            uv_future = self._uv_pool.submit(prepare_texturing_surface, source.copy(), num_faces, blender_path)
            prepared = preprocess_mesh(source)
        else:
            prepared = preprocess_mesh(prepare_texturing_surface(source, num_faces, blender_path))
        image = self._prepare_image(image, device)
        torch.cuda.synchronize()
        preprocess_done = time.perf_counter()

        cond = self.visual_condition.encode_image([image])
        neg_cond = torch.zeros_like(cond)
        torch.cuda.synchronize()
        encode_image_done = time.perf_counter()

        shape_slat = self._encode_shape(prepared, voxel_resolution, device)
        torch.cuda.synchronize()
        encode_shape_done = time.perf_counter()

        tex_slat = sample_tex_slat(
            self.transformer,
            shape_slat,
            cond,
            neg_cond,
            seed=None if seed is None else int(seed),
            device=device,
        )
        del cond, neg_cond, shape_slat
        torch.cuda.synchronize()
        denoise_done = time.perf_counter()

        tex_slat = tex_slat.replace(tex_slat.feats.to(dtype=next(self.vae.parameters()).dtype))
        tex_slat = self.vae.denormalize(tex_slat)
        decoded = unwrap_decoder_output(self._decode_texture(tex_slat))
        torch.cuda.synchronize()
        decode_done = time.perf_counter()

        pbr_voxel = decoded.replace(decoded.feats.float() * 0.5 + 0.5)
        if uv_future is not None:
            prepared = preprocess_mesh(uv_future.result())
        textured = postprocess_textured_mesh(prepared, pbr_voxel, voxel_resolution, int(texture_size), device, inpaint_backend)
        torch.cuda.synchronize()
        postprocess_done = time.perf_counter()
        timings = {
            "preprocess": preprocess_done - started,
            "encode_image": encode_image_done - preprocess_done,
            "encode_shape": encode_shape_done - encode_image_done,
            "dit": denoise_done - encode_shape_done,
            "vae_decode": decode_done - denoise_done,
            "postprocess": postprocess_done - decode_done,
            "__call__": postprocess_done - started,
        }
        return TexturePipelineOutput(
            image=image,
            mesh=textured,
            timings=timings,
        )
