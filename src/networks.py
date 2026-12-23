"""Training of multilayer perceptrons on the objective (1/n) sum_i w_i(t) loss_i + (weight decay / 2) |theta|^2.

    Network.train(w)       ordinary training with constant weights of the examples
    Network.tagged(...)    continuous training in which the weight of every example oscillates at its own frequency
    Network.out(th, X)     outputs of the network with the parameters th

The outputs are logits (one output for two classes). The optimizers are gradient descent with momentum and Adam, on all
examples or on batches. The training loop is written in C and is compiled with gcc at the first import.
"""
import ctypes
import os
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = r"""
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#define ML 8
typedef struct { int L; const int*s; int act; int loss; } spec;   /* s[0..L]: layer sizes, L weight layers */
static inline uint64_t rot(uint64_t x,int k){return (x<<k)|(x>>(64-k));}
static uint64_t next(uint64_t*s){uint64_t r=rot(s[1]*5,7)*9,t=s[1]<<17;s[2]^=s[0];s[3]^=s[1];s[1]^=s[2];s[0]^=s[3];s[2]^=t;s[3]=rot(s[3],45);return r;}
static void seed(uint64_t*s,uint64_t v){for(int i=0;i<4;i++){v+=0x9e3779b97f4a7c15ULL;uint64_t z=v;z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;z=(z^(z>>27))*0x94d049bb133111ebULL;s[i]=z^(z>>31);}}
int nparam(const int*s,int L){int p=0;for(int l=0;l<L;l++)p+=(s[l]+1)*s[l+1];return p;}
/* h[l]: activations of layer l (n x s[l]); h[L]: outputs */
#define AFF(B) static void aff##B(int n,int a,const float*restrict x,const float*restrict W,const float*restrict bi,float*restrict o){ \
  for(int i=0;i<n;i++){ float t[B]; for(int k=0;k<B;k++)t[k]=bi[k]; const float*restrict xi=x+i*a; \
    for(int j=0;j<a;j++){const float v=xi[j];const float*restrict w0=W+j*B;for(int k=0;k<B;k++)t[k]+=v*w0[k];} \
    for(int k=0;k<B;k++)o[i*B+k]=t[k]; } }
#define ACC(B) static void acc##B(int n,int a,const float*restrict x,const float*restrict d,float*restrict G){ \
  int i=0; for(;i+3<n;i+=4){ const float*restrict x0=x+i*a,*restrict d0=d+i*B; \
    for(int j=0;j<a;j++){ float*restrict g=G+j*B; const float v0=x0[j],v1=x0[j+a],v2=x0[j+2*a],v3=x0[j+3*a]; for(int k=0;k<B;k++)g[k]+=v0*d0[k]+v1*d0[k+B]+v2*d0[k+2*B]+v3*d0[k+3*B]; } \
    float*restrict g=G+a*B; for(int k=0;k<B;k++)g[k]+=d0[k]+d0[k+B]+d0[k+2*B]+d0[k+3*B]; } \
  for(;i<n;i++){ const float*restrict x0=x+i*a,*restrict d0=d+i*B; for(int j=0;j<a;j++){float*restrict g=G+j*B;const float v0=x0[j];for(int k=0;k<B;k++)g[k]+=v0*d0[k];} float*restrict g=G+a*B; for(int k=0;k<B;k++)g[k]+=d0[k]; } }
AFF(1) AFF(8) AFF(16) AFF(32) AFF(64) ACC(1) ACC(8) ACC(16) ACC(32) ACC(64)
static void affg(int n,int a,int b,const float*restrict x,const float*restrict W,const float*restrict bi,float*restrict o){
  for(int i=0;i<n;i++){ float*restrict oi=o+i*b; const float*restrict xi=x+i*a; for(int k=0;k<b;k++)oi[k]=bi[k]; for(int j=0;j<a;j++){const float v=xi[j];const float*restrict w0=W+j*b;for(int k=0;k<b;k++)oi[k]+=v*w0[k];} } }
static void accg(int n,int a,int b,const float*restrict x,const float*restrict d,float*restrict G){
  for(int i=0;i<n;i++){ const float*restrict xi=x+i*a,*restrict di=d+i*b; for(int j=0;j<a;j++){const float v=xi[j];float*restrict g=G+j*b;for(int k=0;k<b;k++)g[k]+=v*di[k];} float*restrict g=G+a*b; for(int k=0;k<b;k++)g[k]+=di[k]; } }
static void fwd(spec S,int n,const float*th,float**h){
  const float*W=th;
  for(int l=0;l<S.L;l++){ int a=S.s[l],b=S.s[l+1]; const float*bi=W+a*b; float*restrict o=h[l+1];
    switch(b){case 1:aff1(n,a,h[l],W,bi,o);break;case 8:aff8(n,a,h[l],W,bi,o);break;case 16:aff16(n,a,h[l],W,bi,o);break;case 32:aff32(n,a,h[l],W,bi,o);break;case 64:aff64(n,a,h[l],W,bi,o);break;default:affg(n,a,b,h[l],W,bi,o);}
    if(l<S.L-1){ if(S.act==0) for(int i=0;i<n*b;i++)o[i]=tanhf(o[i]); else for(int i=0;i<n*b;i++)o[i]=o[i]>0?o[i]:0; }
    W+=(a+1)*b; } }
/* gradient of (1/n) sum w loss + lam/2 |th|^2; d[l]: error signals */
static void grad(spec S,const float*y,int n,const float*restrict w,const float*th,float lam,float**h,float**d,float*g,int p){
  fwd(S,n,th,h); int C=S.s[S.L]; float*restrict o=h[S.L],*restrict e=d[S.L];
  if(S.loss==0) for(int i=0;i<n;i++) e[i]=w[i]/n*(1.f/(1.f+expf(-o[i]))-y[i]);
  else if(S.loss==2) for(int i=0;i<n;i++) e[i]=w[i]/n*(o[i]-y[i]);
  else for(int i=0;i<n;i++){ float wi=w[i]/n; float*oi=o+i*C,*ei=e+i*C; float m=-1e30f,s=0; for(int c=0;c<C;c++)if(oi[c]>m)m=oi[c]; for(int c=0;c<C;c++){ei[c]=expf(oi[c]-m);s+=ei[c];} int t=(int)y[i]; for(int c=0;c<C;c++)ei[c]=wi*(ei[c]/s-(c==t)); }
  memset(g,0,sizeof(float)*p); int off=p; float WT[64*512];
  for(int l=S.L-1;l>=0;l--){ int a=S.s[l],b=S.s[l+1]; off-=(a+1)*b; float*restrict G=g+off; const float*restrict W=th+off; const float*restrict x=h[l]; const float*restrict dl=d[l+1];
    switch(b){case 1:acc1(n,a,x,dl,G);break;case 8:acc8(n,a,x,dl,G);break;case 16:acc16(n,a,x,dl,G);break;case 32:acc32(n,a,x,dl,G);break;case 64:acc64(n,a,x,dl,G);break;default:accg(n,a,b,x,dl,G);}
    if(l>0){ float*restrict dn=d[l]; static const float zero[4096]={0}; for(int j=0;j<a;j++)for(int k=0;k<b;k++)WT[k*a+j]=W[j*b+k];
      switch(a){case 8:aff8(n,b,dl,WT,zero,dn);break;case 16:aff16(n,b,dl,WT,zero,dn);break;case 32:aff32(n,b,dl,WT,zero,dn);break;case 64:aff64(n,b,dl,WT,zero,dn);break;default:affg(n,b,a,dl,WT,zero,dn);}
      if(S.act==0) for(int q=0;q<n*a;q++)dn[q]*=1-x[q]*x[q]; else for(int q=0;q<n*a;q++)dn[q]*=x[q]>0?1.f:0.f; } }
  for(int q=0;q<p;q++)g[q]+=lam*th[q]; }
static void alloc(spec S,int n,float**h,float**d,const float*X){ h[0]=(float*)X; d[0]=0; for(int l=1;l<=S.L;l++){h[l]=aligned_alloc(64,((size_t)n*S.s[l]*4/64+1)*64);d[l]=aligned_alloc(64,((size_t)n*S.s[l]*4/64+1)*64);} }
static void fre(spec S,float**h,float**d){for(int l=1;l<=S.L;l++){free(h[l]);free(d[l]);}}
/* training with oscillating weights: number of cycles and phase of every example; depth 0 gives constant weights. The outputs are observed every
   stride steps after the start-up period. opt: 0 gradient descent with momentum, 1 Adam. bs: batch size, 0 for all examples */
void run(const float*X,const float*y,int n,const int*s,int L,int act,int loss,const float*base,const float*depth,const double*cyc,const double*ph,
         long T,long startup,int stride,float eta,float mom,float lam,int opt,int bs,uint64_t sd,float*th,float*vel,const float*E,int ne,float*Z){
  spec S={L,s,act,loss}; int p=nparam(s,L),d0=s[0],C=s[L]; float*h[ML+1],*d[ML+1],*he[ML+1],*de[ML+1]; alloc(S,n,h,d,X); if(ne)alloc(S,ne,he,de,E);
  float*g=aligned_alloc(64,((size_t)p*4/64+1)*64),*w=malloc(4*(size_t)n),*v2=calloc(p,4); double*cr=malloc(8*n),*ci=malloc(8*n),*rr=malloc(8*n),*ri=malloc(8*n);
  float*Xb=0,*yb=0,*wb=0; int*perm=0; uint64_t rs[4]; seed(rs,sd); int pos=0; float*hb[ML+1];
  if(bs>0){Xb=malloc(4*(size_t)bs*d0);yb=malloc(4*bs);wb=malloc(4*bs);perm=malloc(4*n);for(int i=0;i<n;i++)perm[i]=i;pos=n;for(int l=0;l<=L;l++)hb[l]=h[l];hb[0]=Xb;}
  int oscillating=0; for(int i=0;i<n;i++){ double o=2*M_PI*cyc[i]/T,a=ph[i]-o*startup; cr[i]=cos(a);ci[i]=sin(a);rr[i]=cos(o);ri[i]=sin(o); w[i]=base[i]; if(depth[i]!=0)oscillating=1; }
  long k=0; double b1=1,b2=1;
  for(long t=-startup;t<T;t++){
    if(oscillating) for(int i=0;i<n;i++){ float q=(float)cr[i]; w[i]=base[i]*(1+depth[i]*q); double c=cr[i]*rr[i]-ci[i]*ri[i]; ci[i]=cr[i]*ri[i]+ci[i]*rr[i]; cr[i]=c; }
    if(ne&&t>=0&&t%stride==0){ fwd(S,ne,th,he); memcpy(Z+(size_t)k*ne*C,he[L],4*(size_t)ne*C); k++; }
    if(bs>0){ if(pos+bs>n){for(int i=n-1;i>0;i--){int j=next(rs)%(i+1);int q=perm[i];perm[i]=perm[j];perm[j]=q;}pos=0;}
      for(int i=0;i<bs;i++){int q=perm[pos+i];memcpy(Xb+i*d0,X+(size_t)q*d0,4*d0);yb[i]=y[q];wb[i]=w[q];} pos+=bs; grad(S,yb,bs,wb,th,lam,hb,d,g,p); }
    else grad(S,y,n,w,th,lam,h,d,g,p);
    if(opt==0) for(int q=0;q<p;q++){vel[q]=mom*vel[q]-eta*g[q]; th[q]+=vel[q];}
    else { b1*=0.9;b2*=0.999; float c1=1/(1-b1),c2=1/(1-b2); for(int q=0;q<p;q++){vel[q]=0.9f*vel[q]+0.1f*g[q]; v2[q]=0.999f*v2[q]+0.001f*g[q]*g[q]; th[q]-=eta*vel[q]*c1/(sqrtf(v2[q]*c2)+1e-6f);} } }
  fre(S,h,d); if(ne)fre(S,he,de); free(g);free(w);free(v2);free(cr);free(ci);free(rr);free(ri); if(bs>0){free(Xb);free(yb);free(wb);free(perm);} }
void predict(const float*th,const int*s,int L,int act,const float*E,int ne,float*out){ spec S={L,s,act,0}; float*h[ML+1],*d[ML+1]; alloc(S,ne,h,d,E); fwd(S,ne,th,h); memcpy(out,h[L],4*(size_t)ne*s[L]); fre(S,h,d);}
"""


def _compile():
    library, source = os.path.join(HERE, "_training.so"), os.path.join(HERE, "_training.c")
    if not os.path.exists(library) or not os.path.exists(source) or open(source).read() != SRC:
        with open(source, "w") as f:
            f.write(SRC)
        temporary = f"{library}.{os.getpid()}"
        subprocess.run(["gcc", "-O3", "-march=native", "-mprefer-vector-width=512", "-ffast-math", "-shared", "-fPIC", source, "-o", temporary, "-lm"], check=True)
        os.replace(temporary, library)
    lib = ctypes.CDLL(library)
    f, i, d = (np.ctypeslib.ndpointer(t, flags="C") for t in (np.float32, np.int32, np.float64))
    I, F, L = ctypes.c_int, ctypes.c_float, ctypes.c_long
    lib.run.argtypes = [f, f, I, i, I, I, I, f, f, d, d, L, L, I, F, F, F, I, I, ctypes.c_uint64, f, f, f, I, f]
    lib.predict.argtypes = [f, i, I, I, f, I, f]
    return lib


_lib = _compile()


def single(a):
    return np.ascontiguousarray(a, np.float32)


class Network:
    def __init__(self, X, y, hidden=(16,), classes=1, activation="tanh", step_size=0.5, momentum=0.9, weight_decay=2e-3, steps=1500, optimizer="gradient descent", batch=0, seed=0):
        self.X, self.y = single(X), single(y)
        self.n, self.inputs = self.X.shape
        self.sizes = np.array([self.inputs, *hidden, classes], np.int32)
        self.layers, self.classes = len(self.sizes) - 1, classes
        self.activation = {"tanh": 0, "relu": 1}[activation]
        self.loss = 0 if classes == 1 else 1
        self.step_size, self.momentum, self.weight_decay, self.steps = step_size, momentum, weight_decay, steps
        self.optimizer, self.batch, self.seed = {"gradient descent": 0, "adam": 1}[optimizer], batch, seed
        self.start = self.initial(seed)
        self.p = len(self.start)

    def initial(self, seed):
        """Random starting parameters: normally distributed weights and biases of zero."""
        r = np.random.default_rng(seed)
        scale = np.sqrt(2.0) if self.activation else 1.0
        parts = []
        for l, (a, b) in enumerate(zip(self.sizes[:-1], self.sizes[1:])):
            parts += [r.normal(size=a * b) * (scale if l < self.layers - 1 else 1) / np.sqrt(a), np.zeros(b)]
        return single(np.concatenate(parts))

    def _run(self, base, depth, cycles, phases, T, startup, stride, X, th, order_seed):
        full = lambda v, t=np.float32: np.ascontiguousarray(np.broadcast_to(np.asarray(v, t), (self.n,)))
        X = np.zeros((1, self.inputs), np.float32) if X is None else single(X)
        n_out = 0 if stride == 0 else len(X)
        Z = np.zeros((int(np.ceil(T / stride)), n_out * self.classes) if n_out else (1, 1), np.float32)
        th = th.copy()
        _lib.run(self.X, self.y, self.n, self.sizes, self.layers, self.activation, self.loss, full(base), full(depth), full(cycles, np.float64), full(phases, np.float64),
                 int(T), int(startup), max(1, stride), self.step_size, self.momentum, self.weight_decay, self.optimizer, self.batch, order_seed, th, np.zeros_like(th), X, n_out, Z)
        return th, Z

    def train(self, w=1.0, start=None, steps=None, order_seed=0, seed=None):
        """Parameters after ordinary training with constant weights w (a number or one value for every example)."""
        th = start if start is not None else self.start if seed is None else self.initial(seed)
        return self._run(w, 0.0, 0.0, 0.0, steps or self.steps, 0, 0, None, th, order_seed)[0]

    def tagged(self, X, cycles, phases, T, base=0.5, depth=1.0, startup=0, stride=10, start=None, order_seed=1):
        """Outputs for X during training with the weights base * (1 + depth * cos(2 pi cycles t / T + phases)), observed every stride steps."""
        return self._run(base, depth, cycles, phases, T, startup, stride, X, start, order_seed)[1]

    def out(self, th, X):
        X = single(X)
        o = np.zeros((len(X), self.classes), np.float32)
        _lib.predict(single(th), self.sizes, self.layers, self.activation, X, len(X), o)
        return o

    def gradient(self, th, w=1.0):
        """Gradient of the objective for constant weights w, from one step of gradient descent with unit step size."""
        settings = self.step_size, self.momentum, self.optimizer, self.batch
        self.step_size, self.momentum, self.optimizer, self.batch = 1.0, 0.0, 0, 0
        try:
            return th - self._run(w, 0.0, 0.0, 0.0, 1, 0, 0, None, th, 0)[0]
        finally:
            self.step_size, self.momentum, self.optimizer, self.batch = settings

    def largest_eigenvalue(self, th, w=0.5, iterations=30, h=0.02):
        """Largest eigenvalue of the Hessian of the objective at th, by power iteration on differences of gradients."""
        v = np.random.default_rng(0).normal(size=self.p).astype(np.float32)
        v /= np.linalg.norm(v)
        value = 1.0
        for _ in range(iterations):
            u = (self.gradient(th + h * v, w) - self.gradient(th - h * v, w)) / (2 * h)
            value = float(np.linalg.norm(u))
            v = u / value
        return value
