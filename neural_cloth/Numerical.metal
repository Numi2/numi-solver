#include "ClothTypes.h"
using namespace metal;
using namespace nccloth;
constant uint maxHistory=5;

// A fixed-memory L-BFGS direction for the same constrained objective. One
// SIMD group performs the dot products in a stable order without CPU reads.
kernel void cloth_lbfgs(device const float4* g [[buffer(0)]],device const float4* previous [[buffer(1)]],
                        device const float4* displacement [[buffer(2)]],device const float3x3* invK [[buffer(3)]],
                        device float4* work [[buffer(4)]],device float4* s [[buffer(5)]],
                        device float4* y [[buffer(6)]],device uint* count [[buffer(7)]],
                        constant uint2& spec [[buffer(8)]],uint lane [[thread_index_in_simdgroup]]){
    uint n=spec.x,h=spec.y?count[0]:0;
    if(spec.y){
        float sy=0,yy=0,ss=0;
        for(uint i=lane;i<n;i+=32){float3 d=displacement[i].xyz,dg=g[i].xyz-previous[i].xyz;
            sy+=dot(d,dg);yy+=dot(dg,dg);ss+=dot(d,d);}
        sy=simd_sum(sy);yy=simd_sum(yy);ss=simd_sum(ss);
        if(sy>1.e-8f*sqrt(yy*ss)&&sy>1.e-20f){
            uint k=(h%maxHistory)*n;
            for(uint i=lane;i<n;i+=32){s[k+i]=displacement[i];y[k+i]=float4(g[i].xyz-previous[i].xyz,0);}
            ++h;
        }
    }
    if(lane==0)count[0]=h;
    for(uint i=lane;i<n;i+=32)work[i]=float4(g[i].xyz,0);
    float alpha[5],rho[5],gamma=1;
    uint size=min(h,maxHistory);
    for(uint j=0;j<size;++j){
        uint k=((h-1-j)%maxHistory)*n;
        float sy=0,sq=0,yhy=0;
        for(uint i=lane;i<n;i+=32){float3 sv=s[k+i].xyz,yv=y[k+i].xyz;
            sy+=dot(sv,yv);sq+=dot(sv,work[i].xyz);if(j==0)yhy+=dot(yv,invK[i]*yv);}
        sy=simd_sum(sy);rho[j]=1.f/sy;alpha[j]=simd_sum(sq)*rho[j];
        if(j==0)gamma=clamp(sy/max(simd_sum(yhy),1.e-30f),.02f,4.f);
        for(uint i=lane;i<n;i+=32)work[i].xyz-=alpha[j]*y[k+i].xyz;
    }
    for(uint i=lane;i<n;i+=32)work[i].xyz=gamma*(invK[i]*work[i].xyz);
    for(uint j=size;j>0;--j){uint l=j-1,k=((h-1-l)%maxHistory)*n;float v=0;
        for(uint i=lane;i<n;i+=32)v+=dot(y[k+i].xyz,work[i].xyz);
        float a=alpha[l]-rho[l]*simd_sum(v);
        for(uint i=lane;i<n;i+=32)work[i].xyz+=a*s[k+i].xyz;
    }
    for(uint i=lane;i<n;i+=32)work[i].xyz=-work[i].xyz;
}
