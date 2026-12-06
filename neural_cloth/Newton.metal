#include "LocalObjective.metalh"
// Matrix-free, damped Newton-CG rescue. Every indirect dispatch is empty on
// a successful primary solve. The line search uses the same total potential.
struct NewtonState{uint run,active,accepted,pass; float rz,nextRz,h,alpha,energy,rms,lastEnergy,pad;};
struct Krylov{float4 r,p,d,hp;};
#include "Tangent.metalh"
kernel void cloth_newton_begin(device const uint* status [[buffer(0)]],device uint* args [[buffer(1)]],
     device NewtonState* s [[buffer(2)]],device uint* repaired [[buffer(3)]],constant uint& n [[buffer(4)]],uint id [[thread_position_in_grid]]){
    uint run=status[0]==32;*s=NewtonState{};s->run=run;repaired[0]=run;
    args[0]=run?(n+3)/4:0;args[1]=1;args[2]=1;args[3]=run?(n+63)/64:0;args[4]=1;args[5]=1;
}
kernel void cloth_newton_field(device const float4* x [[buffer(0)]],device const float4* old [[buffer(1)]],
    device const float4* vel [[buffer(2)]],device const Element* elements [[buffer(3)]],
    device const uint* offsets [[buffer(4)]],device const uint* entries [[buffer(5)]],
    device const PadMotion* pads [[buffer(6)]],device const Pair* pairs [[buffer(7)]],device const uint* slots [[buffer(8)]],
    device const uint* incidence [[buffer(9)]],device const uint* degrees [[buffer(10)]],
    device const uint* pins [[buffer(11)]],device float4* g [[buffer(12)]],constant Config& c [[buffer(13)]],
    device const NewtonState* state [[buffer(14)]],constant uint& phase [[buffer(15)]],
    uint id [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
    if((phase==1 && !state->active)||(phase==2 && state->accepted))return;
    uint i=id/32;if(i>=c.counts.x)return;
    LocalObjective obj={x,old,vel,elements,offsets,entries,pads,pairs,slots,incidence,degrees};
    float4 v=localVariation(obj,i,x[i].xyz,c,lane,true);
    if(pins[i])v.xyz=0;if(x[i].z<=c.world.x+1.2e-6f)v.z=min(0.f,v.z);
    if(lane==0)g[i]=v;
}
kernel void cloth_cg_init(device const float4* g [[buffer(0)]],device const float3x3* inv [[buffer(1)]],
                         device Krylov* cg [[buffer(2)]],constant uint& n [[buffer(3)]],uint i [[thread_position_in_grid]]){
    if(i>=n)return;float3 r=-g[i].xyz;cg[i]={float4(r,0),float4(inv[i]*r,0),float4(0),float4(0)};
}
// Cached products act on the direction directly. Initialize the reduction once
// per Newton iterate; no perturbation points or probe scales are needed.
kernel void cloth_cg_start(device const Krylov* cg [[buffer(0)]],device NewtonState* s [[buffer(1)]],
        device const float4* g [[buffer(2)]],constant uint& n [[buffer(3)]],uint lane [[thread_index_in_simdgroup]]){
    if(!s->run)return;
    float rz=0,E=0;
    for(uint i=lane;i<n;i+=32){rz+=dot(cg[i].r.xyz,cg[i].p.xyz);E+=g[i].w;}
    rz=simd_sum(rz);E=simd_sum(E);
    if(lane==0){s->rz=rz;s->active=uint(rz>1.e-24f);s->lastEnergy=E;s->accepted=0;}
}
// A SIMD group owns each Krylov reduction. Consume its scalars in-register
// before publishing the probe, avoiding a second dispatch and global barrier.
kernel void cloth_cg_probe(device const Krylov* cg [[buffer(0)]],device NewtonState* s [[buffer(1)]],
        device const float4* g [[buffer(2)]],device const float4* x [[buffer(3)]],
        device float4* trial [[buffer(4)]],constant uint2& spec [[buffer(5)]],uint lane [[thread_index_in_simdgroup]]){
    if(!s->run)return;
    float maxP=0,rz=0,E=0;
    for(uint i=lane;i<spec.x;i+=32){
        maxP=max(maxP,length(cg[i].p.xyz));
        if(spec.y==0){rz+=dot(cg[i].r.xyz,cg[i].p.xyz);E+=g[i].w;}
    }
    maxP=simd_max(maxP);rz=simd_sum(rz);E=simd_sum(E);
    float h=3.e-6f/max(1.e-12f,maxP);
    if(lane==0){
        s->h=h;
        if(spec.y==0){s->rz=rz;s->active=uint(rz>1.e-24f);s->lastEnergy=E;s->accepted=0;}
    }
    for(uint i=lane;i<spec.x;i+=32)trial[i]=float4(x[i].xyz+h*cg[i].p.xyz,x[i].w);
}
kernel void cloth_cg_update(device const float4* g [[buffer(0)]],device const float4* probe [[buffer(1)]],
     device Krylov* cg [[buffer(2)]],device NewtonState* s [[buffer(3)]],device const float4* old [[buffer(4)]],
     device const float3x3* inv [[buffer(5)]],constant Config& c [[buffer(6)]],constant uint& cached [[buffer(7)]],uint lane [[thread_index_in_simdgroup]]){
    if(!s->active)return;
    float denom=0,rz=0,previous=s->rz;
    for(uint i=lane;i<c.counts.x;i+=32){
        float3 hp=(cached?probe[i].xyz:(probe[i].xyz-g[i].xyz)/s->h)+(.06f*old[i].w/(c.material.x*c.material.x))*cg[i].p.xyz;
        cg[i].hp=float4(hp,0);denom+=dot(hp,cg[i].p.xyz);
    }
    denom=simd_sum(denom);
    if(!(denom>1.e-20f)){if(lane==0){s->active=0;s->alpha=0;}return;}
    float alpha=previous/denom;
    for(uint i=lane;i<c.counts.x;i+=32){
        cg[i].d.xyz+=alpha*cg[i].p.xyz;cg[i].r.xyz-=alpha*cg[i].hp.xyz;
        float3 z=inv[i]*cg[i].r.xyz;cg[i].hp=float4(z,0);rz+=dot(cg[i].r.xyz,z);
    }
    rz=simd_sum(rz);float beta=rz/max(previous,1.e-24f);
    for(uint i=lane;i<c.counts.x;i+=32)cg[i].p.xyz=cg[i].hp.xyz+beta*cg[i].p.xyz;
    if(lane==0){s->rz=rz;if(rz<=1.e-24f)s->active=0;}
}
kernel void cloth_newton_trial(device const float4* x [[buffer(0)]],device const float4* old [[buffer(1)]],device const Krylov* cg [[buffer(2)]],
       device float4* trial [[buffer(3)]],constant Config& c [[buffer(4)]],constant float& scale [[buffer(5)]],
       device const NewtonState* s [[buffer(6)]],uint i [[thread_position_in_grid]]){
    if(i>=c.counts.x||s->accepted)return;
    float3 v=x[i].xyz+scale*cg[i].d.xyz,from=v-old[i].xyz;float len=length(from);
    if(len>c.world.z)v=old[i].xyz+c.world.z*from/len;v.z=max(c.world.x+1.e-6f,v.z);trial[i]=float4(v,x[i].w);
}
kernel void cloth_newton_line(device const float4* trial [[buffer(0)]],device const float4* grad [[buffer(1)]],
           device float4* x [[buffer(2)]],device NewtonState* s [[buffer(3)]],device const uint* pins [[buffer(4)]],
           constant uint& n [[buffer(5)]],uint lane [[thread_index_in_simdgroup]]){
    if(!s->run||s->accepted)return;float E=0,sq=0;uint free=0;
    for(uint i=lane;i<n;i+=32){E+=grad[i].w;sq+=dot(grad[i].xyz,grad[i].xyz);free+=pins[i]==0;}
    E=simd_sum(E);sq=simd_sum(sq);free=simd_sum(free);
    if(E<=s->lastEnergy+1.e-12f && isfinite(sq)){
        for(uint i=lane;i<n;i+=32)x[i]=trial[i];
        if(lane==0){s->rms=sqrt(sq/max(1.f,float(3*free)));s->accepted=1;}
    }
}
kernel void cloth_newton_done(device NewtonState* s [[buffer(0)]],device uint* args [[buffer(1)]],device uint* status [[buffer(2)]],
            device const float* receipt [[buffer(3)]],constant float2& tol [[buffer(4)]],uint i [[thread_position_in_grid]]){
    if(s->run&&s->accepted&&s->rms<=tol.x+tol.y*receipt[0]){s->run=0;s->active=0;status[0]=0;args[0]=0;args[3]=0;}
}
