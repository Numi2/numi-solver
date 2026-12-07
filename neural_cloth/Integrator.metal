#include "ClothTypes.h"
using namespace metal;
using namespace nccloth;
struct Iteration { float energy, rms, initialRms, lastEnergy; uint accepted, fallback, tried, iteration, successful, converged;float previousRms,damping;uint usedNumerical; };
struct Receipt { float initialRms, rms, energy, minimumHeight; uint status, steps, acceptedUpdates, fallbackUpdates; float maxMotion,maxForce;uint worstNode;float pad; };

kernel void cloth_stats(device const float4* gradient [[buffer(0)]],device Iteration* iter [[buffer(1)]],
                        device const uint* pins [[buffer(2)]],constant uint& n [[buffer(3)]],
                        uint lane [[thread_index_in_simdgroup]]){
    float sum=0,sq=0;uint active=0;
    for(uint i=lane;i<n;i+=32){auto v=gradient[i];sum+=v.w;sq+=dot(v.xyz,v.xyz);active+=uint(!pins[i]);}
    float energy=simd_sum(sum);float rms=sqrt(simd_sum(sq)/float(max(1u,3*simd_sum(active))));
    if(lane==0){iter->energy=energy;iter->rms=rms;}
}
kernel void cloth_save(device Iteration* s [[buffer(0)]],device uint* count [[buffer(1)]],constant float2& tol [[buffer(2)]],uint i [[thread_position_in_grid]]){
    if(s->iteration==0){s->initialRms=s->rms;s->damping=1;}
    if(s->iteration&&!s->accepted){count[0]=0;s->damping=max(.03f,s->damping);}
    s->usedNumerical=s->fallback;
    s->lastEnergy=s->energy;s->previousRms=s->rms;
    s->converged=s->rms<=tol.x+tol.y*s->initialRms;
}
kernel void cloth_choice(device const float4* learned [[buffer(0)]],device const float4* jacobi [[buffer(1)]],
                         device float4* delta [[buffer(2)]],device const Iteration* s [[buffer(3)]],
                         constant uint& baseline [[buffer(4)]],uint i [[thread_position_in_grid]]){
    delta[i]=s->converged?float4(0):((baseline||s->fallback)?s->damping*jacobi[i]:learned[i]);
}
kernel void cloth_decide(device Iteration* s [[buffer(0)]],uint i [[thread_position_in_grid]]){
    s->accepted=isfinite(s->energy)&&s->energy<=s->lastEnergy+2.e-12f+2.e-7f*abs(s->lastEnergy);
    ++s->iteration;
    if(s->accepted){s->successful+=uint(!s->converged);s->tried+=uint(s->fallback&&!s->converged);
        s->fallback=uint(s->fallback||s->rms>.8f*s->previousRms);    if(!s->converged)s->damping=min(1.f,s->damping*1.12f);
    }else {if(s->usedNumerical)s->damping*=.5f;s->fallback=1;s->energy=s->lastEnergy;s->rms=s->previousRms;}
}
kernel void cloth_restore_iter(device float4* x [[buffer(0)]],device const float4* before [[buffer(1)]],
                               device float4* delta [[buffer(2)]],device float4* scale [[buffer(3)]],
                               device const float4* oldScale [[buffer(4)]],device const Iteration* s [[buffer(5)]],
                               uint i [[thread_position_in_grid]]){
    if(!s->accepted||s->converged){x[i]=before[i];delta[i]=0;}
    if(i==0&&(!s->accepted||s->usedNumerical||s->converged))scale[0]=oldScale[0];
}
kernel void cloth_accept_step(device const float4* x [[buffer(0)]],device const float4* old [[buffer(1)]],
                              device const Iteration* s [[buffer(2)]],device uint* status [[buffer(3)]],
                              device Receipt* out [[buffer(4)]],device const float4* gradient [[buffer(5)]],constant float4& spec [[buffer(6)]],uint lane [[thread_index_in_simdgroup]]){
    uint n=uint(spec.x);float low=INFINITY,motion=0,maximum=0;uint node=0;
    for(uint i=lane;i<n;i+=32){low=min(low,x[i].z);motion=max(motion,length(x[i].xyz-old[i].xyz));
        float f=length(gradient[i].xyz);if(f>maximum){node=i;maximum=f;}}
    motion=simd_max(motion);float fmax=simd_max(maximum);node=simd_min(maximum==fmax?node:0xffffffffu);
    low=simd_min(low);
    if(lane==0){
        uint bad=status[0];
        if(!isfinite(s->energy)||!isfinite(s->rms)||!isfinite(low))bad|=16;
        if(s->rms>spec.y+spec.z*s->initialRms)bad|=32;
        status[0]=bad;out->status=bad;out->initialRms=s->initialRms;out->rms=s->rms;
        out->maxMotion=motion;out->maxForce=fmax;out->worstNode=node;out->energy=s->energy;out->minimumHeight=low;
        out->fallbackUpdates=s->tried;out->acceptedUpdates=s->successful;
    }
}
kernel void cloth_commit_step(device const float4* x [[buffer(0)]],device float4* old [[buffer(1)]],
                              device float4* vel [[buffer(2)]],device const uint* status [[buffer(3)]],
                              device Receipt* receipt [[buffer(4)]],constant Config& c [[buffer(5)]],uint i [[thread_position_in_grid]]){
    if(i==0){receipt->status=status[0];receipt->steps+=uint(status[0]==0);}
    if(status[0]==0){vel[i]=float4((x[i].xyz-old[i].xyz)/c.material.x,0);old[i]=x[i];}
}
kernel void cloth_commit_history(device const float4* candidateG [[buffer(0)]],device const float4* candidateD [[buffer(1)]],
                                 device const float4* candidateS [[buffer(2)]],device float4* g [[buffer(3)]],
                                 device float4* d [[buffer(4)]],device float4* s [[buffer(5)]],
                                 device const uint* status [[buffer(6)]],uint i [[thread_position_in_grid]]){
    if(status[0]==0){g[i]=candidateG[i];d[i]=candidateD[i];if(i==0)s[0]=candidateS[0];}
}

kernel void cloth_predict(device const float4* velocity [[buffer(0)]],device float4* step [[buffer(1)]],
                          constant Config& c [[buffer(2)]],uint i [[thread_position_in_grid]]){
    float dt=c.material.x;step[i]=float4(dt*velocity[i].xyz+float3(0,0,dt*dt*c.world.y),0);
}

kernel void cloth_copy_if(device const uint* from [[buffer(0)]],device uint* to [[buffer(1)]],
                device const uint* mask [[buffer(2)]],constant uint& index [[buffer(3)]],uint i [[thread_position_in_grid]]){
    if(mask[index])to[i]=from[i];
}
kernel void cloth_restore_count(device const Receipt* checkpoint [[buffer(0)]],device Receipt* r [[buffer(1)]],
                device const uint* status [[buffer(2)]],uint i [[thread_position_in_grid]]){
    if(status[0]){r->steps=checkpoint->steps;r->status=status[0];}
}

kernel void cloth_keep_gradient(device const float4* trial [[buffer(0)]],device float4* g [[buffer(1)]],
                   device const Iteration* iter [[buffer(2)]],uint i [[thread_position_in_grid]]){
    if(iter->accepted && !iter->converged)g[i]=trial[i];
}

kernel void cloth_repair_history(device const float4* x [[buffer(0)]],device const float4* before [[buffer(1)]],
                      device const float4* initialGradient [[buffer(2)]],device float4* applied [[buffer(3)]],
                      device float4* previous [[buffer(4)]],device const uint* repaired [[buffer(5)]],uint i [[thread_position_in_grid]]){
    if(repaired[0]){applied[i]=float4(x[i].xyz-before[i].xyz,0);previous[i]=initialGradient[i];}
}

kernel void cloth_checkpoint_physical(device float4* x [[buffer(0)]],device float4* v [[buffer(1)]],
        device Receipt* r [[buffer(2)]],device const float4* initialX [[buffer(3)]],
        device const float4* initialV [[buffer(4)]],device const Receipt* initialR [[buffer(5)]],
        device float4* savedX [[buffer(6)]],device float4* savedV [[buffer(7)]],device Receipt* savedR [[buffer(8)]],
        device const uint* masks [[buffer(9)]],constant uint& index [[buffer(10)]],uint i [[thread_position_in_grid]]){
    if(masks[index]){
        x[i]=initialX[i];v[i]=initialV[i];
        if(i==0)*r=*initialR;
    }
    savedX[i]=x[i];savedV[i]=v[i];if(i==0)*savedR=*r;
}
kernel void cloth_restore_physical(device float4* x [[buffer(0)]],device float4* v [[buffer(1)]],
        device Receipt* r [[buffer(2)]],device const float4* savedX [[buffer(3)]],
        device const float4* savedV [[buffer(4)]],device const Receipt* savedR [[buffer(5)]],
        device const uint* status [[buffer(6)]],uint i [[thread_position_in_grid]]){
    if(status[0]){
        x[i]=savedX[i];v[i]=savedV[i];
        if(i==0){r->steps=savedR->steps;r->status=status[0];}
    }
}
