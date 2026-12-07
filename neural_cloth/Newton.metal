#include "LocalObjective.metalh"
// Matrix-free, damped Newton-CG rescue. Every indirect dispatch is empty on
// a successful primary solve. The line search uses the same total potential.
struct NewtonState{uint run,active,accepted,pass; float rz,nextRz,h,alpha,energy,rms,lastEnergy,pad;};
struct Krylov{float4 r,p,d,hp;};
#include "Tangent.metalh"
kernel void cloth_newton_begin(device const uint* status [[buffer(0)]],device uint* args [[buffer(1)]],
     device NewtonState* s [[buffer(2)]],device uint* repaired [[buffer(3)]],device const uint* contacts [[buffer(4)]],constant uint4& sizes [[buffer(5)]],uint id [[thread_position_in_grid]]){
    uint run=status[0]==32;*s=NewtonState{};s->run=run;repaired[0]=run;
    uint elementGroups=((sizes.y/12)+31)/32;
    uint groups[11]={(sizes.x+sizes.w-1)/sizes.w,(sizes.x+63)/64,1,(sizes.y+63)/64,(sizes.z+63)/64,
                    (sizes.x+sizes.w-1)/sizes.w,(sizes.x+63)/64,1,elementGroups,elementGroups,contacts[1]};
    for (uint k=0;k<11;++k) { args[k*3]=run ? groups[k] : 0; args[k*3+1]=args[k*3+2]=1; }

}
// A global Newton probe shares each element configuration across all its
// incident nodes. Evaluate it once, then reproduce the original ordered sum.
kernel void cloth_field_elements(device const float4* x [[buffer(0)]],device const float4* old [[buffer(1)]],
        device const Element* elements [[buffer(2)]],device const PadMotion* pads [[buffer(3)]],
        device const PadCandidates* mask [[buffer(4)]],device float4* elastic [[buffer(5)]],
        device float4* padTerms [[buffer(6)]],device const NewtonState* s [[buffer(7)]],
        constant Config& c [[buffer(8)]],constant uint& phase [[buffer(9)]],uint i [[thread_position_in_grid]]){
    if(i>=c.counts.w||!s->run||(phase==1&&!s->active)||(phase==2&&s->accepted))return;
    Element e=elements[i];bool tri=i<c.counts.y;
    float3 v[4],was[4];
    for(uint k=0;k<(tri?3u:4u);++k){v[k]=x[e.nodes[k]].xyz;was[k]=old[e.nodes[k]].xyz;}
    auto variation=tri?membrane(e,v[0],v[1],v[2]):bending(e,v[0],v[1],v[2],v[3]);
    for(uint k=0;k<(tri?3u:4u);++k)elastic[4*i+k]=float4(variation.g[k],variation.valid?variation.energy:NAN);
    if(tri && mask[i].bits)for(uint j=0;j<2;++j){
        if(!(mask[i].bits & (1u<<j)))continue;
        auto t=padTerm(pads[j],v,was,c,mask[i].prior[j]);
        for(uint k=0;k<3;++k)
            padTerms[6*i+3*j+k]=float4(t.nowWeights[k+1]*t.normalForce+t.oldWeights[k+1]*t.frictionForce,t.energy);
    }
}
kernel void cloth_newton_field(device const float4* x [[buffer(0)]],device const float4* old [[buffer(1)]],
    device const float4* vel [[buffer(2)]],device const Element* elements [[buffer(3)]],
    device const uint* offsets [[buffer(4)]],device const uint* entries [[buffer(5)]],
    device const PadMotion* pads [[buffer(6)]],device const Pair* pairs [[buffer(7)]],device const uint* slots [[buffer(8)]],
    device const uint* incidence [[buffer(9)]],device const uint* degrees [[buffer(10)]],
    device const uint* pins [[buffer(11)]],device float4* g [[buffer(12)]],constant Config& c [[buffer(13)]],
    device const NewtonState* state [[buffer(14)]],constant uint& phase [[buffer(15)]],device const PadCandidates* padMask [[buffer(16)]],
    device const float4* elastic [[buffer(17)]], device const float4* padTerms [[buffer(18)]],
    uint id [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
    if((phase==1 && !state->active)||(phase==2 && state->accepted))return;
    uint i=id/32;if(i>=c.counts.x)return;
    LocalObjective obj={x,old,vel,elements,offsets,entries,pads,pairs,slots,incidence,degrees,padMask};
    float4 v=localVariation<true>(obj,i,x[i].xyz,c,lane,true,elastic,padTerms,phase==3);
    if(pins[i])v.xyz=0;if(x[i].z<=c.world.x+1.2e-6f)v.z=min(0.f,v.z);
    if(lane==0)g[i]=v;
}
kernel void cloth_cg_init(device const float4* g [[buffer(0)]],device const float3x3* inv [[buffer(1)]],
                         device Krylov* cg [[buffer(2)]],constant uint& n [[buffer(3)]],
                         device const float4* candidate [[buffer(4)]],device float4* lastPosition [[buffer(5)]],
                         uint i [[thread_position_in_grid]]){
    if(i>=n)return;lastPosition[i]=candidate[i];float3 r=-g[i].xyz;cg[i]={float4(r,0),float4(inv[i]*r,0),float4(0),float4(0)};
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
template<typename Probe, typename Direction, typename State>
inline void updateKrylov(device const float4* g,Probe probe,
     Direction cg,State s,device const float4* old,
     device const float3x3* inv,constant Config& c,uint cached,uint lane){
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
kernel void cloth_cg_update(device const float4* g [[buffer(0)]],device const float4* probe [[buffer(1)]],
     device Krylov* cg [[buffer(2)]],device NewtonState* s [[buffer(3)]],device const float4* old [[buffer(4)]],
     device const float3x3* inv [[buffer(5)]],constant Config& c [[buffer(6)]],constant uint& cached [[buffer(7)]],uint lane [[thread_index_in_simdgroup]]){updateKrylov(g,probe,cg,s,old,inv,c,cached,lane);}

// For a small coupled sheet, the complete Krylov direction fits in one group.
// Keep the reference SIMD reduction order across each sparse row and dot product.
inline float4 newtonTrialPoint(float4 x,float3 old,float3 correction,float scale,constant Config& c){
    float3 v=x.xyz+scale*correction,from=v-old;
    float len=length(from);
    if(len>c.world.z)v=old+c.world.z*from/len;
    v.z=max(c.world.x+1.e-6f,v.z);
    return float4(v,x.w);
}
kernel void cloth_krylov_group(device const float4* x [[buffer(0)]],device const float4* old [[buffer(1)]],
        device const uint* neighbours [[buffer(2)]],device const uint* offsets [[buffer(3)]],device const PairResult* blocks [[buffer(4)]],
        device const Pair* pairs [[buffer(5)]],device const uint* slots [[buffer(6)]],device const uint* incidence [[buffer(7)]],
        device const uint* degrees [[buffer(8)]],device const uint* pins [[buffer(9)]],device Krylov* cg [[buffer(10)]],
        device const float4* matrix [[buffer(11)]],device NewtonState* s [[buffer(12)]],device float4* lastPosition [[buffer(13)]],
        device const float4* g [[buffer(14)]],constant Config& c [[buffer(15)]],
    device const float3x3* inv [[buffer(16)]],constant uint& iterations [[buffer(17)]],device float4* firstTrial [[buffer(18)]],
    uint wave [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]],
    uint waves [[simdgroups_per_threadgroup]]) {
    // SIMD group zero owns four consecutive stripes. Preserve the original dot
    // product order while keeping each lane's preconditioner and state private.
    constexpr uint stripes=4;
    threadgroup packed_float3 directions[128];
    threadgroup float4 localProduct[128];
    threadgroup NewtonState state;
    float3 correction[stripes],residual[stripes];
    float3x3 inverse[stripes];
    float damping[stripes];
    if(wave==0){
        float rz=0,energy=0;
        #pragma unroll
        for(uint stripe=0;stripe<stripes;++stripe){
            uint i=lane+32*stripe;
            if(i<c.counts.x){
                lastPosition[i]=x[i];
                correction[stripe]=0;
                residual[stripe]=-g[i].xyz;
                inverse[stripe]=inv[i];
                float3 p=inverse[stripe]*residual[stripe];
                directions[i]=packed_float3(p);
                damping[stripe]=.06f*old[i].w/(c.material.x*c.material.x);
                rz+=dot(residual[stripe],p);
                energy+=g[i].w;
            }
        }
        rz=simd_sum(rz);energy=simd_sum(energy);
        if(lane==0){
            state=*s;state.rz=rz;state.active=uint(rz>1.e-24f);
            state.lastEnergy=energy;state.accepted=0;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint j=0;j<iterations;++j){
        if(!state.active)break;
        for(uint i=wave;i<c.counts.x;i+=waves)
            tangentRow(x,old,neighbours,offsets,blocks,pairs,slots,incidence,degrees,pins,directions,matrix,localProduct,g,c,i,lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(wave==0){
            float denom=0,rz=0,previous=state.rz;
            #pragma unroll
            for(uint stripe=0;stripe<stripes;++stripe){
                uint i=lane+32*stripe;
                if(i<c.counts.x){
                    float3 p=float3(directions[i]);
                    float3 hp=localProduct[i].xyz+damping[stripe]*p;
                    localProduct[i]=float4(hp,0);
                    denom+=dot(hp,p);
                }
            }
            denom=simd_sum(denom);
            if(denom>1.e-20f){
                float alpha=previous/denom;
                #pragma unroll
                for(uint stripe=0;stripe<stripes;++stripe){
                    uint i=lane+32*stripe;
                    if(i<c.counts.x){
                        correction[stripe]+=alpha*float3(directions[i]);
                        residual[stripe]-=alpha*localProduct[i].xyz;
                        float3 z=inverse[stripe]*residual[stripe];
                        localProduct[i]=float4(z,0);
                        rz+=dot(residual[stripe],z);
                    }
                }
                rz=simd_sum(rz);
                float beta=rz/max(previous,1.e-24f);
                #pragma unroll
                for(uint stripe=0;stripe<stripes;++stripe){
                    uint i=lane+32*stripe;
                    if(i<c.counts.x){
                        directions[i]=packed_float3(localProduct[i].xyz+beta*float3(directions[i]));
                    }
                }
                if(lane==0){state.rz=rz;if(rz<=1.e-24f)state.active=0;}
            }else if(lane==0){state.active=0;state.alpha=0;}
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if(wave==0){
        #pragma unroll
        for(uint stripe=0;stripe<stripes;++stripe){
            uint i=lane+32*stripe;
            if(i<c.counts.x){
                cg[i].d=float4(correction[stripe],0);
                firstTrial[i]=newtonTrialPoint(x[i],old[i].xyz,correction[stripe],1.f,c);
            }
        }
        if(lane==0)*s=state;
    }
}

kernel void cloth_newton_trial(device const float4* x [[buffer(0)]],device const float4* old [[buffer(1)]],device const Krylov* cg [[buffer(2)]],
       device float4* trial [[buffer(3)]],constant Config& c [[buffer(4)]],constant float& scale [[buffer(5)]],
       device const NewtonState* s [[buffer(6)]],uint i [[thread_position_in_grid]]){
    if(i>=c.counts.x||s->accepted)return;
    trial[i]=newtonTrialPoint(x[i],old[i].xyz,cg[i].d.xyz,scale,c);
}
kernel void cloth_newton_line(device const float4* trial [[buffer(0)]],device const float4* grad [[buffer(1)]],
           device float4* x [[buffer(2)]],device NewtonState* s [[buffer(3)]],device const uint* pins [[buffer(4)]],
           constant uint& n [[buffer(5)]],device uint* args [[buffer(6)]],device float4* acceptedGradient [[buffer(7)]],uint lane [[thread_index_in_simdgroup]]){
    if(!s->run||s->accepted)return;float E=0,sq=0;uint free=0;
    for(uint i=lane;i<n;i+=32){E+=grad[i].w;sq+=dot(grad[i].xyz,grad[i].xyz);free+=pins[i]==0;}
    E=simd_sum(E);sq=simd_sum(sq);free=simd_sum(free);
    if(E<=s->lastEnergy+1.e-12f && isfinite(sq)){
        for(uint i=lane;i<n;i+=32){x[i]=trial[i];acceptedGradient[i]=grad[i];}
        if(lane==0){s->rms=sqrt(sq/max(1.f,float(3*free)));s->accepted=1;args[15]=args[18]=args[21]=args[27]=0;}
    }
}
kernel void cloth_newton_done(device NewtonState* s [[buffer(0)]],device uint* args [[buffer(1)]],device uint* status [[buffer(2)]],
            device const float* receipt [[buffer(3)]],constant float2& tol [[buffer(4)]],uint i [[thread_position_in_grid]]){
    if(s->run&&s->accepted&&s->rms<=tol.x+tol.y*receipt[0]){s->run=0;s->active=0;status[0]=0;for(uint i=0;i<11;++i)args[i*3]=0;}
    args[15]=args[0];args[18]=args[3];args[21]=args[6];args[27]=args[24];
}
