#include "ContactTerms.metalh"
using namespace metal;
using namespace nccloth;

kernel void cloth_pad_terms(device const float4* x [[buffer(0)]],device const float4* old [[buffer(1)]],
                     device const Element* elements [[buffer(2)]],device const PadMotion* pads [[buffer(3)]],
                     device float4* parts [[buffer(4)]],device PadResult* wrench [[buffer(5)]],
                     constant Config& cfg [[buffer(6)]],uint face [[thread_position_in_grid]]){
    uint3 v=elements[face].nodes.xyz;
    for(uint j=0;j<2;++j){
        uint k=6*face+3*j;parts[k]=parts[k+1]=parts[k+2]=float4(0);wrench[face*2+j]={};
        PadMotion p=pads[j];if(!p.properties.z)continue;
        float3 cur[3],was[3];
        for(uint a=0;a<3;++a){cur[a]=x[v[a]].xyz;was[a]=old[v[a]].xyz;}
        PadTerm t=padTerm(p,cur,was,cfg);
        for(uint a=0;a<3;++a)parts[k+a]=float4(-t.nowWeights[a+1]*t.normalForce-t.oldWeights[a+1]*t.frictionForce,a==0?t.energy:0);
        wrench[face*2+j]={float4(t.normalForce+t.frictionForce,0),float4(cross(t.normalPoint-p.bodyOrigin.xyz,t.normalForce)
                          +cross(t.frictionPoint-p.bodyOrigin.xyz,t.frictionForce),0)};
    }
}
kernel void cloth_sum_reactions(device const PadResult* wrench [[buffer(0)]],device PadResult* sums [[buffer(1)]],
                        constant Config& cfg [[buffer(2)]],uint lane [[thread_index_in_simdgroup]],
                        uint pad [[threadgroup_position_in_grid]]){
    float3 f=0,t=0;for(uint i=lane;i<cfg.counts.y;i+=32){PadResult w=wrench[2*i+pad];f+=w.force.xyz;t+=w.torque.xyz;}
    f=simd_sum(f);t=simd_sum(t);if(lane==0)sums[pad]={float4(f,0),float4(t,0)};
}
// Distance to a moving closed convex feature is Lipschitz with respect to
// its largest relative endpoint velocity. Conservative advancement either
// certifies the whole segment or rejects it (including an exhausted budget).
kernel void cloth_pad_sweep(device const float4* old [[buffer(0)]],device const float4* x [[buffer(1)]],
                       device const Element* e [[buffer(2)]],device const PadMotion* pads [[buffer(3)]],
                       device atomic_uint* status [[buffer(4)]],constant Config& cfg [[buffer(5)]],
                       uint f [[thread_position_in_grid]]){
    uint3 v=e[f].nodes.xyz;
    for(uint j=0;j<2;++j){
        auto p=pads[j];if(!p.properties.z)continue;
        float3 a[3],d[3];float speed=0;
        for(uint k=0;k<3;++k){a[k]=old[v[k]].xyz-p.start.xyz;
            d[k]=x[v[k]].xyz-old[v[k]].xyz-(p.end.xyz-p.start.xyz);speed=max(speed,length(d[k]));}
        float t=0;bool valid=false;
        for(uint k=0;k<64;++k){
            auto s=vertexTriangle(float3(0),a[0]+t*d[0],a[1]+t*d[1],a[2]+t*d[2]);
            float gap=length(s.difference)-max(p.start.w,p.end.w)-2.e-7f;
            if(!(gap>0))break;
            if(gap>=(1-t)*speed){valid=true;break;}
            t+=.9f*gap/speed;
        }
        if(!valid)atomic_fetch_or_explicit(status,64u,memory_order_relaxed);
    }
}
