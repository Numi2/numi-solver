#include "ContactTerms.metalh"
using namespace metal;
using namespace nccloth;

// Every solver trial stays inside the per-node motion cap. Include the largest
// finite-difference probe and coordinate roundoff at the edge of that ball.
kernel void cloth_pad_mask(device const float4 *old [[buffer(0)]],device const Element *elements [[buffer(1)]],
                           device const PadMotion *pads [[buffer(2)]],device PadCandidates *mask [[buffer(3)]],
                           constant Config &c [[buffer(4)]],uint face [[thread_position_in_grid]]){
    uint3 ids=elements[face].nodes.xyz;
    float3 a=old[ids.x].xyz,b=old[ids.y].xyz,d=old[ids.z].xyz;
    float3 lo=min(a,min(b,d)),hi=max(a,max(b,d));
    uint bits=0;
    for(uint j=0;j<2;++j){
        PadMotion p=pads[j];
        if(!p.properties.z)continue;
        float3 low=min(p.start.xyz,p.end.xyz),high=max(p.start.xyz,p.end.xyz);
        float3 magnitude=max(max(abs(lo),abs(hi)),max(abs(low),abs(high)));
        float skin=p.properties.w>0?p.properties.w:c.material.y;
        float3 span=c.world.z+max(p.start.w,p.end.w)+skin+0.0001f+8.f*FLT_EPSILON*max(1.f,magnitude);
        if(all(low<=hi+span)&&all(high>=lo-span)){
            bits|=1u<<j;
            mask[face].prior[j]=vertexTriangle(p.start.xyz,a,b,d);
        }
    }
    mask[face].bits=bits;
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
        // The entire linear sweep is inside the convex hull of its six endpoint
        // vertices in the moving pad frame. A separated axis certifies the interval.
        float3 lo=min(min(a[0],a[0]+d[0]),min(min(a[1],a[1]+d[1]),min(a[2],a[2]+d[2])));
        float3 hi=max(max(a[0],a[0]+d[0]),max(max(a[1],a[1]+d[1]),max(a[2],a[2]+d[2])));
        float3 scale=max(max(abs(lo),abs(hi)),max(abs(p.start.xyz),abs(p.end.xyz)));
        float3 bound=max(p.start.w,p.end.w)+2.e-7f+16.f*FLT_EPSILON*max(1.f,scale);
        if(any(lo>bound) || any(hi< -bound))continue;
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
