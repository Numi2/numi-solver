#include "LocalObjective.metalh"
inline float3 descend(thread const LocalObjective& obj,uint i,constant Config& c,uint lane,float3 start,float4 v,float3x3 H){
    H=.5f*(H+transpose(H));float3 g=v.xyz;
    if(start.z<c.world.x+1.2e-6f && g.z>0){g.z=0;H[0].z=0;H[1].z=0;H[2]=float3(0,0,1);}
    float3 dir=0;float shift=0;
    for(uint attempt=0;attempt<7;++attempt){
        float3x3 K=H+float3x3(shift);float3 a=cross(K[1],K[2]),b=cross(K[2],K[0]),d=cross(K[0],K[1]);
        float det=dot(K[0],a);
        if(det>0&&K[0].x>0&&K[0].x*K[1].y>K[0].y*K[0].y){
            dir=-(transpose(float3x3(a,b,d))*g)/det;if(all(isfinite(dir))&&dot(dir,g)<0)break;}
        dir=-g/max(1.f,max(abs(H[0].x),max(abs(H[1].y),abs(H[2].z))));
        shift=shift==0?1:shift*5;
    }
    for(uint attempt=0;attempt<10;++attempt){
        float3 point=start+dir,from=point-obj.old[i].xyz;float size=length(from);
        if(size>c.world.z)point=obj.old[i].xyz+from*c.world.z/size;point.z=max(c.world.x+1.e-6f,point.z);
        auto t=localVariation(obj,i,point,c,lane);
        if(all(isfinite(t)) && t.w<=v.w+1.e-11f+1.e-7f*abs(v.w))return point;
        dir*=.5f;
    }
    return start;
}
inline float3 vertexUpdate(thread const LocalObjective& obj,uint i,constant Config& c,uint lane){
    float3 start=obj.x[i].xyz;float4 v=localVariation(obj,i,start,c,lane);
    if(dot(v.xyz,v.xyz)<1.e-9f)return start;
    float3x3 H;float eps=8.e-6f;
    for(uint k=0;k<3;++k){
        float3 e=0;e[k]=eps;
        H[k]=(localVariation(obj,i,start+e,c,lane).xyz-localVariation(obj,i,start-e,c,lane).xyz)/(2*eps);
    }
    return descend(obj,i,c,lane,start,v,H);
}
kernel void cloth_vertex_descent(device float4* x [[buffer(0)]],device const float4* old [[buffer(1)]],
    device const float4* vel [[buffer(2)]],device const Element* elements [[buffer(3)]],
    device const uint* offsets [[buffer(4)]],device const uint* entries [[buffer(5)]],
    device const PadMotion* pads [[buffer(6)]],device const Pair* pairs [[buffer(7)]],device const uint* slots [[buffer(8)]],
    device const uint* incidence [[buffer(9)]],device const uint* degrees [[buffer(10)]],
    device const uint* colors [[buffer(11)]],device const uint* pins [[buffer(12)]],device float4* trial [[buffer(13)]],
    device const uint* nodes [[buffer(14)]],constant Config& c [[buffer(15)]],
    constant uint2& group [[buffer(16)]],device const PadCandidates* padMask [[buffer(24)]],uint tid [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
    uint row=tid/32;if(row>=group.y)return;uint i=nodes[group.x+row];
    LocalObjective obj={x,old,vel,elements,offsets,entries,pads,pairs,slots,incidence,degrees,padMask};
    float3 updated=pins[i]?x[i].xyz:vertexUpdate(obj,i,c,lane);
    // Elastic colors can share a transient contact. Dampen the simultaneous
    // corrections on those rows to avoid two layers repeatedly overshooting.
    float omega=degrees[i]?0.5f:1.f;
    if(lane==0)trial[i]=float4(x[i].xyz+omega*(updated-x[i].xyz),0);
}
kernel void cloth_vertex_descent_parallel(device float4* x [[buffer(0)]],device const float4* old [[buffer(1)]],
    device const float4* vel [[buffer(2)]],device const Element* elements [[buffer(3)]],
    device const uint* offsets [[buffer(4)]],device const uint* entries [[buffer(5)]],
    device const PadMotion* pads [[buffer(6)]],device const Pair* pairs [[buffer(7)]],device const uint* slots [[buffer(8)]],
    device const uint* incidence [[buffer(9)]],device const uint* degrees [[buffer(10)]],
    device const uint* colors [[buffer(11)]],device const uint* pins [[buffer(12)]],device float4* trial [[buffer(13)]],
    device const uint* nodes [[buffer(14)]],constant Config& c [[buffer(15)]],
    constant uint2& group [[buffer(16)]],device const PadCandidates* padMask [[buffer(24)]],device const uint* moved [[buffer(21)]],
    device const uint* stable [[buffer(22)]],uint row [[threadgroup_position_in_grid]],uint groupID [[simdgroup_index_in_threadgroup]],uint lane [[thread_index_in_simdgroup]]){
    if(row>=group.y)return;
    uint i=nodes[group.x+row];
    float3 start=x[i].xyz;
    if(stable[i]){
        uint changed=0;
        for(uint k=offsets[i]+lane;k<offsets[i+1];k+=32){
            uint element=entries[k]/4;uint4 ids=elements[element].nodes;
            changed=max(changed,max(moved[ids.x],max(moved[ids.y],moved[ids.z])));
            if(element>=c.counts.y)changed=max(changed,moved[ids.w]);
        }
        for(uint k=lane;k<degrees[i];k+=32){
            uint4 ids=pairs[slots[incidence[i*c.limits.y+k]/4]].nodes;
            changed=max(changed,max(max(moved[ids.x],moved[ids.y]),max(moved[ids.z],moved[ids.w])));
        }
        if(simd_max(changed)<=stable[i]){
            if(!groupID&&!lane)trial[i]=float4(start,0);
            return;
        }
    }
    if(pins[i]){if(!groupID&&!lane)trial[i]=float4(start,0);return;}
    LocalObjective obj={x,old,vel,elements,offsets,entries,pads,pairs,slots,incidence,degrees,padMask};
    threadgroup float4 sample[7];
    if(groupID==0){
        auto value=localVariation(obj,i,start,c,lane);
        if(lane==0)sample[0]=value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(dot(sample[0].xyz,sample[0].xyz)<1.e-9f){
        if(!groupID&&!lane)trial[i]=float4(start,0);
        return;
    }
    constexpr float eps=8.e-6f;
    if(groupID>0){
        float3 delta=0;uint column=(groupID-1)/2;
        delta[column]=eps;
        float3 probe=(groupID&1)?start+delta:start-delta;
        auto value=localVariation(obj,i,probe,c,lane);
        if(lane==0)sample[groupID]=value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(groupID==0){
        float3x3 H;
        for(uint k=0;k<3;++k)H[k]=(sample[1+2*k].xyz-sample[2+2*k].xyz)/(2*eps);
        float3 updated=descend(obj,i,c,lane,start,sample[0],H);
        float omega=degrees[i]?0.5f:1.f;
        if(lane==0)trial[i]=float4(start+omega*(updated-start),0);
    }
}
kernel void cloth_color_apply(device float4* x [[buffer(0)]],device const float4* trial [[buffer(13)]],
                      device const uint* nodes [[buffer(14)]],constant uint2& group [[buffer(16)]],
                      device uint* moved [[buffer(21)]],device uint* stable [[buffer(22)]],constant uint& epoch [[buffer(23)]],
                      uint tid [[thread_position_in_grid]]){
    if(tid>=group.y)return;uint i=nodes[group.x+tid];
    if(any(as_type<uint3>(x[i].xyz)!=as_type<uint3>(trial[i].xyz))){moved[i]=epoch;stable[i]=0;}
    else if(!stable[i])stable[i]=epoch-1;
    x[i].xyz=trial[i].xyz;
}
kernel void cloth_repair_setup(device uint* status [[buffer(0)]],device uint* repaired [[buffer(1)]],
                       device uint* args [[buffer(2)]],device const uint* offsets [[buffer(3)]],
                       constant uint2& settings [[buffer(4)]],uint i [[thread_position_in_grid]]){
    uint colors=settings.x;
    bool needed=status[0]==32u;
    for(uint j=0;j<colors;++j){
        uint n=offsets[j+1]-offsets[j];uint k=6*j;
        args[k]=needed?(n+settings.y-1)/settings.y:0;args[k+1]=args[k+2]=1;
        args[k+3]=needed?(n+63)/64:0;args[k+4]=args[k+5]=1;
    }
    args[6*colors]=needed?(offsets[colors]+3)/4:0;args[6*colors+1]=args[6*colors+2]=1;
    if(needed){repaired[0]=1;status[0]=0;}
}

kernel void cloth_vertex_residual(device float4* x [[buffer(0)]],device const float4* old [[buffer(1)]],
    device const float4* vel [[buffer(2)]],device const Element* elements [[buffer(3)]],
    device const uint* offsets [[buffer(4)]],device const uint* entries [[buffer(5)]],
    device const PadMotion* pads [[buffer(6)]],device const Pair* pairs [[buffer(7)]],device const uint* slots [[buffer(8)]],
    device const uint* incidence [[buffer(9)]],device const uint* degrees [[buffer(10)]],
    device const uint* colors [[buffer(11)]],device const uint* pins [[buffer(12)]],device float4* trial [[buffer(13)]],
    device const uint* nodes [[buffer(14)]],constant Config& c [[buffer(15)]],
    constant uint2& group [[buffer(16)]],device const PadCandidates* padMask [[buffer(24)]],uint tid [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
    uint row=tid/32;if(row>=group.y)return;uint i=row;
    LocalObjective obj={x,old,vel,elements,offsets,entries,pads,pairs,slots,incidence,degrees,padMask};
    float3 g=pins[i]?float3(0):localVariation(obj,i,x[i].xyz,c,lane).xyz;
    if(x[i].z<=c.world.x+1.2e-6f)g.z=min(0.f,g.z);
    if(lane==0)trial[i]=float4(g,0);
}
kernel void cloth_repair_stop(device const float4* residual [[buffer(13)]],device uint* args [[buffer(17)]],
                        device const float* receipt [[buffer(18)]],constant float2& tol [[buffer(19)]],
                        constant uint2& dimensions [[buffer(20)]],device const uint* pins [[buffer(12)]],
                        uint lane [[thread_index_in_simdgroup]]){
    uint colors=dimensions.x,n=dimensions.y;if(args[0]==0)return;float sum=0;uint active=0;
    for(uint i=lane;i<n;i+=32){sum+=dot(residual[i].xyz,residual[i].xyz);active+=pins[i]==0;}
    float rms=sqrt(simd_sum(sum)/max(1.f,3.f*float(simd_sum(active))));
    if(rms<=tol.x+tol.y*receipt[0])for(uint i=lane;i<colors;i+=32){args[6*i]=args[6*i+3]=0;}
    if(lane==0&&rms<=tol.x+tol.y*receipt[0])args[6*colors]=0;
}

// Omit a whole ordered block of independent-color sweeps once the nonlinear
// residual is accepted, including when Newton has already supplied the solution.
kernel void cloth_repair_range(device const uint* args [[buffer(0)]], device uint2* ranges [[buffer(1)]],
        constant uint4& block [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    ranges[block.x] = uint2(block.y, args[0] ? block.z : 0u);
}
