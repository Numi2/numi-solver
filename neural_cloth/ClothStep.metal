#include "ContactTerms.metalh"
#include "PileCompression.h"
using namespace metal;
using namespace nccloth;

enum { BadElement=1, PairOverflow=2, IncidenceOverflow=4, InitialIntersection=8, BadStep=16 };
inline void fail(device atomic_uint* status,uint reason){atomic_fetch_or_explicit(status,reason,memory_order_relaxed);}
inline bool nearBox(float3 la,float3 ha,float3 lb,float3 hb,float margin){
    return all(la<=hb+margin) && all(lb<=ha+margin);
}
inline Stencil stencil(bool vt,uint4 ids,device const float4* x){
    return vt?vertexTriangle(x[ids.x].xyz,x[ids.y].xyz,x[ids.z].xyz,x[ids.w].xyz):
              edgeEdge(x[ids.x].xyz,x[ids.y].xyz,x[ids.z].xyz,x[ids.w].xyz);
}
// Flat packets retain mesh feature order. No sorting, hash table, or tree traversal.
kernel void cloth_packet_bounds(device const float4* x [[buffer(0)]],device const Element* elements [[buffer(1)]],
        device const uint2* edges [[buffer(2)]],device float4* boxes [[buffer(3)]],
        constant Config& c [[buffer(4)]],uint packet [[thread_position_in_grid]]){
    uint triangles=(c.counts.y+packetWidth-1)/packetWidth;
    bool face=packet<triangles;
    uint start=(face?packet:packet-triangles)*packetWidth,limit=min(start+packetWidth,face?c.counts.y:c.counts.z);
    float3 lo=INFINITY,hi=-INFINITY;
    for(uint i=start;i<limit;++i){
        uint3 ids=face?elements[i].nodes.xyz:edges[i].xyy;
        float3 a=x[ids.x].xyz,b=x[ids.y].xyz,d=x[ids.z].xyz;
        lo=min(lo,min(a,min(b,d)));hi=max(hi,max(a,max(b,d)));
    }
    // The exact piercing check reconstructs triangle endpoints. Its rounding
    // allowance depends only on this packet, so compute it once per step.
    float scale=max(1.f,max(length(lo),length(hi)));
    boxes[2*packet]=float4(lo,1.e-7f+4.f*FLT_EPSILON*scale);
    boxes[2*packet+1]=float4(hi,0);
}
// Each lane tests one eight-feature packet. Surviving chunks are visited in
// feature order so row compaction and overflow keep their original semantics.
inline uint overlappingPackets(device const float4* boxes, uint offset, uint packet,
                               uint packetCount, float3 lo, float3 hi, float margin,
                               bool piercing, bool exhaustive, uint lane) {
    bool hit=packet<packetCount;
    if(hit && !exhaustive) {
        float4 lower=boxes[2*(offset+packet)];
        float3 upper=boxes[2*(offset+packet)+1].xyz;
        hit=nearBox(lo,hi,lower.xyz,upper,piercing?lower.w:margin);
    }
    return simd_or(hit ? (1u<<lane) : 0u);
}
template<bool packed>
inline void collectPairs(device const float4* x, device const Element* elems, device const uint2* edges,
                         device Pair* pairs, device uint* counts, device atomic_uint* status,
                         device const float4* boxes, constant Config& cfg, device const uint* layout,
                         uint tid,uint lane) {
    uint row=tid/32;
    uint n=cfg.counts.x, found=0;bool vt=row<n;
    uint2 a=vt?uint2(row):edges[row-n];
    float3 a0=x[a.x].xyz,a1=x[a.y].xyz,lo=min(a0,a1),hi=max(a0,a1);
    if(vt && (!all(isfinite(x[row])) || x[row].z<cfg.world.x))fail(status,InitialIntersection);
    float margin=2*cfg.world.z+cfg.material.y+1.e-6f;
    uint first=vt?0:row-n+1, last=vt?cfg.counts.y:cfg.counts.z;
    uint facePackets=(cfg.counts.y+packetWidth-1)/packetWidth;
    // One SIMD group owns a query. A prefix sum preserves canonical feature order.
    static_assert(packetWidth==8, "One SIMD group covers four cloth packets");
    const uint lastPacket=(last+packetWidth-1)/packetWidth;
    const bool fixedRow = !packed && !(cfg.limits.w & 2u);
    bool exhausted=false;
    for(uint basePacket=first/packetWidth;basePacket<lastPacket && !exhausted;basePacket+=32) {
        uint active=overlappingPackets(boxes,vt?0:facePackets,basePacket+lane,lastPacket,
                                       lo,hi,margin,false,(cfg.limits.w&1u)!=0,lane);
        while(active) {
            uint chunk=ctz(active)&~3u;
            uint four=(active>>chunk)&15u;
            active &= ~(15u<<chunk);
            uint j=(basePacket+chunk)*packetWidth+lane;
            bool keep=false,invalid=false;
            uint4 ids=0;
            float dist=0;
            Pair pair={};
            do {
                if(j<first || j>=last || !(four&(1u<<(lane/packetWidth))))break;
                uint3 b;
                if(vt)b=elems[j].nodes.xyz;
                else{uint2 e=edges[j];b=uint3(e,e.y);}
                if(any(b==a.x)||any(b==a.y))break;
                float3 b0=x[b.x].xyz,b1=x[b.y].xyz,b2=x[b.z].xyz;
                if(!nearBox(lo,hi,min(b0,min(b1,b2)),max(b0,max(b1,b2)),margin))break;
                ids=vt?uint4(row,b):uint4(a,b.xy);
                auto st=stencil(vt,ids,x);dist=length(st.difference);
                if(!isfinite(dist)||dist<1.e-7f){invalid=true;break;}
                if(dist>margin)break;
                keep=true;
                pair=contactFrame(vt,ids,st,dist,x);
            }while(false);
            uint pos=found+simd_prefix_exclusive_sum(uint(keep));
            uint overflow=simd_min(keep && pos>=cfg.limits.x ? lane : 32u);
            if(invalid && (!fixedRow || lane<overflow))fail(status,InitialIntersection);
            if(keep){
                if(packed)pairs[layout[4+row]+pos]=pair;
                else if(pos<cfg.limits.x)pairs[row*cfg.limits.x+pos]=pair;
                else if(fixedRow)fail(status,PairOverflow);
            }
            found+=simd_sum(uint(keep));
            if(fixedRow)found=min(cfg.limits.x,found);
            if(fixedRow && overflow<32u){exhausted=true;break;}
        }
    }
    if(!packed && !vt) for(uint basePacket=0;basePacket<facePackets;basePacket+=32) {
        uint active=overlappingPackets(boxes,0,basePacket+lane,facePackets,
                                       lo,hi,0,true,(cfg.limits.w&1u)!=0,lane);
        while(active) {
            uint chunk=ctz(active)&~3u;
            uint four=(active>>chunk)&15u;
            active &= ~(15u<<chunk);
            uint j=(basePacket+chunk)*packetWidth+lane;
            if(j>=cfg.counts.y || !(four&(1u<<(lane/packetWidth))))continue;
            uint3 face=elems[j].nodes.xyz;
            if(any(face==a.x)||any(face==a.y))continue;
            float3 b=x[face.x].xyz,e=x[face.y].xyz-b,f=x[face.z].xyz-b;
            if(!nearBox(lo,hi,min(b,min(b+e,b+f)),max(b,max(b+e,b+f)),1.e-7f))continue;
            float3 normal=cross(e,f);float d0=dot(a0-b,normal),d1=dot(a1-b,normal);
            if((d0>0 && d1>0)||(d0<0 && d1<0)||d0==d1)continue;
            float3 hit=a0+(d0/(d0-d1))*(a1-a0);
            auto closest=vertexTriangle(hit,b,b+e,b+f);
            if(dot(closest.difference,closest.difference)<1.e-14f)fail(status,InitialIntersection);
        }
    }
    if(lane==0)counts[row]=found;
}
kernel void cloth_pairs(device const float4* x [[buffer(0)]],device const Element* elems [[buffer(1)]],
                        device const uint2* edges [[buffer(2)]],device Pair* pairs [[buffer(3)]],
                        device uint* counts [[buffer(4)]],device atomic_uint* status [[buffer(5)]],
                        device const float4* boxes [[buffer(6)]],constant Config& cfg [[buffer(7)]],uint tid [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
    collectPairs<false>(x,elems,edges,pairs,counts,status,boxes,cfg,nullptr,tid,lane);
}
kernel void cloth_pairs_packed(device const float4* x [[buffer(0)]],device const Element* elems [[buffer(1)]],
                        device const uint2* edges [[buffer(2)]],device Pair* pairs [[buffer(3)]],
                        device uint* counts [[buffer(4)]],device atomic_uint* status [[buffer(5)]],
                        device const float4* boxes [[buffer(6)]],device const uint* layout [[buffer(7)]],constant Config& cfg [[buffer(8)]],uint tid [[thread_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
    collectPairs<true>(x,elems,edges,pairs,counts,status,boxes,cfg,layout,tid,lane);
}
// Most steps keep their fixed row slots. When a row outgrows its share, the
// second traversal writes the same canonical pairs into one contiguous pool.
kernel void cloth_pair_layout(device const uint* counts [[buffer(0)]], device uint* layout [[buffer(1)]],
                              device atomic_uint* status [[buffer(2)]], constant Config& c [[buffer(3)]],
                              uint lane [[thread_index_in_simdgroup]]) {
    uint rows=c.counts.x+c.counts.z, capacity=c.limits.y/4, total=0;
    bool spill=false, full=false;
    for (uint base=0; base<rows; base+=32) {
        uint row=base+lane, length=row<rows ? counts[row] : 0;
        uint offset=simd_prefix_exclusive_sum(length), block=simd_sum(length);
        if (row<rows) layout[4+row]=total+offset;
        spill |= simd_any(length>c.limits.x);
        if (block>capacity-total) full=true;
        else total+=block;
    }
    if (lane==0) {
        if (full) fail(status,(c.limits.w & 2u) ? PairOverflow : IncidenceOverflow);
        layout[0]=spill && !full ? rows : 0;
        layout[1]=layout[2]=1;
        layout[3]=full ? 2 : uint(spill);
    }
}
// Compact active pairs in stable query/feature order. The incidence lists are
// filled in this same order to keep the contact sums reproducible.
kernel void cloth_incidence(device const Pair* rows [[buffer(0)]],device const uint* counts [[buffer(1)]],
                            device uint* slots [[buffer(2)]],device uint* incidence [[buffer(3)]],
                            device uint* degrees [[buffer(4)]],device uint* count [[buffer(5)]],
                            device atomic_uint* status [[buffer(6)]],device uint* cursors [[buffer(7)]],
                            device const uint* layout [[buffer(8)]],constant Config& c [[buffer(9)]],
                            uint tid [[thread_position_in_grid]]){
    // One SIMD group compacts contact features in their original row order.
    // The final scatter uses the same corner order as the force and CCD sums.
    uint total=0;
    const uint rowCount=c.counts.x+c.counts.z;
    uint packed=(c.limits.w&2u) ? layout[3] : 0;
    if (packed==2) {
        for(uint node=tid; node<c.counts.x; node+=32) degrees[node]=0;
        if(tid==0) { count[0]=count[1]=0; count[2]=count[3]=1; }
        return;
    }
    for(uint base=0;base<rowCount;base+=32){
        uint row=base+tid, length=row<rowCount?counts[row]:0;
        uint start=total+simd_prefix_exclusive_sum(length);
        for(uint j=0;j<length;++j)slots[start+j]=(packed ? start : row*c.limits.x)+j;
        total+=simd_sum(length);
    }
    simdgroup_barrier(mem_flags::mem_device);
    if (total > c.limits.y / 4) {
        for (uint node = tid; node < c.counts.x; node += 32) degrees[node] = 0;
        if (tid == 0) {
            fail(status, IncidenceOverflow);
            count[0] = count[1] = 0;
            count[2] = count[3] = 1;
        }
        return;
    }
    if (tid == 0) {
        count[0] = total;
        count[1] = (total+63)/64;
        count[2] = count[3] = 1;
    }
    if (!total) {
        for (uint node = tid; node < c.counts.x; node += 32) degrees[node] = 0;
        return;
    }
    // Each SIMD lane owns a consecutive range of pairs and a private histogram
    // column. Prefixing the columns preserves the exact serial pair/corner order.
    const uint span = (total+31)/32;
    const uint begin = min(tid*span,total), end = min(begin+span,total);
    for (uint node = 0; node < c.counts.x; ++node) cursors[32*node+tid] = 0;
    for (uint index = begin; index < end; ++index) {
        uint4 nodes = rows[slots[index]].nodes;
        for (uint k = 0; k < 4; ++k) ++cursors[32*nodes[k]+tid];
    }
    uint start = c.counts.x;
    for (uint node = 0; node < c.counts.x; ++node) {
        uint size = cursors[32*node+tid];
        uint offset = simd_prefix_exclusive_sum(size), degree = simd_sum(size);
        if (tid == 0) {
            incidence[node] = start;
            degrees[node] = degree;
        }
        cursors[32*node+tid] = start+offset;
        start += degree;
    }
    for (uint index = begin; index < end; ++index) {
        uint4 nodes = rows[slots[index]].nodes;
        for (uint k = 0; k < 4; ++k) {
            uint dst = cursors[32*nodes[k]+tid]++;
            incidence[dst] = 4*index+k;
        }
    }
}
// The pooled layout gives every query a stable offset. Splitting that ordered
// stream into contiguous ranges lets independent GPU threads build adjacency.
kernel void cloth_incidence_slots(device const uint* counts [[buffer(0)]], device const uint* layout [[buffer(1)]],
        device uint* slots [[buffer(2)]], device uint* total [[buffer(3)]],
        constant Config& c [[buffer(4)]], uint row [[thread_position_in_grid]]) {
    uint rows=c.counts.x+c.counts.z;
    if (row>=rows) return;
    uint length=layout[3]==2 ? 0 : counts[row];
    uint start=layout[4+row], source=layout[3]==1 ? start : row*c.limits.x;
    for (uint i=0;i<length;++i) slots[start+i]=source+i;
    if (row==rows-1) {
        uint size=layout[3]==2 ? 0 : start+length;
        total[0]=size; total[1]=(size+63)/64; total[2]=total[3]=1;
    }
}

// One thread owns each histogram column. Traversing the same range twice
// gives each corner its original pair order even when vertices repeat.
kernel void cloth_incidence_ranges(device const Pair* pairs [[buffer(0)]], device const uint* slots [[buffer(1)]],
        device const uint* total [[buffer(2)]], device uint* cursors [[buffer(3)]], device uint* incidence [[buffer(4)]],
        constant uint2& mode [[buffer(5)]], uint column [[thread_position_in_grid]]) {
    uint columns=mode.x;
    if (column>=columns) return;
    uint size=total[0], width=(size+columns-1)/columns;
    uint begin=min(column*width,size), end=min(begin+width,size);
    for (uint pair=begin;pair<end;++pair) {
        uint4 nodes=pairs[slots[pair]].nodes;
        for (uint corner=0;corner<4;++corner) {
            uint node=nodes[corner];
            uint offset=cursors[node*columns+column]++;
            if (mode.y) incidence[incidence[node]+offset]=4*pair+corner;
        }
    }
}

kernel void cloth_incidence_prefix(device uint* cursors [[buffer(0)]], device uint* degrees [[buffer(1)]],
        constant uint& columns [[buffer(2)]], uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint node=tid/32, previous=0;
    for (uint base=0;base<columns;base+=32) {
        uint index=node*columns+base+lane, length=cursors[index];
        cursors[index]=previous+simd_prefix_exclusive_sum(length);
        previous+=simd_sum(length);
    }
    if (lane==0) degrees[node]=previous;
}

kernel void cloth_incidence_offsets(device const uint* degrees [[buffer(0)]], device uint* incidence [[buffer(1)]],
        constant uint& nodes [[buffer(2)]], uint lane [[thread_index_in_simdgroup]]) {
    uint start=nodes;
    for (uint base=0;base<nodes;base+=32) {
        uint node=base+lane, length=node<nodes ? degrees[node] : 0;
        uint relative=simd_prefix_exclusive_sum(length);
        if (node<nodes) incidence[node]=start+relative;
        start+=simd_sum(length);
    }
}

kernel void cloth_pair_force(device const float4* x [[buffer(0)]],device const float4* old [[buffer(1)]],
                             device const Pair* pairs [[buffer(2)]],device const uint* slots [[buffer(3)]],
                             device const uint* total [[buffer(4)]],device PairResult* out [[buffer(5)]],
                             device atomic_uint* status [[buffer(6)]],constant Config& c [[buffer(7)]],
                             uint i [[thread_position_in_grid]]){
    if(i>=total[0])return;
    uint slot=slots[i];uint4 ids=pairs[slot].nodes;bool vt=pairs[slot].vertexTriangle!=0;
    auto s=stencil(vt,ids,x);
    float dist=length(s.difference), prior=pairs[slot].normalPrior.w;
    if(!(dist>1.e-8f && prior>1.e-8f)){fail(status,InitialIntersection);out[i]=PairResult{};return;}
    float3 cur[4],was[4];for(uint j=0;j<4;++j){cur[j]=x[ids[j]].xyz;was[j]=old[ids[j]].xyz;}
    out[i]=selfTerm(pairs[slot],cur,was,c);
}
kernel void cloth_elements(device const float4* x [[buffer(0)]], device const Element* elements [[buffer(1)]],
        device float4* parts [[buffer(2)]],device atomic_uint* status [[buffer(3)]],
        device const float4* old [[buffer(4)]],device const PadMotion* pads [[buffer(5)]],
        device float4* padParts [[buffer(6)]],device PadResult* padWrenches [[buffer(7)]],
        device const PadCandidates* padMask [[buffer(8)]], constant Config& c [[buffer(9)]],
        device const float4* reference [[buffer(10)]],constant uint& mode [[buffer(11)]],
        device const uint* initialStatus [[buffer(12)]],uint i [[thread_position_in_grid]]){
    if(mode!=1 && i<c.counts.y)padTermsForFace(x,old,elements,pads,padParts,padWrenches,padMask,c,i);
    Element e=elements[i];uint4 ids=e.nodes;
    if(mode==2 && !initialStatus[0]){
        bool same=true;
        for(uint k=0;k<(i<c.counts.y?3u:4u);++k)
            same=same && all(as_type<uint3>(x[ids[k]].xyz)==as_type<uint3>(reference[ids[k]].xyz));
        if(same)return;
    }
    Variation v=i<c.counts.y?membrane(e,x[ids.x].xyz,x[ids.y].xyz,x[ids.z].xyz):
                      bending(e,x[ids.x].xyz,x[ids.y].xyz,x[ids.z].xyz,x[ids.w].xyz);
    if(!v.valid || !isfinite(v.energy))fail(status,BadElement);
    for(uint j=0;j<4;++j)parts[4*i+j]=float4(v.g[j],j==0?v.energy:0);
}
kernel void cloth_gradient(device const float4* x [[buffer(0)]],device const float4* old [[buffer(1)]],
                           device const float4* vel [[buffer(2)]],device const float4* parts [[buffer(3)]],
                           device const uint* offsets [[buffer(4)]],device const uint* entries [[buffer(5)]],
                           device const uint* degrees [[buffer(6)]],device const uint* incidence [[buffer(7)]],
                           device const PairResult* pairs [[buffer(8)]],device float4* gradient [[buffer(9)]],
                           device const uint* pins [[buffer(10)]],device const float4* padParts [[buffer(11)]],constant Config& c [[buffer(12)]],
                           uint i [[thread_position_in_grid]]){
    float dt=c.material.x,m=old[i].w;float3 d=x[i].xyz-old[i].xyz-dt*vel[i].xyz;
    float3 g=m*d/(dt*dt)-float3(0,0,m*c.world.y);
    float energy=.5f*m*dot(d,d)/(dt*dt)-m*c.world.y*(x[i].z-old[i].z);
    float gap=x[i].z-c.world.x,oldLoad=c.material.z*max(0.f,c.material.y-(old[i].z-c.world.x));
    auto floor=contact(x[i].xyz,old[i].xyz,float3(0,0,1),gap,c.material.y,c.material.z,c.material.w,oldLoad,c.world.w,float3(0));
    g+=floor.grad;energy+=floor.energy;
    for(uint j=offsets[i];j<offsets[i+1];++j){uint key=entries[j];float4 p=parts[key];
        if(key/4<c.counts.y){uint k=6*(key/4)+key%4;p+=padParts[k]+padParts[k+3];}
        g+=p.xyz;energy+=p.w;}
    for(uint j=0;j<degrees[i];++j){uint key=incidence[incidence[i]+j];auto p=pairs[key/4];uint k=key%4;
        g+=p.weights[k]*p.grad.xyz+p.slipWeights[k]*p.slip.xyz;if(k==0)energy+=p.grad.w+p.slip.w;}
    // Project the residual onto the feasible tangent cone at the hard table.
    // A positive derivative at the lower bound is balanced by the normal reaction.
    if(x[i].z<=c.world.x+1.2e-6f && g.z>0)g.z=0;
    gradient[i]=float4(pins[i]?float3(0):g,energy);
}
// A closest-feature separating plane at the origin of a proposal separates
// the entire pair. Limit every endpoint's projected motion over the segment.
kernel void cloth_pair_limit(device const float4* x [[buffer(0)]],device const float4* delta [[buffer(1)]],
                             device const Pair* pairs [[buffer(2)]],device const uint* slots [[buffer(3)]],
                             device const uint* total [[buffer(4)]],device atomic_uint* fraction [[buffer(5)]],
                             constant Config& c [[buffer(6)]],uint i [[thread_position_in_grid]]){
    if(i>=total[0])return;uint slot=slots[i];bool vt=pairs[slot].vertexTriangle!=0;uint4 ids=pairs[slot].nodes;
    auto st=stencil(vt,ids,x);float dist=length(st.difference);
    if(!(dist>1.e-8f)){atomic_fetch_min_explicit(fraction,0u,memory_order_relaxed);return;}
    float3 normal=st.difference/dist;uint split=vt?1:2;float alpha=1;
    for(uint a=0;a<split;++a)for(uint b=split;b<4;++b){
        float closing=dot(delta[ids[b]].xyz-delta[ids[a]].xyz,normal);
        if(closing>0){float gap=dot(x[ids[a]].xyz-x[ids[b]].xyz,normal);alpha=min(alpha,.9f*max(0.f,gap-1.e-7f)/closing);}
    }
    atomic_fetch_min_explicit(fraction,as_type<uint>(alpha),memory_order_relaxed);
}
inline float4 boundedDirection(float3 input,float3 origin,float3 accepted,bool pinned,
        device atomic_uint* status,constant Config& c){
    if(!all(isfinite(input))){fail(status,BadStep);return float4(0);}
    float3 p=origin+input,from=p-accepted;
    float size=length(from);if(size>c.world.z)p=accepted+from*(c.world.z/size);
    p.z=max(c.world.x+1.e-6f,p.z);
    return float4(pinned?float3(0):p-origin,0);
}
kernel void cloth_inertial_direction(device const float4* old [[buffer(0)]],device const float4* velocity [[buffer(1)]],
        device float4* candidate [[buffer(2)]],device float4* delta [[buffer(3)]],device const uint* pins [[buffer(4)]],
        device atomic_uint* status [[buffer(5)]],device uint* fraction [[buffer(6)]],
        constant Config& c [[buffer(7)]],uint i [[thread_position_in_grid]]){
    float dt=c.material.x;
    float3 input=dt*velocity[i].xyz+float3(0,0,dt*dt*c.world.y);
    candidate[i]=old[i];
    delta[i]=boundedDirection(input,old[i].xyz,old[i].xyz,pins[i]!=0,status,c);
    if(i==0)fraction[0]=as_type<uint>(1.f);
}
kernel void cloth_bound(device const float4* x [[buffer(0)]],device const float4* old [[buffer(1)]],
                        device const float4* input [[buffer(2)]],device float4* delta [[buffer(3)]],
                        device const uint* pins [[buffer(4)]],device atomic_uint* status [[buffer(5)]],
                        constant Config& c [[buffer(6)]],uint i [[thread_position_in_grid]]){
    delta[i]=boundedDirection(input[i].xyz,x[i].xyz,old[i].xyz,pins[i]!=0,status,c);
}
kernel void cloth_apply(device float4* x [[buffer(0)]],device float4* delta [[buffer(1)]],
                        device const uint* fraction [[buffer(2)]],uint i [[thread_position_in_grid]]){
    float3 d=as_type<float>(fraction[0])*delta[i].xyz;
    x[i].xyz+=d;delta[i]=float4(d,0);
}
kernel void cloth_one(device uint* output [[buffer(0)]],uint i [[thread_position_in_grid]]){output[0]=as_type<uint>(1.f);}
kernel void cloth_jacobi(device const float4* g [[buffer(0)]],device const float4* old [[buffer(1)]],
                         device const float* diagonal [[buffer(2)]],device float4* proposal [[buffer(3)]],
                         constant Config& c [[buffer(4)]],uint i [[thread_position_in_grid]]){
    proposal[i]=float4(-g[i].xyz/(old[i].w/(c.material.x*c.material.x)+diagonal[i]+c.material.z),0);
}


kernel void cloth_self_sweep(device const float4* old [[buffer(0)]],device const float4* x [[buffer(1)]],
                          device const Pair* pairs [[buffer(2)]],device const uint* slots [[buffer(3)]],
                          device const uint* total [[buffer(4)]],device atomic_uint* status [[buffer(5)]],
                          constant Config& cfg [[buffer(6)]],uint i [[thread_position_in_grid]]){
    if(i>=total[0])return;uint slot=slots[i];bool vt=pairs[slot].vertexTriangle!=0;uint4 v=pairs[slot].nodes;
    float3 p[4],d[4];for(uint k=0;k<4;++k){p[k]=old[v[k]].xyz;d[k]=x[v[k]].xyz-p[k];}
    float speed=0;uint split=vt?1:2;
    for(uint a=0;a<split;++a)for(uint b=split;b<4;++b)speed=max(speed,length(d[a]-d[b]));
    // Relative endpoint velocity bounds the motion of every barycentric pair.
    // If it cannot consume the starting gap, the full linear sweep is certified.
    if(pairs[slot].normalPrior.w > speed+2.e-7f)return;
    float t=0;for(uint k=0;k<64;++k){
        float3 a=p[0]+t*d[0],b=p[1]+t*d[1],c=p[2]+t*d[2],e=p[3]+t*d[3];
        Stencil st=vt?vertexTriangle(a,b,c,e):edgeEdge(a,b,c,e);
        float gap=length(st.difference)-1.e-7f;
        if(!(gap>0))break;
        if(gap>=(1-t)*speed)return;
        t+=.9f*gap/speed;
    }
    fail(status,256);
}

kernel void cloth_platen_load(device const float2* knots [[buffer(0)]],device const float* gap [[buffer(1)]],
        device float* load [[buffer(2)]],constant float2& spec [[buffer(3)]],uint i [[thread_position_in_grid]]){
    uint k=1;
    while(k+1<uint(spec.x) && gap[i]<knots[k].x)++k;
    float2 a=knots[k-1],b=knots[k];
    load[i]=spec.y*pilePressure(gap[i],a.x,a.y,b.x,b.y);
}
