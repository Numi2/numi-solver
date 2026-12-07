#include "ClothTypes.h"
using namespace metal;
using namespace nccloth;

// Diagonal 3x3 blocks of the membrane tangent and an inertial regularizer.
// The normal stiffness of a flat unstressed membrane is zero.
kernel void cloth_precondition(device const float4* x [[buffer(0)]],device const Element* elem [[buffer(1)]],
                               device const uint* offsets [[buffer(2)]],device const uint* entries [[buffer(3)]],
                               device float3x3* inverseBlock [[buffer(4)]],device const float4* old [[buffer(5)]],device const PadMotion* pads [[buffer(6)]],device const PadCandidates* mask [[buffer(7)]],constant Config& cfg [[buffer(8)]],
                               device const float4* reference [[buffer(9)]],constant uint& mode [[buffer(10)]],
                               uint i [[thread_position_in_grid]]){
    if(mode==2){
        bool unchanged=all(as_type<uint4>(x[i])==as_type<uint4>(reference[i]));
        for(uint j=offsets[i];unchanged && j<offsets[i+1];++j){
            uint element=entries[j]/4;bool triangle=element<cfg.counts.y;
            if(triangle && mask[element].bits){unchanged=false;break;}
            uint4 ids=elem[element].nodes;
            for(uint k=0;k<(triangle?3u:4u);++k)
                unchanged=unchanged && all(as_type<uint3>(x[ids[k]].xyz)==as_type<uint3>(reference[ids[k]].xyz));
        }
        if(unchanged)return;
    }
    float mass=x[i].w/(cfg.material.x*cfg.material.x);
    float3x3 K=float3x3(mass);
    for(uint j=offsets[i];j<offsets[i+1];++j){
        uint idx=entries[j]/4, corner=entries[j]%4;Element e=elem[idx];
        if(idx>=cfg.counts.y){
            float3 a=x[e.nodes.x].xyz,b=x[e.nodes.y].xyz,c=x[e.nodes.z].xyz,d=x[e.nodes.w].xyz;
            float3 n1=cross(c-a,d-a),n2=cross(d-b,c-b);
            float edge=length(d-c);
            float scale=edge/max(min(length(n1),length(n2)),1.e-9f);
            K+=float3x3(2*e.material.x*scale*scale);continue;
        }
        uint3 ids=e.nodes.xyz;
        for(uint q=0;q<2;++q){
            if(mode==1 || !(mask[idx].bits & (1u<<q)))continue;
            auto p=pads[q];
            auto now=vertexTriangle(p.end.xyz,x[ids.x].xyz,x[ids.y].xyz,x[ids.z].xyz);
            auto prior=mask[idx].prior[q];
            float dist=length(now.difference),was=length(prior.difference),skin=p.properties.w>0?p.properties.w:cfg.material.y;
            if(dist<p.end.w+skin&&dist>1.e-9f){
                float3 h=now.difference/dist;float b=now.weights[corner+1];
                for(uint k=0;k<3;++k)K[k]+=p.properties.y*b*b*h[k]*h;
            }
            float load=p.properties.y*max(0.f,p.start.w+skin-was);
            if(load>0&&was>1.e-9f){
                float3 h=prior.difference/was,m=p.end.xyz-p.start.xyz;
                for(uint k=0;k<3;++k)m+=prior.weights[k+1]*(x[ids[k]].xyz-old[ids[k]].xyz);
                float3 tangent=m-h*dot(h,m);float sm=sqrt(dot(tangent,tangent)+cfg.world.w*cfg.world.w);
                float b=prior.weights[corner+1],w=p.properties.x*load*b*b/sm;
                for(uint k=0;k<3;++k){float3 axis=float3(k==0,k==1,k==2);
                    K[k]+=w*(axis-h*h[k]-tangent*tangent[k]/(sm*sm));}
            }
        }
        float4 B=e.inverseRest;
        float2 s=corner==1?B.xz:(corner==2?B.yw:-B.xz-B.yw);
        float3 a=x[e.nodes.y].xyz-x[e.nodes.x].xyz,b=x[e.nodes.z].xyz-x[e.nodes.x].xyz;
        float3 u=B.x*a+B.y*b,v=B.z*a+B.w*b,n=cross(u,v);
        float J=max(length(n),1.e-8f);n/=J;
        // Positive approximation of the surface tangent, exact at an unstressed rest shape.
        float3 areaGrad=s.x*cross(v,n)+s.y*cross(n,u);
        float mu=e.material.y,A=e.material.x;
        float shear=mu*A*dot(s,s);
        for(uint k=0;k<3;++k){
            float3 axis=float3(k==0,k==1,k==2);
            K[k]+=shear*(axis-n*n[k])+A*e.material.z*areaGrad*areaGrad[k]
                  +shear*min(abs(J-1),1.f)*n*n[k];
        }
    }
    if(x[i].z<cfg.world.x+cfg.material.y){
        float load=cfg.material.z*max(0.f,cfg.material.y-(x[i].z-cfg.world.x));
        K[2].z+=cfg.material.z;
        float friction=cfg.material.w*load/cfg.world.w;
        K[0].x+=friction;K[1].y+=friction;
    }
    float3 a=cross(K[1],K[2]),b=cross(K[2],K[0]),c=cross(K[0],K[1]);
    inverseBlock[i]=transpose(float3x3(a,b,c))*(1.f/dot(K[0],a));
}
kernel void cloth_descend(device const float4* g [[buffer(0)]],device const float3x3* invK [[buffer(1)]],
                         device float4* step [[buffer(2)]],uint i [[thread_position_in_grid]]){
    step[i]=float4(-.75f*(invK[i]*g[i].xyz),0);
}
