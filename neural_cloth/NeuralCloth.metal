#include <metal_stdlib>
using namespace metal;

// Released NeDO one-history architecture. All mesh features and reductions use FP32.
kernel void nc_gradient_rms(device const float4* gradient [[buffer(0)]],
                            device const uint* pins [[buffer(1)]],
                            device float* output [[buffer(2)]],
                            constant uint& n [[buffer(3)]],
                            uint lane [[thread_index_in_simdgroup]]) {
    float peak = 0; uint freeNodes = 0;
    for (uint i=lane;i<n;i+=32) if (!pins[i]) {
        float3 a=abs(gradient[i].xyz); peak=max(peak,max(a.x,max(a.y,a.z))); ++freeNodes;
    }
    peak=simd_max(peak);
    float sum=0;
    for (uint i=lane;i<n;i+=32) if (!pins[i] && peak>0) {
        float3 g=gradient[i].xyz/peak; sum+=dot(g,g);
    }
    uint count=simd_sum(freeNodes);
    float rms=peak*sqrt(simd_sum(sum)/float(max(1u,3u*count)));
    if (lane==0) output[0]=max(1.17549435e-38f,rms);
}

kernel void nc_features(device const float4* gradient [[buffer(0)]], device const float4* lastGradient [[buffer(1)]],
                        device const float4* lastUpdate [[buffer(2)]], device const float4* logScale [[buffer(3)]],
                        device const uint* pins [[buffer(4)]], device const float* rms [[buffer(5)]],
                        device float* features [[buffer(6)]], uint i [[thread_position_in_grid]]) {
    float3 raw=pins[i]?float3(0):gradient[i].xyz;
    float3 old=pins[i]?float3(0):lastGradient[i].xyz;
    float3 step=pins[i]?float3(0):lastUpdate[i].xyz;
    float3 a=10*tanh((raw/rms[0])*.1f), b=10*tanh((old/rms[0])*.1f);
    float3 c=10*tanh((step/exp(logScale[0].xyz))*.1f);
    for (uint j=0;j<3;++j) {features[9*i+j]=a[j];features[9*i+3+j]=b[j];features[9*i+6+j]=c[j];}
}

inline float activated(float y,uint activation,float residual) {

    if(activation==1) y=y/(1+exp(-y));
    if(activation==2) {
        // Abramowitz-Stegun 7.1.26, absolute erf error below 1.5e-7.
        float z=y*.7071067811865475f;
        float t=1.f/(1.f+.3275911f*abs(z));
        float poly=(((((1.061405429f*t-1.453152027f)*t)+1.421413741f)*t-.284496736f)*t+.254829592f)*t;
        y*=.5f*(1.f+copysign(1.f-poly*exp(-z*z),z));
    }
    if(activation==3) y+=residual;
    if(activation==4) y=tanh(y);
    return y;
}
kernel void nc_bias(device float* x [[buffer(0)]], device const float* bias [[buffer(1)]],
                    device const float* residual [[buffer(2)]], constant uint2& op [[buffer(3)]],
                    uint i [[thread_position_in_grid]]) {
    x[i]=activated(x[i]+bias[i%op.x],op.y,op.y==3 ? residual[i] : 0);
}
kernel void nc_dense_fixed(device const float* x [[buffer(0)]], device const float* weights [[buffer(1)]],
                           device const float* bias [[buffer(2)]], device const float* residual [[buffer(3)]],
                           device float* y [[buffer(4)]], constant uint4& shape [[buffer(5)]],
                           uint i [[thread_position_in_grid]]) {
    uint col=i%shape.y, row=i/shape.y;
    float4 sum=0;
    uint k=0;
    for(;k+3<shape.x;k+=4){
        float4 a=float4(x[row*shape.x+k],x[row*shape.x+k+1],x[row*shape.x+k+2],x[row*shape.x+k+3]);
        float4 b=float4(weights[k*shape.y+col],weights[(k+1)*shape.y+col],weights[(k+2)*shape.y+col],weights[(k+3)*shape.y+col]);
        sum=fma(a,b,sum);
    }
    float v=(sum.x+sum.y)+(sum.z+sum.w);
    for(;k<shape.x;++k)v=fma(x[row*shape.x+k],weights[k*shape.y+col],v);
    y[i]=activated(v+bias[col],shape.z,shape.z==3 ? residual[i]:0);
}
kernel void nc_normalize(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                         device const float* b [[buffer(2)]], device float* y [[buffer(3)]],
                         uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    float sum=0;
    for(uint j=lane;j<96;j+=32) sum+=x[row*96+j];
    float mean=simd_sum(sum)/96.f; float sq=0;
    for(uint j=lane;j<96;j+=32) {float d=x[row*96+j]-mean;sq+=d*d;}
    float inv=rsqrt(simd_sum(sq)/96.f+.00001f);
    for(uint j=lane;j<96;j+=32) y[row*96+j]=(x[row*96+j]-mean)*inv*w[j]+b[j];
}

kernel void nc_neighbors(device const float* x [[buffer(0)]], device const uint* rows [[buffer(1)]],
                         device const uint* neighbors [[buffer(2)]], device float* y [[buffer(3)]],
                         uint i [[thread_position_in_grid]]) {
    uint v=i/96,j=i%96; float sum=0;
    for(uint k=rows[v];k<rows[v+1];++k) sum+=x[neighbors[k]*96+j];
    y[i]=sum/float(max(1u,rows[v+1]-rows[v]));
}
kernel void nc_pool(device const float* x [[buffer(0)]], device float* y [[buffer(1)]],
                    constant uint& n [[buffer(2)]], uint j [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    float sum=0; for(uint i=lane;i<n;i+=32) sum+=x[i*96+j];
    float mean=simd_sum(sum)/float(n); if(lane==0)y[j]=mean;
}
kernel void nc_scale(device const float* head [[buffer(0)]],device float4* logScale [[buffer(1)]],
                     uint i [[thread_position_in_grid]]) {
    float3 h=float3(head[0],head[1],head[2]);logScale[0]=float4(max(float3(-20),logScale[0].xyz+2*tanh(.5f*h)-1),0);
}
kernel void nc_proposal(device const float* direction [[buffer(0)]],device const float4* logScale [[buffer(1)]],
                        device float4* step [[buffer(2)]],uint i [[thread_position_in_grid]]) {
    float3 d=float3(direction[3*i],direction[3*i+1],direction[3*i+2]);
    step[i]=float4(exp(logScale[0].xyz)*d,0);
}
kernel void nc_accept_history(device const float4* gradient [[buffer(0)]],device const float4* applied [[buffer(1)]],
                              device const uint* pins [[buffer(2)]], device float4* lastGradient [[buffer(3)]],
                              device float4* lastUpdate [[buffer(4)]],uint i [[thread_position_in_grid]]) {
    lastGradient[i]=pins[i]?float4(0):gradient[i];
    lastUpdate[i]=pins[i]?float4(0):applied[i];
}


kernel void nc_pack_half(device const float* x [[buffer(0)]],device half* y [[buffer(1)]],uint i [[thread_position_in_grid]]){y[i]=half(x[i]);}
kernel void nc_unpack_half(device const half* x [[buffer(0)]],device float* y [[buffer(1)]],uint i [[thread_position_in_grid]]){y[i]=float(x[i]);}
