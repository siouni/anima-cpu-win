// AVX2 port of robustonian/anima-cpu fast K-quant matmul:
// pack the RHS by columns, stream unpacked weights across cache-sized tile groups.
// No AVX-VNNI or AVX512 instructions. Q4 sums fit int16 within each 32-value subblock;
// Q6 uses two groups at a time and removes the activation bias in int32.
#include "kq-matmul.h"
#if defined(__AVX2__)
// Capture the native macro before ggml-cpu-impl.h adds FMA for MSVC.
#if defined(__FMA__)
#define SD_KQ_MATCH_TILED_FMA 1
#endif
#include "ggml-impl.h"
#include "ggml-cpu-impl.h"
#include "ggml-threading.h"
#include "../quants.h"
#include <immintrin.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <cstdint>
namespace {
constexpr int NC=8, NR=4, CHUNK=32, PART=16;
struct alignas(32) Act {
    int32_t a[64][NC];
    int16_t sums[8][NC];
    float d[NC];
};
struct alignas(32) Weight {
    int32_t w[64];
    int16_t scale[16], mins[8];
    int32_t fix;
    float d, dm;
};
struct Job {
    int64_t K,R,N;
    int nb,tiles,parts,chunks;
};
Job job(const ggml_tensor * dst) {
    const auto *w=dst->src[0]; const auto *x=dst->src[1];
    int64_t N=ggml_nrows(x);
    int tiles=(int)((N+NC-1)/NC);
    return {w->ne[0],w->ne[1],N,(int)(w->ne[0]/QK_K),tiles,(tiles+PART-1)/PART,(int)((w->ne[1]+CHUNK-1)/CHUNK)};
}
void transpose8(__m256i * v) {
    __m256i t[8],u[8];
    for(int i=0;i<8;i+=2) {
        t[i]=_mm256_unpacklo_epi32(v[i],v[i+1]);
        t[i+1]=_mm256_unpackhi_epi32(v[i],v[i+1]);
    }
    for(int i=0;i<8;i+=4) {
        u[i]=_mm256_unpacklo_epi64(t[i],t[i+2]);
        u[i+1]=_mm256_unpackhi_epi64(t[i],t[i+2]);
        u[i+2]=_mm256_unpacklo_epi64(t[i+1],t[i+3]);
        u[i+3]=_mm256_unpackhi_epi64(t[i+1],t[i+3]);
    }
    for(int i=0;i<4;i++) {
        v[i]=_mm256_permute2x128_si256(u[i],u[i+4],0x20);
        v[i+4]=_mm256_permute2x128_si256(u[i],u[i+4],0x31);
    }
}
template<bool Q4>
void pack(const Job & j, const ggml_tensor * x, Act * a, int ith,int nth) {
    for(int t=ith;t<j.tiles;t+=nth) {
        for(int b=0;b<j.nb;b++) {
            block_q8_K q[NC];
            Act & p=a[(size_t)t*j.nb+b];
            for(int c=0;c<NC;c++) {
                int64_t col=(int64_t)t*NC+c;
                if(col<j.N) quantize_row_q8_K((const float*)((const char*)x->data+col*x->nb[1])+b*QK_K,&q[c],QK_K);
                else memset(&q[c],0,sizeof(q[c]));
                p.d[c]=q[c].d;
                if constexpr(Q4) for(int s=0;s<8;s++) p.sums[s][c]=q[c].bsums[2*s]+q[c].bsums[2*s+1];
            }
            for(int g=0;g<64;g+=8) {
                __m256i v[8];
                for(int c=0;c<NC;c++) v[c]=_mm256_loadu_si256((const __m256i*)(q[c].qs+4*g));
                transpose8(v);
                for(int k=0;k<8;k++) {
                    if constexpr(!Q4) v[k]=_mm256_xor_si256(v[k],_mm256_set1_epi8((char)0x80));
                    _mm256_store_si256((__m256i*)p.a[g+k],v[k]);
                }
            }
        }
    }
}
inline void unpack(const block_q4_K & x,Weight & o) {
    uint32_t u[4]; memcpy(u,x.scales,12);
    u[3]=((u[2]>>4)&0x0f0f0f0f)|(((u[1]>>6)&0x03030303)<<4);
    const uint32_t aux=u[1]&0x3f3f3f3f;
    u[1]=(u[2]&0x0f0f0f0f)|(((u[0]>>6)&0x03030303)<<4); u[2]=aux; u[0]&=0x3f3f3f3f;
    auto *s=(const uint8_t*)u;
    for(int i=0;i<8;i++){o.scale[i]=s[i];o.mins[i]=s[8+i];}
    const auto mask=_mm256_set1_epi8(15);
    for(int g=0;g<4;g++) {
        auto v=_mm256_loadu_si256((const __m256i*)(x.qs+32*g));
        _mm256_store_si256((__m256i*)((char*)o.w+64*g),_mm256_and_si256(v,mask));
        _mm256_store_si256((__m256i*)((char*)o.w+64*g+32),_mm256_and_si256(_mm256_srli_epi16(v,4),mask));
    }
    o.d=ggml_fp16_to_fp32(x.d); o.dm=ggml_fp16_to_fp32(x.dmin);o.fix=0;
}
inline void unpack(const block_q6_K & x,Weight & o) {
    auto m15=_mm256_set1_epi8(15),m48=_mm256_set1_epi8(48),m32=_mm256_set1_epi8(32);
    for(int h=0;h<2;h++){
        auto hi=_mm256_loadu_si256((const __m256i*)(x.qh+32*h));
        auto l0=_mm256_loadu_si256((const __m256i*)(x.ql+64*h));
        auto l1=_mm256_loadu_si256((const __m256i*)(x.ql+64*h+32));
        auto put=[&](int pos,__m256i l,__m256i z) {
            _mm256_store_si256((__m256i*)((char*)o.w+128*h+pos),_mm256_sub_epi8(_mm256_or_si256(_mm256_and_si256(l,m15),_mm256_and_si256(z,m48)),m32));
        };
        put(0,l0,_mm256_slli_epi16(hi,4));put(32,l1,_mm256_slli_epi16(hi,2));
        put(64,_mm256_srli_epi16(l0,4),hi);put(96,_mm256_srli_epi16(l1,4),_mm256_srli_epi16(hi,2));
    }
    int sum=0;
    for(int s=0;s<16;s++){
        o.scale[s]=x.scales[s];
        const auto v=_mm_load_si128((const __m128i*)((char*)o.w+16*s));
        const auto p=_mm_maddubs_epi16(_mm_set1_epi8(1),v);
        auto a=_mm_madd_epi16(p,_mm_set1_epi16(1));a=_mm_hadd_epi32(a,a);a=_mm_hadd_epi32(a,a);
        sum+=_mm_cvtsi128_si32(a)*o.scale[s];
    }
    o.fix=-128*sum;o.d=ggml_fp16_to_fp32(x.d);o.dm=0.0f;
}
template<bool Q4>
inline void kernel(const Weight (&w)[NR],const Act &p,float *F) {
    constexpr int NB=Q4?8:16, NG=64/NB;
    __m256i S[NR];
    for(int r=0;r<NR;r++) S[r]=_mm256_set1_epi32(w[r].fix);
    for(int b=0;b<NB;b++) {
        __m256i A[NR];
        for(int r=0;r<NR;r++) A[r]=_mm256_setzero_si256();
        for(int g=0;g<NG;g++) {
            const auto a=_mm256_load_si256((const __m256i*)p.a[b*NG+g]);
            for(int r=0;r<NR;r++){
                const auto q=_mm256_set1_epi32(w[r].w[b*NG+g]);
                if constexpr(Q4) A[r]=_mm256_add_epi16(A[r],_mm256_maddubs_epi16(q,a));
                else A[r]=_mm256_add_epi32(A[r],_mm256_madd_epi16(_mm256_maddubs_epi16(a,q),_mm256_set1_epi16(w[r].scale[b])));
            }
        }
        for(int r=0;r<NR;r++) {
            if constexpr(Q4) S[r]=_mm256_add_epi32(S[r],_mm256_madd_epi16(A[r],_mm256_set1_epi16(w[r].scale[b])));
            else S[r]=_mm256_add_epi32(S[r],A[r]);
        }
    }
    auto d=_mm256_load_ps(p.d);
    for(int r=0;r<NR;r++) {
        auto res=_mm256_mul_ps(_mm256_set1_ps(w[r].d),_mm256_cvtepi32_ps(S[r]));
        if constexpr(Q4) {
            __m256i m=_mm256_setzero_si256();
            for(int b=0;b<8;b++) m=_mm256_add_epi32(m,_mm256_mullo_epi32(_mm256_cvtepi16_epi32(_mm_load_si128((const __m128i*)p.sums[b])),_mm256_set1_epi32(w[r].mins[b])));
#if defined(SD_KQ_MATCH_TILED_FMA)
            res=_mm256_fnmadd_ps(_mm256_set1_ps(w[r].dm),_mm256_cvtepi32_ps(m),res);
#else
            res=_mm256_sub_ps(res,_mm256_mul_ps(_mm256_set1_ps(w[r].dm),_mm256_cvtepi32_ps(m)));
#endif
        }
        auto old=_mm256_load_ps(F+r*NC);
#if defined(SD_KQ_MATCH_TILED_FMA)
        _mm256_store_ps(F+r*NC,_mm256_fmadd_ps(res,d,old));
#else
        _mm256_store_ps(F+r*NC,_mm256_add_ps(old,_mm256_mul_ps(res,d)));
#endif
    }
}
constexpr size_t SCRATCH=sizeof(float)*PART*CHUNK*NC;
template<class Block,bool Q4>
void run(const ggml_compute_params * params,ggml_tensor * dst) {
    const auto j=job(dst); auto * w=dst->src[0];auto *x=dst->src[1];
    char *base=(char*)(((uintptr_t)params->wdata+31)&~(uintptr_t)31);
    auto * a=(Act*)base; auto *F=(float*)(base+(size_t)j.tiles*j.nb*sizeof(Act)+params->ith*SCRATCH);
    GGML_ASSERT((size_t)(base-(char*)params->wdata)+(size_t)j.tiles*j.nb*sizeof(Act)+params->nth*SCRATCH<=params->wsize);
    pack<Q4>(j,x,a,params->ith,params->nth);
    ggml_barrier(params->threadpool);
    for(int task=params->ith;task<j.parts*j.chunks;task+=params->nth) {
        const int t0=(task/j.chunks)*PART, t1=std::min(j.tiles,t0+PART);
        const int64_t r0=(int64_t)(task%j.chunks)*CHUNK;
        const int n=(int)std::min<int64_t>(CHUNK,j.R-r0);
        memset(F,0,SCRATCH);
        for(int b=0;b<j.nb;b++) for(int r=0;r<n;r+=NR) {
            Weight wg[NR];
            for(int k=0;k<NR;k++) {
                int64_t row=r0+std::min(r+k,n-1);
                const auto * bw=(const Block*)((const char*)w->data+row*w->nb[1])+b;
                unpack(*bw,wg[k]);
                if(b+1<j.nb) _mm_prefetch((const char*)(bw+1),_MM_HINT_T1);
            }
            for(int t=t0;t<t1;t++) kernel<Q4>(wg,a[(size_t)t*j.nb+b],F+((t-t0)*CHUNK+r)*NC);
        }
        for(int t=t0;t<t1;t++) for(int r=0;r<n;r+=8) {
            __m256i v[8];
            for(int k=0;k<8;k++) v[k]=_mm256_load_si256((const __m256i*)(F+((t-t0)*CHUNK+r+k)*NC));
            transpose8(v);
            for(int c=0;c<NC && (int64_t)t*NC+c<j.N;c++) {
                auto *o=(float*)((char*)dst->data+((int64_t)t*NC+c)*dst->nb[1])+r0+r;
                if(n-r>=8) _mm256_storeu_si256((__m256i*)o,v[c]);
                else {alignas(32) int32_t tmp[8];_mm256_store_si256((__m256i*)tmp,v[c]);memcpy(o,tmp,(n-r)*sizeof(float));}
            }
        }
    }
}
bool supported(const ggml_tensor *dst) {
    static const bool enabled=[](){const char *e=std::getenv("SD_FAST_MATMUL");return !e||strcmp(e,"0")!=0;}();
    const auto *w=dst->src[0],*x=dst->src[1];
    return enabled && (w->type==GGML_TYPE_Q4_K||w->type==GGML_TYPE_Q6_K)&&x->type==GGML_TYPE_F32&&dst->type==GGML_TYPE_F32
        && w->extra==nullptr&&w->ne[2]==1&&w->ne[3]==1&&w->ne[0]%QK_K==0&&x->ne[1]>=8
        && w->nb[0]==ggml_type_size(w->type)&&x->nb[0]==sizeof(float)&&dst->nb[0]==sizeof(float)
        && x->nb[2]==x->nb[1]*x->ne[1]&&x->nb[3]==x->nb[2]*x->ne[2]
        && dst->nb[2]==dst->nb[1]*dst->ne[1]&&dst->nb[3]==dst->nb[2]*dst->ne[2];
}
}
size_t ggml_fast_mul_mat_work_size(const ggml_tensor *dst,int n) {
    if(!supported(dst))return 0;
    auto j=job(dst);return 32+(size_t)j.tiles*j.nb*sizeof(Act)+n*SCRATCH;
}
bool ggml_fast_mul_mat(const ggml_compute_params *p,ggml_tensor *dst) {
    if(p->use_ref||!supported(dst))return false;
    if(dst->src[0]->type==GGML_TYPE_Q4_K)run<block_q4_K,true>(p,dst);
    else run<block_q6_K,false>(p,dst);
    return true;
}
#else
size_t ggml_fast_mul_mat_work_size(const ggml_tensor *,int){return 0;}
bool ggml_fast_mul_mat(const ggml_compute_params *,ggml_tensor *){return false;}
#endif
