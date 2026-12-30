#pragma once
// Anima ControlNet-LLLite v2. Equations and named tensor format follow
// kohya-ss/ComfyUI-Anima-LLLite (Apache-2.0), control_net_lllite_anima.py.
// This is an independent ggml CPU inference implementation.
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "core/tensor.hpp"
#include "json.hpp"

namespace Anima {
struct LLLiteAdapter {
    struct Module {
        ggml_tensor *dw{}, *db{}, *mw{}, *mb{}, *fw{}, *fb{}, *uw{}, *ub{}, *depth{};
    };
    struct Block { Module q,k,v,cq,mlp; };
    std::string path;
    int channels = 3, emb = 0, cond_dim = 0, rank = 0, resblocks = 0;
    bool masked_input = false;
    std::vector<Block> blocks;
    std::map<std::string,ggml_tensor*> weights;
    ggml_context* weights_ctx = nullptr;
    ggml_backend_buffer_t weights_buffer = nullptr;
    sd::Tensor<float> condition;
    uint64_t cached_hash = 0;
    int cached_w = 0, cached_h = 0;
    ~LLLiteAdapter() {
        if(weights_buffer) ggml_backend_buffer_free(weights_buffer);
        if(weights_ctx) ggml_free(weights_ctx);
    }
    LLLiteAdapter() = default;
    LLLiteAdapter(const LLLiteAdapter&) = delete;
    static void check(bool ok, const std::string& why) {
        if(!ok) throw std::runtime_error("Anima LLLite: "+why);
    }
    ggml_tensor* get(const std::string& key, std::initializer_list<int64_t> shape) const {
        auto it = weights.find(key);
        check(it != weights.end(), "missing tensor "+key);
        auto* t = it->second;
        int i=0;
        for(auto d:shape) check(t->ne[i++]==d,"invalid shape "+key);
        for(;i<4;++i) check(t->ne[i]==1,"invalid rank "+key);
        return t;
    }
    void load(const std::string& filename, int layers, int hidden) {
        path = filename;
        std::ifstream in(std::filesystem::u8path(filename),std::ios::binary);
        check(bool(in),"cannot open "+filename);
        in.seekg(0,std::ios::end);
        const uint64_t length = uint64_t(in.tellg());
        in.seekg(0); uint64_t hs=0; in.read(reinterpret_cast<char*>(&hs),8);
        check(in.good() && hs>0 && hs<16*1024*1024 && length>=8+hs,"invalid safetensors header");
        std::string s(hs,'\0'); in.read(s.data(),hs);
        auto j=nlohmann::json::parse(s); auto md=j.at("__metadata__");
        auto readint=[&](const char* k,int def){ return std::stoi(md.value(k,std::to_string(def))); };
        check(md.value("lllite.version",std::string())=="2","only v2 named-key weights are supported");
        check(md.value("lllite.use_aspp",std::string("false"))!="true","ASPP variants not supported yet");
        channels=readint("lllite.cond_in_channels",3); emb=readint("lllite.cond_emb_dim",32);
        cond_dim=readint("lllite.cond_dim",64); rank=readint("lllite.mlp_dim",64); resblocks=readint("lllite.cond_resblocks",1);
        masked_input=md.value("lllite.inpaint_masked_input",std::string("false"))=="true";
        check((channels==3||channels==4)&&emb>0&&emb<=1024&&cond_dim>0&&cond_dim<=1024&&cond_dim%2==0&&rank>0&&rank<=1024&&resblocks>=0&&resblocks<=32,"unsupported metadata");
        weights_ctx=ggml_init({ggml_tensor_overhead()*(j.size()+8),nullptr,true});
        check(weights_ctx!=nullptr,"weight context allocation failed");
        struct Read {ggml_tensor* t; uint64_t off,bytes; std::string dtype;};
        std::vector<Read> reads;
        for(auto it=j.begin();it!=j.end();++it) {
            const auto& name=it.key(); if(name=="__metadata__") continue;
            check(name.rfind("lllite_",0)==0,"unexpected tensor "+name);
            auto dims=it.value().at("shape").get<std::vector<int64_t>>();
            auto dtype=it.value().at("dtype").get<std::string>();
            auto offsets=it.value().at("data_offsets").get<std::vector<uint64_t>>();
            check(!dims.empty()&&dims.size()<=4&&offsets.size()==2&&offsets[0]<=offsets[1]&&offsets[1]<=length-8-hs,"bad tensor "+name);
            uint64_t n=1; for(auto d:dims){check(d>0&&d<=65536&&n<=100000000/uint64_t(d),"invalid tensor size "+name); n*=d;}
            check((dtype=="BF16"||dtype=="F16"||dtype=="F32")&&offsets[1]-offsets[0]==n*(dtype=="F32"?4:2),"bad tensor data "+name);
            std::reverse(dims.begin(),dims.end());
            auto* t=ggml_new_tensor(weights_ctx,dims.size()==4?GGML_TYPE_F16:GGML_TYPE_F32,int(dims.size()),dims.data());
            weights[name]=t; reads.push_back({t,offsets[0],offsets[1]-offsets[0],dtype});
        }
        weights_buffer=ggml_backend_alloc_ctx_tensors_from_buft(weights_ctx,ggml_backend_cpu_buffer_type());
        check(weights_buffer!=nullptr,"weight buffer allocation failed");
        for(auto& r:reads) {
            std::vector<uint8_t> raw(r.bytes);
            in.seekg(8+hs+r.off); in.read(reinterpret_cast<char*>(raw.data()),r.bytes);
            check(bool(in),"truncated tensor data");
            size_t n=ggml_nelements(r.t);
            std::vector<float> f(n);
            if(r.dtype=="F32") memcpy(f.data(),raw.data(),n*4);
            else if(r.dtype=="BF16") ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t*>(raw.data()),f.data(),n);
            else ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t*>(raw.data()),f.data(),n);
            if(r.t->type==GGML_TYPE_F16) {
                std::vector<ggml_fp16_t> v(n); ggml_fp32_to_fp16_row(f.data(),v.data(),n); ggml_backend_tensor_set(r.t,v.data(),0,n*2);
            } else ggml_backend_tensor_set(r.t,f.data(),0,n*4);
        }
        blocks.resize(layers); std::set<std::string> recognized;
        int found=0;
        for(int b=0;b<layers;++b) {
            auto prefix="lllite_dit_blocks_"+std::to_string(b)+"_";
            for(auto spec : {std::pair{"self_attn_q_proj",&Block::q}, {"self_attn_k_proj",&Block::k}, {"self_attn_v_proj",&Block::v}, {"cross_attn_q_proj",&Block::cq}, {"mlp_layer1",&Block::mlp}}) {
                auto p=prefix+spec.first+".";
                if(!weights.count(p+"down.weight")) continue;
                auto& m=blocks[b].*(spec.second);
                m.dw=get(p+"down.weight",{hidden,rank}); m.db=get(p+"down.bias",{rank});
                m.mw=get(p+"mid.weight",{emb+rank,rank}); m.mb=get(p+"mid.bias",{rank});
                m.fw=get(p+"cond_to_film.weight",{emb,2*rank}); m.fb=get(p+"cond_to_film.bias",{2*rank});
                m.uw=get(p+"up.weight",{rank,hidden}); m.ub=get(p+"up.bias",{hidden});
                m.depth=get(p+"depth_embed",{emb});
                for(auto tail:{"down.weight","down.bias","mid.weight","mid.bias","cond_to_film.weight","cond_to_film.bias","up.weight","up.bias","depth_embed"}) recognized.insert(p+tail);
                ++found;
            }
        }
        for(auto& w:weights) if(w.first.rfind("lllite_dit_",0)==0) check(recognized.count(w.first)!=0,"unsupported projection "+w.first);
        check(found>0,"no supported transformer projections");
        LOG_INFO("Anima LLLite: loaded %d projection adapters, %d channels, %d resblocks",found,channels,resblocks);
    }
    static ggml_tensor* affine(ggml_context* c,ggml_tensor* x,ggml_tensor* w,ggml_tensor* b) {
        return ggml_add(c,ggml_mul_mat(c,w,x),b);
    }
    static ggml_tensor* apply(ggml_context* c,const Module& m,ggml_tensor* x,ggml_tensor* cond,float strength) {
        if(!m.dw||!cond||strength==0.f) return x;
        check(x->ne[1]==cond->ne[1]&&x->ne[0]==m.dw->ne[0],"conditioning token shape mismatch");
        auto* cx=ggml_add(c,cond,m.depth);
        auto* h=ggml_silu(c,affine(c,x,m.dw,m.db));
        auto* film=affine(c,cx,m.fw,m.fb);
        int64_t r=m.db->ne[0];
        auto* gamma=ggml_cont(c,ggml_view_2d(c,film,r,film->ne[1],film->nb[1],0));
        auto* beta=ggml_cont(c,ggml_view_2d(c,film,r,film->ne[1],film->nb[1],r*film->nb[0]));
        auto* mid=affine(c,ggml_concat(c,cx,h,0),m.mw,m.mb);
        mid=ggml_add(c,ggml_mul(c,mid,ggml_scale_bias(c,gamma,1.f,1.f)),beta);
        auto* out=affine(c,ggml_silu(c,mid),m.uw,m.ub);
        return ggml_add(c,x,ggml_scale(c,out,strength));
    }
    static uint64_t digest(const sd::Tensor<float>& t,uint64_t h) {
        for(auto d:t.shape()){h^=uint64_t(d);h*=1099511628211ull;}
        auto* p=reinterpret_cast<const uint8_t*>(t.data());
        for(size_t i=0;i<size_t(t.numel())*4;++i){h^=p[i];h*=1099511628211ull;}
        return h;
    }
    void encode(const sd::Tensor<float>& image,const sd::Tensor<float>& mask,int w,int h,int threads) {
        check(image.dim()==4&&image.shape()[2]==3&&image.shape()[3]==1,"expected RGB still image");
        check(channels!=4||(!mask.empty()&&mask.dim()==4&&mask.shape()[2]>=1),"4-channel weights require a mask");
        const uint64_t key=digest(mask,digest(image,1469598103934665603ull));
        if(w==cached_w&&h==cached_h&&key==cached_hash&&!condition.empty()) return;
        auto rgb=sd::ops::interpolate(image,{w,h,3,1},sd::ops::InterpolateMode::Bicubic);
        sd::Tensor<float> pixels({w,h,channels,1});
        const int64_t plane=int64_t(w)*h;
        sd::Tensor<float> m;
        if(channels==4) m=sd::ops::interpolate(mask,{w,h,mask.shape()[2],1},sd::ops::InterpolateMode::Nearest);
        for(int64_t i=0;i<plane;++i) {
            bool cut=channels==4&&m.data()[i]>=0.5f;
            for(int c=0;c<3;++c) pixels.data()[c*plane+i]=cut&&masked_input?0.f:2.f*std::clamp(rgb.data()[c*plane+i],0.f,1.f)-1.f;
            if(channels==4) pixels.data()[3*plane+i]=cut?1.f:-1.f;
        }
        constexpr size_t nodes=4096;
        auto* ctx=ggml_init({ggml_tensor_overhead()*nodes+ggml_graph_overhead_custom(nodes,false),nullptr,true});
        check(ctx!=nullptr,"conditioning graph allocation failed");
        std::unique_ptr<ggml_context,decltype(&ggml_free)> holder(ctx,ggml_free);
        auto* graph=ggml_new_graph_custom(ctx,nodes,false);
        auto* input=ggml_new_tensor_4d(ctx,GGML_TYPE_F32,w,h,channels,1); ggml_set_input(input);
        const std::string p="lllite_conditioning1.";
        auto conv=[&](ggml_tensor* x,std::string name,int out,int k,int stride,int pad) {
            auto* wt=get(p+name+".weight",{k,k,x->ne[2],out});
            auto* bias=get(p+name+".bias",{out});
            auto* y=ggml_conv_2d(ctx,wt,x,stride,stride,pad,pad,1,1);
            return ggml_add(ctx,y,ggml_reshape_4d(ctx,bias,1,1,out,1));
        };
        auto gn=[&](ggml_tensor* x,std::string name) {
            int64_t c=x->ne[2]; int groups=8; while(c%groups) groups/=2;
            auto* y=ggml_group_norm(ctx,x,groups,1e-5f);
            return ggml_add(ctx,ggml_mul(ctx,y,ggml_reshape_4d(ctx,get(p+name+".weight",{c}),1,1,c,1)),ggml_reshape_4d(ctx,get(p+name+".bias",{c}),1,1,c,1));
        };
        auto* x=ggml_silu(ctx,gn(conv(input,"conv1",cond_dim/2,4,4,0),"norm1"));
        x=ggml_silu(ctx,gn(conv(x,"conv2",cond_dim/2,3,1,1),"norm2"));
        x=ggml_silu(ctx,gn(conv(x,"conv3",cond_dim,4,4,0),"norm3"));
        for(int b=0;b<resblocks;++b) {
            auto r="resblocks."+std::to_string(b)+".";
            auto* y=conv(ggml_silu(ctx,gn(x,r+"norm1")),r+"conv1",cond_dim,3,1,1);
            y=conv(ggml_silu(ctx,gn(y,r+"norm2")),r+"conv2",cond_dim,3,1,1);
            x=ggml_add(ctx,x,y);
        }
        x=conv(x,"proj",emb,1,1,0);
        check(x->ne[0]*x->ne[1]==int64_t(w/16)*(h/16),"conditioning shape mismatch");
        x=ggml_cont(ctx,ggml_transpose(ctx,ggml_reshape_2d(ctx,x,x->ne[0]*x->ne[1],emb)));
        x=ggml_norm(ctx,x,1e-5f);
        x=ggml_add(ctx,ggml_mul(ctx,x,get(p+"out_norm.weight",{emb})),get(p+"out_norm.bias",{emb}));
        ggml_set_output(x); ggml_build_forward_expand(graph,x);
        auto* backend=ggml_backend_cpu_init();
        check(backend!=nullptr,"CPU backend initialization failed");
        std::unique_ptr<ggml_backend,decltype(&ggml_backend_free)> bh(backend,ggml_backend_free);
        ggml_backend_cpu_set_n_threads(backend,threads);
        auto* alloc=ggml_gallocr_new(ggml_backend_cpu_buffer_type());
        std::unique_ptr<ggml_gallocr,decltype(&ggml_gallocr_free)> ah(alloc,ggml_gallocr_free);
        check(ggml_gallocr_alloc_graph(alloc,graph),"conditioning graph buffer allocation failed");
        ggml_backend_tensor_set(input,pixels.data(),0,ggml_nbytes(input));
        check(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS,"conditioning CNN computation failed");
        condition=sd::Tensor<float>({emb,x->ne[1]});
        ggml_backend_tensor_get(x,condition.data(),0,ggml_nbytes(x));
        for(int64_t i=0;i<condition.numel();++i) check(std::isfinite(condition.data()[i]),"non-finite conditioning");
        cached_w=w;cached_h=h;cached_hash=key;
        LOG_INFO("Anima LLLite: conditioning %dx%d -> %lld tokens x %d",w,h,(long long)x->ne[1],emb);
    }
};
struct LLLiteState {
    const LLLiteAdapter::Block* block=nullptr;
    ggml_tensor* condition=nullptr;
    float strength=1.f;
};
}
