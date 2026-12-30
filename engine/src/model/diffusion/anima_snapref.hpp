#ifndef __SD_MODEL_DIFFUSION_ANIMA_SNAPREF_HPP__
#define __SD_MODEL_DIFFUSION_ANIMA_SNAPREF_HPP__

// SnapRef (https://github.com/ArcAnima/SnapRef) for Anima: a one-image reference adapter.
//
// Ported to C++ / ggml from the SnapRef ComfyUI node (comfyui_nodes/snapref/__init__.py and simple.py,
// commit 17f91ee), Copyright ArcAnima, licensed under the Apache License 2.0 (see LICENSE-SnapRef).
// Native CPU support for cs, char, style, duo, char_duo. Mode-gated branches are additive;
// target branches run only when the target reads the reference. Mix reads per-picture modes and weights;
// CPU uses the equivalent concatenated additive-mask softmax. Separate ref_guidance is not implemented. LoRA matrices can be Q8_0; cached reference K/V are F16.
//
// The reference image is run once through the DiT with the adapter's "ref" LoRA at t = 0 (and the mode
// embedding added to the timestep embedding); the self-attention K/V of every block are kept. While sampling,
// the target tokens attend to [reference K/V ; their own K/V] and the adapter's "tgt" LoRA is on.
// This file reads the adapter (anima_ref_kv/1 safetensors) and holds its LoRA matrices.

#include <algorithm>
#include <atomic>
#include <thread>
#include <stdexcept>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#elif defined(_WIN32)
#include "core/anima_win32.h"
#include <process.h>
#include <filesystem>
#endif

#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "json.hpp"

#include "core/util.h"

namespace Anima {

    struct SnapRefLoraPart {
        ggml_tensor* down = nullptr;  // ne = [in, rank]
        ggml_tensor* up   = nullptr;  // ne = [rank, out]
        float scale       = 1.f;      // alpha / rank
    };

    struct SnapRefLora : SnapRefLoraPart {
        std::vector<SnapRefLoraPart> branches; // separate low-rank products, in metadata order
    };

    // The LoRA of one stream on one transformer block (missing entries stay empty).
    struct SnapRefBlockLora {
        SnapRefLora self_q, self_k, self_v, self_o, cross_q, cross_o, mlp1, mlp2;
    };

    // How a self-attention layer uses the reference this call.
    struct SnapRefAttention {
        enum class Mode { NONE,
                          RECORD,
                          ATTEND };
        Mode mode = Mode::NONE;
        std::string name;                  // cache prefix; the layer appends ".<block>.k" / ".v"
        std::vector<int64_t> ref_lengths;     // ATTEND: tokens of every cached reference, in order
        std::vector<std::string> ref_names;  // ATTEND: cache prefix of every reference, in order
        std::vector<ggml_tensor*> ref_pe;    // ATTEND: RoPE of every reference (K is kept without it, so that it fits any size)
        const std::map<std::string, ggml_tensor*>* files = nullptr;  // ATTEND: K/V mapped from files, by cache name
        ggml_type type     = GGML_TYPE_F16;
        std::vector<int> ref_firsts; // mix: zero-based first reading block for each reference
        int style_first = 0;
        ggml_tensor* mask_early = nullptr; // only early-visible references (no style)
        ggml_tensor* mask  = nullptr;  // ATTEND: additive key bias [n_kv, 1] (log strength on the reference keys), or null
    };

    struct SnapRefBlockState {
        const SnapRefBlockLora* lora = nullptr;
        const SnapRefAttention* attn = nullptr;
        int block                    = 0;
        bool last                    = false;
    };

    __STATIC_INLINE__ ggml_tensor* snapref_lora_part(ggml_context* ctx, const SnapRefLoraPart& lora, ggml_tensor* x, ggml_tensor* out) {
        if (lora.down == nullptr) return out;
        auto h = ggml_mul_mat(ctx, lora.down, x);
        h = ggml_mul_mat(ctx, lora.up, h);
        if (lora.scale != 1.f) h = ggml_scale(ctx, h, lora.scale);
        return ggml_add(ctx, out, h);
    }

    __STATIC_INLINE__ ggml_tensor* snapref_lora(ggml_context* ctx, const SnapRefLora* lora, ggml_tensor* x, ggml_tensor* out) {
        if (!lora) return out;
        out = snapref_lora_part(ctx, *lora, x, out);
        for (const auto& branch : lora->branches) out = snapref_lora_part(ctx, branch, x, out);
        return out;
    }

    // K/V of one reference in a file (SD_SNAPREF_CACHE), mapped read-only: the reference pass runs once per picture, and
    // the kernel can drop the pages when memory is short. Layout: a 4096-byte header, then k and v of every block.
    class SnapRefFile {
        ggml_context* ctx_            = nullptr;
        ggml_backend_buffer_t buffer_ = nullptr;
        void* map_                    = nullptr;
        size_t size_                  = 0;
#if defined(_WIN32)
        std::unique_ptr<MmapWrapper> win_map_;
#endif

    public:
        static constexpr size_t HEADER = 4096;
        SnapRefFile() = default;
        SnapRefFile(const SnapRefFile&) = delete;
        SnapRefFile& operator=(const SnapRefFile&) = delete;
        ~SnapRefFile() {
            if (buffer_) ggml_backend_buffer_free(buffer_);
            if (ctx_) ggml_free(ctx_);
#if defined(__linux__)
            if (map_) munmap(map_, size_);
#endif
        }
        size_t bytes() const { return size_; }

        static std::string header(const std::string& id, int layers, int64_t dim, int64_t len) {
            std::string h = "anima-snapref-kv/1 f16 " + std::to_string(layers) + " " + std::to_string(dim) + " " + std::to_string(len) + " " + id;
            h.resize(HEADER, '\0');
            return h;
        }

        bool open(const std::string& path, const std::string& id, const std::string& name, int layers, int64_t dim, int64_t len,
                  std::map<std::string, ggml_tensor*>& out) {
#if defined(__linux__) || defined(_WIN32)
            const size_t part = size_t(dim * len) * sizeof(ggml_fp16_t);
            const size_t want = HEADER + part * 2 * size_t(layers);
#if defined(__linux__)
            const int fd      = ::open(path.c_str(), O_RDONLY);
            if (fd < 0) return false;
            struct stat st;
            if (fstat(fd, &st) != 0 || size_t(st.st_size) != want) {
                close(fd);
                return false;
            }
            void* p = mmap(nullptr, want, PROT_READ, MAP_SHARED, fd, 0);
            close(fd);
            if (p == MAP_FAILED) return false;
#else
            win_map_ = MmapWrapper::create(path, false);
            if (!win_map_ || win_map_->size() != want) return false;
            void* p = const_cast<uint8_t*>(win_map_->data());
#endif
            map_  = p;
            size_ = want;
            if (memcmp(p, header(id, layers, dim, len).data(), HEADER) != 0) return false;
#if defined(__linux__)
            madvise(p, want, MADV_WILLNEED);
#endif
            auto* base = static_cast<uint8_t*>(p) + HEADER;
            ctx_       = ggml_init({ggml_tensor_overhead() * (size_t(layers) * 2 + 8), nullptr, true});
            buffer_    = ggml_backend_cpu_buffer_from_ptr(base, want - HEADER);
            if (!ctx_ || !buffer_) return false;
            size_t pos = 0;
            for (int b = 0; b < layers; ++b) {
                for (const char* s : {".k", ".v"}) {
                    auto* t = ggml_new_tensor_2d(ctx_, GGML_TYPE_F16, dim, len);
                    if (ggml_backend_tensor_alloc(buffer_, t, base + pos) != GGML_STATUS_SUCCESS) return false;
                    out[name + "." + std::to_string(b) + s] = t;
                    pos += part;
                }
            }
            return true;
#else
            return false;
#endif
        }

        // Written under another name first, so that an interrupted run never leaves a broken file.
        template <typename Get>
        static bool save(const std::string& path, const std::string& id, int layers, int64_t dim, int64_t len, Get get) {
#if defined(__linux__) || defined(_WIN32)
#if defined(_WIN32)
            const std::string tmp = path + ".tmp" + std::to_string(_getpid());
            FILE* f = _wfopen(std::filesystem::u8path(tmp).c_str(), L"wb");
#else
            const std::string tmp = path + ".tmp" + std::to_string(getpid());
            FILE* f = fopen(tmp.c_str(), "wb");
#endif
            if (!f) return false;
            const std::string h = header(id, layers, dim, len);
            bool ok             = fwrite(h.data(), 1, h.size(), f) == h.size();
            std::vector<uint8_t> raw(size_t(dim * len) * sizeof(ggml_fp16_t));
            for (int b = 0; ok && b < layers; ++b) {
                for (const char* s : {".k", ".v"}) {
                    ggml_tensor* t = get(std::to_string(b) + s);
                    ok             = ok && t != nullptr && ggml_nbytes(t) == raw.size();
                    if (!ok) break;
                    ggml_backend_tensor_get(t, raw.data(), 0, raw.size());
                    ok = fwrite(raw.data(), 1, raw.size(), f) == raw.size();
                }
            }
            ok = (fclose(f) == 0) && ok;
#if defined(_WIN32)
            ok = ok && win32::replace_file(tmp, path);
            if (!ok) win32::remove_file(tmp);
#else
            ok = ok && rename(tmp.c_str(), path.c_str()) == 0;
            if (!ok) remove(tmp.c_str());
#endif
            return ok;
#else
            return false;
#endif
        }
    };

    // Reads the matrices one tensor at a time from the safetensors file (never the whole file), so the large
    // reference LoRA can be loaded for the reference pass and dropped right after it.
    class SnapRefAdapter {
    public:
        struct Entry {
            std::string dtype;
            std::vector<int64_t> shape;
            uint64_t begin = 0, end = 0;
        };

        std::string path;
        nlohmann::json meta;
        int ref_t = 10;
        std::vector<std::string> modes;
        std::map<std::string, Entry> entries;
        uint64_t data_start = 0;

        bool open(const std::string& file) {
            path = file;
            std::ifstream in(file, std::ios::binary);
            if (!in) {
                LOG_ERROR("SnapRef: cannot open %s", file.c_str());
                return false;
            }
            uint64_t header_size = 0;
            in.read(reinterpret_cast<char*>(&header_size), 8);
            if (!in || header_size == 0 || header_size > (64ull << 20)) {
                LOG_ERROR("SnapRef: %s is not a safetensors file", file.c_str());
                return false;
            }
            std::string header(header_size, '\0');
            in.read(header.data(), header_size);
            if (!in) {
                LOG_ERROR("SnapRef: %s is truncated", file.c_str());
                return false;
            }
            data_start = 8 + header_size;
            nlohmann::json j;
            try {
                j = nlohmann::json::parse(header);
            } catch (const std::exception& e) {
                LOG_ERROR("SnapRef: bad safetensors header in %s: %s", file.c_str(), e.what());
                return false;
            }
            std::string meta_text;
            if (j.contains("__metadata__")) {
                const auto& md = j["__metadata__"];
                if (md.contains("snapref")) {
                    meta_text = md["snapref"].get<std::string>();
                } else if (md.contains("anima_ref_kv")) {
                    meta_text = md["anima_ref_kv"].get<std::string>();
                }
            }
            try {
                meta = meta_text.empty() ? nlohmann::json::object() : nlohmann::json::parse(meta_text);
            } catch (const std::exception&) {
                meta = nlohmann::json::object();
            }
            if (meta.value("format", std::string()) != "anima_ref_kv/1") {
                LOG_ERROR("SnapRef: %s is not a SnapRef adapter (anima_ref_kv/1)", file.c_str());
                return false;
            }
            ref_t = meta.value("ref_t", 10);
            modes.clear();
            if (meta.contains("modes")) {
                for (const auto& m : meta["modes"]) {
                    modes.push_back(m.get<std::string>());
                }
            } else {
                modes.push_back("cs");
            }
            for (auto it = j.begin(); it != j.end(); ++it) {
                if (it.key() == "__metadata__") {
                    continue;
                }
                Entry e;
                e.dtype = it.value()["dtype"].get<std::string>();
                for (const auto& d : it.value()["shape"]) {
                    e.shape.push_back(d.get<int64_t>());
                }
                e.begin = it.value()["data_offsets"][0].get<uint64_t>();
                e.end   = it.value()["data_offsets"][1].get<uint64_t>();
                entries.emplace(it.key(), std::move(e));
            }
            return true;
        }

        bool has(const std::string& name) const {
            return entries.count(name) != 0;
        }

        // Tensor as float32 (bf16 / f16 / f32; an FP8 file is not supported).
        bool read_f32(const std::string& name, std::vector<float>& out, std::vector<int64_t>* shape = nullptr) const {
            auto it = entries.find(name);
            if (it == entries.end()) {
                return false;
            }
            const auto& e = it->second;
            int64_t n     = 1;
            for (auto d : e.shape) {
                n *= d;
            }
            const size_t bytes = static_cast<size_t>(e.end - e.begin);
            std::vector<uint8_t> raw(bytes);
            std::ifstream in(path, std::ios::binary);
            in.seekg(static_cast<std::streamoff>(data_start + e.begin));
            in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(bytes));
            if (!in) {
                LOG_ERROR("SnapRef: cannot read %s", name.c_str());
                return false;
            }
            out.resize(static_cast<size_t>(n));
            if (e.dtype == "F32" && bytes == size_t(n) * 4) {
                memcpy(out.data(), raw.data(), bytes);
            } else if (e.dtype == "BF16" && bytes == size_t(n) * 2) {
                ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t*>(raw.data()), out.data(), n);
            } else if (e.dtype == "F16" && bytes == size_t(n) * 2) {
                ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t*>(raw.data()), out.data(), n);
            } else {
                LOG_ERROR("SnapRef: %s has dtype %s, which this build does not read (use the bf16 adapter)", name.c_str(), e.dtype.c_str());
                return false;
            }
            if (shape) {
                *shape = e.shape;
            }
            return true;
        }

        int mode_row(const std::string& mode) const {
            for (size_t i = 0; i < modes.size(); ++i) {
                if (modes[i] == mode) {
                    return static_cast<int>(i);
                }
            }
            return -1;
        }

        static std::string row_mode(const std::string& mode) {
            return mode == "char_duo" ? "char" : mode;
        }
        static bool duo_mode(const std::string& mode) {
            return mode == "duo" || mode == "char_duo";
        }
        static bool branch_mode(const std::string& mode) {
            return mode == "style" || duo_mode(mode);
        }
        // The original ComfyUI adapter uses metadata branches.<name>.modes, stream and combine.
        // char_duo uses the char embedding and duo branches, not a new embedding row.
        std::vector<std::string> branches_for(const std::string& mode, const std::string& stream) const {
            std::vector<std::string> active;
            auto specs = meta.find("branches");
            if (specs == meta.end() || !specs->is_object()) return active;
            const auto gate = mode == "char_duo" ? "duo" : mode;
            // Preserve the order of the adapter's declared mode_lora when provided.
            std::vector<std::string> names;
            if (meta.contains("mode_lora") && meta["mode_lora"].contains(gate) &&
                meta["mode_lora"][gate].contains(stream)) {
                for (const auto& entry : meta["mode_lora"][gate][stream]) {
                    const auto name = entry.get<std::string>();
                    if (name.rfind("branch.", 0) == 0) names.push_back(name.substr(7));
                }
            } else {
                for (auto it = specs->begin(); it != specs->end(); ++it) names.push_back(it.key());
            }
            for (const auto& name : names) {
                if (!specs->contains(name)) throw std::runtime_error("SnapRef: missing branch metadata: " + name);
                const auto& spec = (*specs)[name];
                if (spec.value("stream", std::string()) != stream) continue;
                const auto modes = spec.value("modes", std::vector<std::string>{});
                if (std::find(modes.begin(), modes.end(), gate) == modes.end()) continue;
                if (spec.value("combine", std::string("add")) != "add")
                    throw std::runtime_error("SnapRef: unsupported branch combine: " + name);
                active.push_back(name);
            }
            return active;
        }
        bool check_mode(const std::string& mode) const {
            const auto row = mode_row(row_mode(mode));
            if (row < 0 || (duo_mode(mode) && mode_row("duo") < 0)) {
                LOG_ERROR("SnapRef: %s has no mode '%s'", path.c_str(), mode.c_str());
                return false;
            }
            if (!branch_mode(mode)) return true;
            auto me = entries.find("anima_ref_kv.mode_embed");
            if (me == entries.end() || me->second.shape.size() != 2 || row >= me->second.shape[0] ||
                branches_for(mode, "ref").empty() ||
                (duo_mode(mode) && branches_for(mode, "tgt").empty())) {
                LOG_ERROR("SnapRef: '%s' needs the trained embedding and branch weights", mode.c_str());
                return false;
            }
            return true;
        }
    };

    // LoRA matrices of one stream ("ref" or "tgt") for every block, in a CPU buffer of their own.
    class SnapRefStreamWeights {
    public:
        std::vector<SnapRefBlockLora> blocks, base_blocks; // target without reference uses base only
        ggml_tensor* mode_embed = nullptr;  // [hidden] row of the mode (ref stream only)
        size_t bytes            = 0;

        ~SnapRefStreamWeights() { release(); }

        void release() {
            if (buffer_) {
                ggml_backend_buffer_free(buffer_);
                buffer_ = nullptr;
            }
            if (ctx_) {
                ggml_free(ctx_);
                ctx_ = nullptr;
            }
            blocks.clear();
            base_blocks.clear();
            mode_embed = nullptr;
            bytes      = 0;
        }

        bool loaded() const { return buffer_ != nullptr; }

        // type: GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F32 or GGML_TYPE_Q8_0.
        bool load(const SnapRefAdapter& adapter, const std::string& stream, int num_blocks, ggml_type type, int mode_row,
                  const std::string& mode, const std::vector<std::string>* mix_modes = nullptr, int n_threads = 1) {
            release();
            static const std::vector<std::pair<std::string, SnapRefLora SnapRefBlockLora::*>> targets = {
                {"self_attn.q_proj", &SnapRefBlockLora::self_q},
                {"self_attn.k_proj", &SnapRefBlockLora::self_k},
                {"self_attn.v_proj", &SnapRefBlockLora::self_v},
                {"self_attn.output_proj", &SnapRefBlockLora::self_o},
                {"cross_attn.q_proj", &SnapRefBlockLora::cross_q},
                {"cross_attn.output_proj", &SnapRefBlockLora::cross_o},
                {"mlp.layer1", &SnapRefBlockLora::mlp1},
                {"mlp.layer2", &SnapRefBlockLora::mlp2},
            };
            struct Pending {
                ggml_tensor* tensor;
                std::string name;
            };
            std::vector<Pending> pending;
            std::vector<std::string> branches;
            if (mix_modes) {
                for (const auto& role : *mix_modes)
                    for (const auto& branch : adapter.branches_for(role, stream))
                        if (std::find(branches.begin(), branches.end(), branch)==branches.end()) branches.push_back(branch);
            } else branches=adapter.branches_for(mode, stream);
            const size_t n_tensors = size_t(num_blocks) * targets.size() * 2 * (1 + branches.size()) + 1;
            ggml_init_params params{ggml_tensor_overhead() * (n_tensors + 8), nullptr, true};
            ctx_ = ggml_init(params);
            if (!ctx_) return false;
            blocks.assign(num_blocks, SnapRefBlockLora{});
            auto load_part = [&](SnapRefLoraPart& l, const std::string& root,
                                 const char* down_key, const char* up_key, bool branch) -> bool {
                auto dit = adapter.entries.find(root + down_key);
                auto uit = adapter.entries.find(root + up_key);
                if (dit == adapter.entries.end() || uit == adapter.entries.end()) {
                    LOG_ERROR("SnapRef: incomplete LoRA at %s", root.c_str());
                    return false;
                }
                const auto& ds = dit->second.shape; // [rank, in]
                const auto& us = uit->second.shape; // [out, rank]
                if (ds.size() != 2 || us.size() != 2 || ds[0] != us[1] ||
                    ds[0] <= 0 || ds[1] <= 0 || us[0] <= 0) {
                    LOG_ERROR("SnapRef: bad LoRA shape at %s", root.c_str());
                    return false;
                }
                ggml_type t_down = type, t_up = type;
                if (ggml_is_quantized(type)) {
                    if (ds[1] % ggml_blck_size(type) != 0) t_down = GGML_TYPE_F16;
                    if (us[1] % ggml_blck_size(type) != 0) t_up = GGML_TYPE_F16;
                }
                l.down = ggml_new_tensor_2d(ctx_, t_down, ds[1], ds[0]);
                l.up = ggml_new_tensor_2d(ctx_, t_up, us[1], us[0]);
                std::vector<float> alpha;
                if (adapter.read_f32(root + "alpha", alpha) && !alpha.empty()) {
                    l.scale = alpha[0] / float(ds[0]);
                } else if (branch) {
                    LOG_ERROR("SnapRef: missing branch alpha at %s", root.c_str());
                    return false;
                }
                if (!std::isfinite(l.scale)) return false;
                pending.push_back({l.down, root + down_key});
                pending.push_back({l.up, root + up_key});
                return true;
            };
            int found = 0;
            for (int b = 0; b < num_blocks; ++b) {
                for (const auto& [module, field] : targets) {
                    const std::string root = "anima_ref_kv." + stream + ".blocks." + std::to_string(b) + "." + module + ".";
                    if (!adapter.has(root + "lora_down") && !adapter.has(root + "lora_up")) continue;
                    if (!load_part(blocks[b].*field, root, "lora_down", "lora_up", false)) { release(); return false; }
                    ++found;
                }
            }
            if (!found) { LOG_ERROR("SnapRef: no '%s' LoRA", stream.c_str()); release(); return false; }
            base_blocks = blocks; // shallow non-owning tensor pointers; do not duplicate matrix storage
            for (const auto& branch : branches) {
                int count = 0;
                const std::string prefix = "anima_ref_kv.branch." + branch + ".";
                for (int b = 0; b < num_blocks; ++b) {
                    for (const auto& [module, field] : targets) {
                        const auto root = prefix + "blocks." + std::to_string(b) + "." + module + ".";
                        if (!adapter.has(root + "down") && !adapter.has(root + "up")) continue;
                        auto& l = blocks[b].*field;
                        SnapRefLoraPart part;
                        if (!load_part(part, root, "down", "up", true)) { release(); return false; }
                        if (l.down && (part.down->ne[0] != l.down->ne[0] || part.up->ne[1] != l.up->ne[1])) {
                            LOG_ERROR("SnapRef: branch/base shape mismatch at %s", root.c_str()); release(); return false;
                        }
                        l.branches.push_back(part);
                        ++count;
                    }
                }
                // Do not silently ignore unknown or missing branch projections.
                int declared = 0;
                for (const auto& entry : adapter.entries)
                    if (entry.first.rfind(prefix, 0) == 0 && entry.first.size() >= 5 &&
                        entry.first.substr(entry.first.size() - 5) == ".down") ++declared;
                if (!count || count != declared) {
                    LOG_ERROR("SnapRef: branch '%s' loaded %d of %d projections", branch.c_str(), count, declared);
                    release(); return false;
                }
                LOG_INFO("SnapRef: mode %s, %s branch %s: %d additive projections", mode.c_str(), stream.c_str(), branch.c_str(), count);
            }
            if (mode_row >= 0 && adapter.has("anima_ref_kv.mode_embed")) {
                const auto& s = adapter.entries.at("anima_ref_kv.mode_embed").shape;
                if (s.size() == 2 && mode_row < s[0]) {
                    mode_embed = ggml_new_tensor_1d(ctx_, GGML_TYPE_F32, s[1]);
                }
            }
            buffer_ = ggml_backend_alloc_ctx_tensors_from_buft(ctx_, ggml_backend_cpu_buffer_type());
            if (!buffer_) {
                LOG_ERROR("SnapRef: out of memory for the %s LoRA", stream.c_str());
                release();
                return false;
            }
            bytes = ggml_backend_buffer_get_size(buffer_);
            std::atomic<size_t> next{0};
            std::atomic<bool> ok{true};
            const auto convert = [&] {
                std::vector<float> values;
                std::vector<uint8_t> converted;
                for (size_t i; ok.load() && (i = next.fetch_add(1)) < pending.size();) {
                    const auto& p = pending[i];
                if (!adapter.read_f32(p.name, values)) {
                    ok = false;
                    return;
                }
                const int64_t ne0 = p.tensor->ne[0], ne1 = p.tensor->ne[1];
                converted.resize(ggml_nbytes(p.tensor));
                switch (p.tensor->type) {
                    case GGML_TYPE_F32:
                        memcpy(converted.data(), values.data(), converted.size());
                        break;
                    case GGML_TYPE_F16:
                        ggml_fp32_to_fp16_row(values.data(), reinterpret_cast<ggml_fp16_t*>(converted.data()), ne0 * ne1);
                        break;
                    case GGML_TYPE_BF16:
                        ggml_fp32_to_bf16_row(values.data(), reinterpret_cast<ggml_bf16_t*>(converted.data()), ne0 * ne1);
                        break;
                    default:
                        ggml_quantize_chunk(p.tensor->type, values.data(), converted.data(), 0, ne1, ne0, nullptr);
                        break;
                }
                ggml_backend_tensor_set(p.tensor, converted.data(), 0, converted.size());
                }
            };
            std::vector<std::thread> helpers;
            for(int i=1; i<std::min(n_threads,8); ++i) helpers.emplace_back(convert);
            convert();
            for(auto& t:helpers) t.join();
            if(!ok){release();return false;}
            if (mode_embed) {
                std::vector<float> values;
                std::vector<int64_t> shape;
                if (!adapter.read_f32("anima_ref_kv.mode_embed", values, &shape)) {
                    release();
                    return false;
                }
                ggml_backend_tensor_set(mode_embed, values.data() + size_t(mode_row) * shape[1], 0, ggml_nbytes(mode_embed));
            }
            return true;
        }

    private:
        ggml_context* ctx_              = nullptr;
        ggml_backend_buffer_t buffer_   = nullptr;
    };

}  // namespace Anima

#endif  // __SD_MODEL_DIFFUSION_ANIMA_SNAPREF_HPP__
