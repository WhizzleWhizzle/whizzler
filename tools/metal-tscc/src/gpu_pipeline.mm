#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>

#include "embedded_metallib.hpp"
#include "gpu_pipeline.hpp"
#include "io_util.hpp"
#include "macho.hpp"
#include "meta_parse.hpp"
#include "ts_arm64_enc.h"
#include "ts_common.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>

namespace tscc {

namespace {

using Clock = std::chrono::steady_clock;

inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

inline uint32_t align_up_u32(uint32_t v, uint32_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

inline size_t align_up_sz(size_t v, size_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

inline void append_u32(std::vector<uint32_t>& v, uint32_t w) {
    v.push_back(w);
}

// Emit shared leaf helper: bool _ts_set_contains(const TSCharacterRange* x0, uint32_t w1, int32_t w2)
void emit_helper_set_contains(std::vector<uint32_t>& words) {
    // 0: cbz w1, ret_false (+20)
    // 1: movz w3, #0             ; index = 0
    // loop (2):
    // 2: cmp w1, #1
    // 3: b.ls final_check (+11 -> 14)
    // 4: lsr w4, w1, #1          ; half_size = size >> 1
    // 5: add w5, w3, w4          ; mid_index = index + half_size
    // 6: add x6, x0, x5, lsl #3  ; &ranges[mid_index]
    // 7: ldp w6, w7, [x6, #0]    ; start, end
    // 8: cmp w2, w6
    // 9: b.lt not_gt (+3 -> 12)
    // 10: cmp w2, w7
    // 11: b.le ret_true (+8 -> 19)
    // 12: mov w3, w5             ; lookahead > end => index = mid_index
    // (wait: label not_gt should land at sub w1, w1, w4 = 13!)
    // Let's fix exact indices cleanly:
    // 0: cbz w1, ret_false (21)       -> +21
    // 1: movz w3, #0
    // 2: cmp w1, #1                   ; loop
    // 3: b.ls final_check (15)        -> +12
    // 4: lsr w4, w1, #1
    // 5: add w5, w3, w4
    // 6: add x6, x0, x5, lsl #3
    // 7: ldp w6, w7, [x6, #0]
    // 8: cmp w2, w6
    // 9: b.lt not_gt (13)             -> +4
    // 10: cmp w2, w7
    // 11: b.le ret_true (19)          -> +8
    // 12: mov w3, w5
    // 13: sub w1, w1, w4              ; not_gt
    // 14: b loop (2)                  -> -12
    // 15: add x6, x0, x3, lsl #3      ; final_check
    // 16: ldp w6, w7, [x6, #0]
    // 17: cmp w2, w6
    // 18: b.lt ret_false (21)         -> +3
    // 19: cmp w2, w7
    // 20: cset w0, le
    // 21: ret
    // Oops, ret_true must be separate from 19! Put ret_true at 22, ret_false at 24:
    // 0: cbz w1, ret_false (24)       -> +24
    // 1: movz w3, #0
    // 2: cmp w1, #1                   ; loop
    // 3: b.ls final_check (15)        -> +12
    // 4: lsr w4, w1, #1
    // 5: add w5, w3, w4
    // 6: add x6, x0, x5, lsl #3
    // 7: ldp w6, w7, [x6, #0]
    // 8: cmp w2, w6
    // 9: b.lt not_gt (13)             -> +4
    // 10: cmp w2, w7
    // 11: b.le ret_true (22)          -> +11
    // 12: mov w3, w5
    // 13: sub w1, w1, w4              ; not_gt
    // 14: b loop (2)                  -> -12
    // 15: add x6, x0, x3, lsl #3      ; final_check
    // 16: ldp w6, w7, [x6, #0]
    // 17: cmp w2, w6
    // 18: b.lt ret_false (24)         -> +6
    // 19: cmp w2, w7
    // 20: cset w0, le
    // 21: ret
    // 22: movz w0, #1                 ; ret_true
    // 23: ret
    // 24: movz w0, #0                 ; ret_false
    // 25: ret
    append_u32(words, enc_cbz_w(1u, 24));
    append_u32(words, enc_movz_w(3u, 0u, 0u));
    append_u32(words, enc_cmp_imm_w(1u, 1u, 0u));
    append_u32(words, enc_b_cond(COND_LS, 12));
    append_u32(words, enc_lsr_imm_w(4u, 1u, 1u));
    append_u32(words, enc_add_reg_w(5u, 3u, 4u));
    append_u32(words, enc_add_x_lsl(6u, 0u, 5u, 3u));
    append_u32(words, enc_ldp_off_w(6u, 7u, 6u, 0));
    append_u32(words, enc_cmp_reg_w(2u, 6u));
    append_u32(words, enc_b_cond(COND_LT, 4));
    append_u32(words, enc_cmp_reg_w(2u, 7u));
    append_u32(words, enc_b_cond(COND_LE, 11));
    append_u32(words, enc_mov_w(3u, 5u));
    append_u32(words, enc_sub_reg_w(1u, 1u, 4u));
    append_u32(words, enc_b(-12));
    append_u32(words, enc_add_x_lsl(6u, 0u, 3u, 3u));
    append_u32(words, enc_ldp_off_w(6u, 7u, 6u, 0));
    append_u32(words, enc_cmp_reg_w(2u, 6u));
    append_u32(words, enc_b_cond(COND_LT, 6));
    append_u32(words, enc_cmp_reg_w(2u, 7u));
    append_u32(words, enc_cset_w(0u, COND_LE));
    append_u32(words, enc_ret());
    append_u32(words, enc_movz_w(0u, 1u, 0u));
    append_u32(words, enc_ret());
    append_u32(words, enc_movz_w(0u, 0u, 0u));
    append_u32(words, enc_ret());
}

// Emit shared leaf helper: int32_t _ts_adv_map(const uint32_t* x0, uint32_t w1, int32_t w2)
// Entries are (target_state << 16) | key_u16 sorted ascending by key_u16.
// Returns target_state (0..65535) or -1 (0xFFFFFFFF) if not found.
void emit_helper_adv_map(std::vector<uint32_t>& words) {
    // 0: lsr w6, w2, #16
    // 1: cbnz w6, not_found (17)  -> +16
    // 2: movz w3, #0              ; lo = 0
    // 3: cmp w3, w1               ; loop
    // 4: b.hs not_found (17)      -> +13
    // 5: add w4, w3, w1
    // 6: lsr w4, w4, #1           ; mid = (lo + hi) >> 1
    // 7: ldr w5, [x0, x4, lsl #2] ; packed entry
    // 8: uxth w6, w5              ; key
    // 9: cmp w2, w6
    // 10: b.eq found (15)         -> +5
    // 11: b.lo go_left (14)       -> +3
    // 12: add w3, w4, #1          ; lo = mid + 1
    // 13: b loop (3)              -> -10
    // 14: mov w1, w4              ; go_left: hi = mid
    // (oops need b loop after 14 -> put b loop at 15, found at 16, not_found at 18!)
    // Re-check:
    // 0: lsr w6, w2, #16
    // 1: cbnz w6, not_found (18)  -> +17
    // 2: movz w3, #0
    // 3: cmp w3, w1               ; loop
    // 4: b.hs not_found (18)      -> +14
    // 5: add w4, w3, w1
    // 6: lsr w4, w4, #1
    // 7: ldr w5, [x0, x4, lsl #2]
    // 8: uxth w6, w5
    // 9: cmp w2, w6
    // 10: b.eq found (16)         -> +6
    // 11: b.lo go_left (14)       -> +3
    // 12: add w3, w4, #1
    // 13: b loop (3)              -> -10
    // 14: mov w1, w4              ; go_left
    // 15: b loop (3)              -> -12
    // 16: lsr w0, w5, #16         ; found
    // 17: ret
    // 18: movn w0, #0             ; not_found (-1)
    // 19: ret
    append_u32(words, enc_lsr_imm_w(6u, 2u, 16u));
    append_u32(words, enc_cbnz_w(6u, 17));
    append_u32(words, enc_movz_w(3u, 0u, 0u));
    append_u32(words, enc_cmp_reg_w(3u, 1u));
    append_u32(words, enc_b_cond(COND_HS, 14));
    append_u32(words, enc_add_reg_w(4u, 3u, 1u));
    append_u32(words, enc_lsr_imm_w(4u, 4u, 1u));
    append_u32(words, enc_ldr_reg_lsl2_w(5u, 0u, 4u));
    append_u32(words, enc_uxth_w(6u, 5u));
    append_u32(words, enc_cmp_reg_w(2u, 6u));
    append_u32(words, enc_b_cond(COND_EQ, 6));
    append_u32(words, enc_b_cond(COND_LO, 3));
    append_u32(words, enc_add_imm_w(3u, 4u, 1u, 0u));
    append_u32(words, enc_b(-10));
    append_u32(words, enc_mov_w(1u, 4u));
    append_u32(words, enc_b(-12));
    append_u32(words, enc_lsr_imm_w(0u, 5u, 16u));
    append_u32(words, enc_ret());
    append_u32(words, enc_movn_w(0u, 0u, 0u));
    append_u32(words, enc_ret());
}

void add_chunks_for_range(
    std::vector<ChunkJob>& out,
    uint32_t file_id,
    uint32_t sec_start,
    uint32_t sec_end,
    uint32_t aux = 0u
) {
    if (sec_end <= sec_start) return;
    for (uint32_t pos = sec_start; pos < sec_end; pos += TS_CHUNK_BYTES) {
        uint32_t cend = std::min(pos + TS_CHUNK_BYTES, sec_end);
        out.push_back(ChunkJob{ file_id, pos, cend, sec_start, sec_end, aux, 0u, 0u });
    }
}

void dispatch_1d(
    id<MTLComputeCommandEncoder> enc,
    id<MTLComputePipelineState> pso,
    uint32_t count
) {
    if (count == 0u) return;
    [enc setComputePipelineState:pso];
    NSUInteger tg = std::min<NSUInteger>(256u, pso.maxTotalThreadsPerThreadgroup);
    [enc dispatchThreads:MTLSizeMake(count, 1, 1)
   threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
}

template <typename Fn>
void parallel_for(size_t n, Fn&& fn) {
    if (n <= 1) {
        for (size_t i = 0; i < n; ++i) fn(i);
        return;
    }
    unsigned hw = std::thread::hardware_concurrency();
    size_t nthreads = std::min<size_t>(n, hw > 0 ? std::min<unsigned>(hw, 10u) : 8u);
    std::atomic<size_t> next{0};
    std::vector<std::thread> threads;
    threads.reserve(nthreads);
    for (size_t t = 0; t < nthreads; ++t) {
        threads.emplace_back([&]() {
            while (true) {
                size_t i = next.fetch_add(1, std::memory_order_relaxed);
                if (i >= n) break;
                fn(i);
            }
        });
    }
    for (auto& th : threads) th.join();
}

} // namespace

struct PreparedJob {
    size_t      orig_idx = 0;
    std::string raw_input_path;
    std::string raw_output_path;
    std::string resolved_input;
    std::string resolved_output;
    std::string resolved_depfile;
    std::string resolved_header;
    std::string dep_target;
    bool        hide_symbols = false;
};

struct MetalTsCompiler::Impl {
    id<MTLDevice>       device = nil;
    id<MTLCommandQueue> queue  = nil;
    id<MTLLibrary>      lib    = nil;

    id<MTLComputePipelineState> pso_find_sections     = nil;
    id<MTLComputePipelineState> pso_scan_pt           = nil;
    id<MTLComputePipelineState> pso_scan_spt          = nil;
    id<MTLComputePipelineState> pso_scan_pa           = nil;
    id<MTLComputePipelineState> pso_scan_lex_cases    = nil;
    id<MTLComputePipelineState> pso_mat_pt            = nil;
    id<MTLComputePipelineState> pso_mat_spt           = nil;
    id<MTLComputePipelineState> pso_mat_pa            = nil;
    id<MTLComputePipelineState> pso_mat_lm            = nil;
    id<MTLComputePipelineState> pso_mat_sm            = nil;
    id<MTLComputePipelineState> pso_mat_pid           = nil;
    id<MTLComputePipelineState> pso_mat_cr            = nil;
    id<MTLComputePipelineState> pso_codegen_lex_cases = nil;

    id<MTLComputePipelineState> make_pso(
        NSString* name,
        id<MTLBinaryArchive> archive,
        bool archive_loaded,
        bool& archive_dirty,
        std::string& err
    ) {
        NSError* nserr = nil;
        id<MTLFunction> fn = [lib newFunctionWithName:name];
        if (!fn) {
            err = "Missing Metal kernel function: " + std::string([name UTF8String]);
            return nil;
        }
        MTLComputePipelineDescriptor* desc = [[MTLComputePipelineDescriptor alloc] init];
        desc.computeFunction = fn;
        if (archive) {
            desc.binaryArchives = @[ archive ];
        }

        id<MTLComputePipelineState> pso = nil;
        if (archive && archive_loaded) {
            NSError* miss_err = nil;
            pso = [device newComputePipelineStateWithDescriptor:desc
                                                        options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                     reflection:nil
                                                          error:&miss_err];
        }
        if (!pso) {
            pso = [device newComputePipelineStateWithDescriptor:desc
                                                        options:MTLPipelineOptionNone
                                                     reflection:nil
                                                          error:&nserr];
            if (!pso) {
                err = "Failed to compile PSO " + std::string([name UTF8String]) + ": " +
                      (nserr ? std::string([[nserr localizedDescription] UTF8String]) : "unknown");
                return nil;
            }
            if (archive) {
                NSError* add_err = nil;
                if ([archive addComputePipelineFunctionsWithDescriptor:desc error:&add_err]) {
                    archive_dirty = true;
                }
            }
        }
        return pso;
    }

    // Reusable scratch buffer pool so warm iterations avoid repeated kernel VM zero-faulting
    struct PoolBuf { id<MTLBuffer> buf = nil; size_t cap = 0; };
    std::unordered_map<int, PoolBuf> pool_;

    id<MTLBuffer> get_buf(int slot, size_t bytes, bool zero_if_reused = false) {
        size_t sz = std::max<size_t>(bytes, 64u);
        auto& pb = pool_[slot];
        if (!pb.buf || pb.cap < sz) {
            size_t alloc_sz = align_up_sz(sz, 4096u);
            pb.buf = [device newBufferWithLength:alloc_sz options:MTLResourceStorageModeShared];
            pb.cap = alloc_sz;
            // New MTLBuffer pages are kernel-zeroed automatically
        } else if (zero_if_reused && bytes > 0) {
            std::memset([pb.buf contents], 0, bytes);
        }
        return pb.buf;
    }

    bool prepare_and_read(
        const std::vector<CompileJobSpec>& jobs,
        const CompileOptions& opts,
        bool partial_mode,
        std::vector<PreparedJob>& out_prep,
        std::vector<FileScanRange>& out_ranges,
        __strong id<MTLBuffer>& out_slab,
        size_t& out_slab_bytes,
        size_t& out_total_src,
        double& out_read_ms,
        std::vector<CompileJobResult>* partial_results,
        std::string& err
    );

    bool run_once(
        id<MTLBuffer> src_slab,
        size_t slab_bytes,
        const std::vector<FileScanRange>& scan_ranges,
        const std::vector<PreparedJob>& prep_jobs,
        const CompileOptions& opts,
        bool partial_mode,
        std::vector<CompileJobResult>* partial_results,
        size_t total_src_bytes,
        double read_ms,
        StageTimings& tm,
        std::string& err
    );
};

MetalTsCompiler::MetalTsCompiler() : impl_(std::make_unique<Impl>()) {}
MetalTsCompiler::~MetalTsCompiler() = default;

std::string MetalTsCompiler::device_name() const {
    if (!impl_ || !impl_->device) return "none";
    return std::string([[impl_->device name] UTF8String]);
}

bool MetalTsCompiler::init(
    const std::string& exe_dir,
    std::string& err,
    double* init_ms_out,
    const std::string& cache_dir
) {
    @autoreleasepool {
        auto t0 = Clock::now();
        impl_->device = MTLCreateSystemDefaultDevice();
        if (!impl_->device) {
            err = "No Apple Metal GPU device available";
            return false;
        }
        impl_->queue = [impl_->device newCommandQueue];
        if (!impl_->queue) {
            err = "Failed to create Metal command queue";
            return false;
        }

        // Prefer external ts_shaders.metallib beside executable if present; else embedded metallib.
        NSError* nserr = nil;
        std::string ext_lib_path = exe_dir + "/ts_shaders.metallib";
        if (::access(ext_lib_path.c_str(), R_OK) == 0) {
            NSURL* lib_url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:ext_lib_path.c_str()]];
            impl_->lib = [impl_->device newLibraryWithURL:lib_url error:&nserr];
            if (!impl_->lib) {
                err = "Failed to load Metal library " + ext_lib_path + ": " +
                      (nserr ? std::string([[nserr localizedDescription] UTF8String]) : "unknown");
                return false;
            }
        } else {
            if (kEmbeddedMetallibSize == 0) {
                err = "Embedded Metal shader library is empty and no external ts_shaders.metallib found";
                return false;
            }
            dispatch_data_t ddata = dispatch_data_create(
                kEmbeddedMetallib,
                kEmbeddedMetallibSize,
                nullptr,
                DISPATCH_DATA_DESTRUCTOR_DEFAULT
            );
            impl_->lib = [impl_->device newLibraryWithData:ddata error:&nserr];
            if (!impl_->lib) {
                err = "Failed to load embedded Metal shader library: " +
                      (nserr ? std::string([[nserr localizedDescription] UTF8String]) : "unknown");
                return false;
            }
        }

        // Open or create MTLBinaryArchive cache at <effective_cache_dir>/metal-tscc-v1.binarchive
        std::string effective_cache_dir = cache_dir.empty() ? exe_dir : cache_dir;
        if (!effective_cache_dir.empty()) {
            std::error_code ec;
            std::filesystem::create_directories(effective_cache_dir, ec);
        }
        std::string cache_path = effective_cache_dir.empty()
            ? "metal-tscc-v1.binarchive"
            : (effective_cache_dir + "/metal-tscc-v1.binarchive");
        NSURL* cache_url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:cache_path.c_str()]];
        MTLBinaryArchiveDescriptor* bdesc = [[MTLBinaryArchiveDescriptor alloc] init];
        bool cache_loaded = (::access(cache_path.c_str(), R_OK) == 0);
        if (cache_loaded) {
            bdesc.url = cache_url;
        }
        NSError* arch_err = nil;
        id<MTLBinaryArchive> archive = [impl_->device newBinaryArchiveWithDescriptor:bdesc error:&arch_err];
        if (!archive && cache_loaded) {
            bdesc.url = nil;
            archive = [impl_->device newBinaryArchiveWithDescriptor:bdesc error:&arch_err];
            cache_loaded = false;
        }
        bool archive_dirty = false;

        auto load = [&](__strong id<MTLComputePipelineState>& dst, NSString* nm) -> bool {
            dst = impl_->make_pso(nm, archive, cache_loaded, archive_dirty, err);
            return dst != nil;
        };

        if (!load(impl_->pso_find_sections,     @"k_find_sections") ||
            !load(impl_->pso_scan_pt,           @"k_scan_parse_table") ||
            !load(impl_->pso_scan_spt,          @"k_scan_small_parse_table") ||
            !load(impl_->pso_scan_pa,           @"k_scan_parse_actions") ||
            !load(impl_->pso_scan_lex_cases,    @"k_scan_lex_cases") ||
            !load(impl_->pso_mat_pt,            @"k_mat_parse_table") ||
            !load(impl_->pso_mat_spt,           @"k_mat_small_parse_table") ||
            !load(impl_->pso_mat_pa,            @"k_mat_parse_actions") ||
            !load(impl_->pso_mat_lm,            @"k_mat_lex_modes") ||
            !load(impl_->pso_mat_sm,            @"k_mat_small_map") ||
            !load(impl_->pso_mat_pid,           @"k_mat_primary_ids") ||
            !load(impl_->pso_mat_cr,            @"k_mat_char_ranges") ||
            !load(impl_->pso_codegen_lex_cases, @"k_codegen_lex_cases")) {
            return false;
        }

        if (archive && archive_dirty) {
            // Best-effort atomic archive write; silently skip if cache_dir is unwritable.
            std::string tmp_cache = cache_path + ".tmp." + std::to_string(::getpid());
            NSURL* tmp_url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:tmp_cache.c_str()]];
            NSError* ser_err = nil;
            if ([archive serializeToURL:tmp_url error:&ser_err]) {
                if (::rename(tmp_cache.c_str(), cache_path.c_str()) != 0) {
                    ::unlink(tmp_cache.c_str());
                }
            } else {
                ::unlink(tmp_cache.c_str());
            }
        }
        if (init_ms_out) *init_ms_out = ms_since(t0);
        return true;
    }
}

bool MetalTsCompiler::Impl::run_once(
    id<MTLBuffer> src_slab,
    size_t slab_bytes,
    const std::vector<FileScanRange>& scan_ranges,
    const std::vector<PreparedJob>& prep_jobs,
    const CompileOptions& opts,
    bool partial_mode,
    std::vector<CompileJobResult>* partial_results,
    size_t total_src_bytes,
    double read_ms,
    StageTimings& tm,
    std::string& err
) {
    @autoreleasepool {
        auto t_total = Clock::now();
        const uint32_t nfiles_init = static_cast<uint32_t>(prep_jobs.size());
        tm = StageTimings{};
        tm.read_slab_ms    = read_ms;
        tm.total_src_bytes = total_src_bytes;
        tm.file_count      = nfiles_init;

        if (nfiles_init == 0u) {
            tm.total_ms = read_ms + ms_since(t_total);
            return true;
        }

        const uint8_t* src_ptr = static_cast<const uint8_t*>([src_slab contents]);
        id<MTLBuffer> err_buf = get_buf(0, 16, true);

        // ====================================================================
        // GPU Stage 0: Coalesced 16B SWAR scan for all column-0 section markers
        // ====================================================================
        auto t_s0 = Clock::now();
        id<MTLBuffer> s0_files_buf  = get_buf(1, scan_ranges.size() * sizeof(FileScanRange));
        id<MTLBuffer> markers_buf   = get_buf(2, size_t(nfiles_init) * TS_MAX_MARKERS_PER_FILE * sizeof(SectionMarker));
        id<MTLBuffer> mcnt_buf      = get_buf(3, size_t(nfiles_init) * sizeof(uint32_t), true);
        std::memcpy([s0_files_buf contents], scan_ranges.data(), scan_ranges.size() * sizeof(FileScanRange));

        uint32_t num_u4 = static_cast<uint32_t>(slab_bytes / 16u);
        uint32_t slab_bytes_u32 = static_cast<uint32_t>(slab_bytes);
        id<MTLCommandBuffer> cb0 = [queue commandBuffer];
        {
            id<MTLComputeCommandEncoder> enc = [cb0 computeCommandEncoder];
            [enc setBuffer:src_slab     offset:0 atIndex:0];
            [enc setBuffer:src_slab     offset:0 atIndex:1];
            [enc setBuffer:s0_files_buf offset:0 atIndex:2];
            [enc setBuffer:markers_buf  offset:0 atIndex:3];
            [enc setBuffer:mcnt_buf     offset:0 atIndex:4];
            [enc setBuffer:err_buf      offset:0 atIndex:5];
            [enc setBytes:&num_u4         length:sizeof(num_u4)         atIndex:6];
            [enc setBytes:&nfiles_init    length:sizeof(nfiles_init)    atIndex:7];
            [enc setBytes:&slab_bytes_u32 length:sizeof(slab_bytes_u32) atIndex:8];
            dispatch_1d(enc, pso_find_sections, num_u4);
            [enc endEncoding];
        }
        [cb0 commit];
        [cb0 waitUntilCompleted];
        tm.gpu_sec_scan_wall = ms_since(t_s0);
        tm.gpu_sec_scan_gpu  = (cb0.GPUEndTime - cb0.GPUStartTime) * 1000.0;

        auto format_gpu_err = [&](const char* stage, const std::vector<PreparedJob>& cur_jobs) -> std::string {
            const uint32_t* e = static_cast<const uint32_t*>([err_buf contents]);
            return std::string("GPU error in ") + stage + ": code=" + std::to_string(e[1]) +
                   " file_id=" + std::to_string(e[2]) +
                   " (" + (e[2] < cur_jobs.size() ? cur_jobs[e[2]].raw_input_path : "?") + ")" +
                   " byte_off=" + std::to_string(e[3]);
        };

        const auto* markers_ptr = static_cast<const SectionMarker*>([markers_buf contents]);
        const auto* mcnt_ptr    = static_cast<const uint32_t*>([mcnt_buf contents]);

        std::vector<uint8_t> s0_ok(nfiles_init, 1u);
        if (!partial_mode) {
            const uint32_t* e = static_cast<const uint32_t*>([err_buf contents]);
            if (e[0] != 0u) {
                err = format_gpu_err("Stage 0 (section scan)", prep_jobs);
                return false;
            }
        } else {
            for (uint32_t fi = 0; fi < nfiles_init; ++fi) {
                if (mcnt_ptr[fi] > TS_MAX_MARKERS_PER_FILE) {
                    s0_ok[fi] = 0u;
                    (*partial_results)[prep_jobs[fi].orig_idx] = {
                        false, "Not a tree-sitter parser (section marker overflow)"
                    };
                }
            }
        }

        // ====================================================================
        // Host Parallel Metadata & Enum Hash Table Parse (only ~3% of bytes!)
        // ====================================================================
        auto t_meta = Clock::now();
        std::vector<ParsedGrammarMeta> all_metas(nfiles_init);
        std::vector<std::string> meta_errs(nfiles_init);
        std::vector<uint8_t> meta_ok(nfiles_init, 0u);
        std::atomic<bool> meta_failed{false};

        parallel_for(nfiles_init, [&](size_t fi) {
            if (!s0_ok[fi]) return;
            uint32_t cnt = std::min(mcnt_ptr[fi], TS_MAX_MARKERS_PER_FILE);
            if (parse_file_metadata(
                    src_ptr,
                    scan_ranges[fi].slab_off,
                    scan_ranges[fi].byte_len,
                    markers_ptr + scan_ranges[fi].marker_base,
                    cnt,
                    all_metas[fi],
                    meta_errs[fi])) {
                meta_ok[fi] = 1u;
            } else {
                meta_failed.store(true, std::memory_order_relaxed);
            }
        });
        if (!partial_mode && meta_failed.load()) {
            for (uint32_t fi = 0; fi < nfiles_init; ++fi) {
                if (!meta_errs[fi].empty()) {
                    err = prep_jobs[fi].raw_input_path + ": " + meta_errs[fi];
                    return false;
                }
            }
            err = "Metadata parse failed";
            return false;
        }

        std::vector<PreparedJob> vjobs;
        std::vector<ParsedGrammarMeta> vmetas;
        std::vector<FileScanRange> vranges;
        vjobs.reserve(nfiles_init);
        vmetas.reserve(nfiles_init);
        vranges.reserve(nfiles_init);
        for (uint32_t fi = 0; fi < nfiles_init; ++fi) {
            if (meta_ok[fi]) {
                vjobs.push_back(prep_jobs[fi]);
                vmetas.push_back(std::move(all_metas[fi]));
                vranges.push_back(scan_ranges[fi]);
            } else if (partial_mode && s0_ok[fi]) {
                (*partial_results)[prep_jobs[fi].orig_idx] = {
                    false, meta_errs[fi].empty() ? "Metadata parse failed" : meta_errs[fi]
                };
            }
        }
        tm.meta_enum_ms = ms_since(t_meta);

        if (vjobs.empty()) {
            tm.file_count = 0u;
            tm.total_ms = read_ms + ms_since(t_total);
            return true;
        }

        // Stages 1..3 state shared with Stage 4 (wrapped in isolation retry loop for partial_mode)
        struct FnCases {
            std::vector<LexCaseAnchor> anchors;
            uint32_t job_start = 0u;
            uint32_t job_count = 0u;
            uint32_t max_case_id = 0u;
        };
        std::vector<FileGPUDesc> fdescs;
        std::vector<CharRangeDesc> all_crs;
        std::vector<FnCases> fn_cases;
        std::vector<LexCaseJob> case_jobs;
        id<MTLBuffer> out_pt_buf = nil, out_spt_buf = nil, out_pa_buf = nil, out_lm_buf = nil;
        id<MTLBuffer> out_sm_buf = nil, out_pid_buf = nil, out_cr_buf = nil, out_cr_cnts = nil;
        id<MTLBuffer> lex_code_buf = nil, lex_fixup_buf = nil, lex_adv_buf = nil, lex_res_buf = nil;

        auto drop_bad_files = [&](const std::unordered_set<uint32_t>& bad_set) {
            std::vector<PreparedJob> next_jobs;
            std::vector<ParsedGrammarMeta> next_metas;
            std::vector<FileScanRange> next_ranges;
            for (uint32_t fi = 0; fi < vjobs.size(); ++fi) {
                if (bad_set.find(fi) == bad_set.end()) {
                    next_jobs.push_back(std::move(vjobs[fi]));
                    next_metas.push_back(std::move(vmetas[fi]));
                    next_ranges.push_back(vranges[fi]);
                }
            }
            vjobs = std::move(next_jobs);
            vmetas = std::move(next_metas);
            vranges = std::move(next_ranges);
        };

        while (!vjobs.empty()) {
            const uint32_t nfiles = static_cast<uint32_t>(vjobs.size());
            std::memset([err_buf contents], 0, 16);

            // Pack per-file GPU descriptors, enum hash tables, and character range descriptors
            fdescs.assign(nfiles, FileGPUDesc{});
            std::vector<EnumHTEntry> all_ht;
            all_crs.clear();
            uint32_t total_cr_pairs = 0u;
            size_t valid_src_bytes = 0;
            for (uint32_t fi = 0; fi < nfiles; ++fi) {
                const auto& m = vmetas[fi];
                FileGPUDesc& fd = fdescs[fi];
                std::memset(&fd, 0, sizeof(fd));
                fd.src_off           = vranges[fi].slab_off;
                fd.src_len           = vranges[fi].byte_len;
                valid_src_bytes     += vranges[fi].byte_len;
                fd.symbol_count      = m.symbol_count;
                fd.state_count       = m.state_count;
                fd.large_state_count = m.large_state_count;
                fd.abi_version       = m.abi_version;
                fd.ht_base           = static_cast<uint32_t>(all_ht.size());
                fd.ht_mask           = m.ht_mask;
                all_ht.insert(all_ht.end(), m.gpu_ht.begin(), m.gpu_ht.end());

                fd.pt_start  = m.pt_start;  fd.pt_end  = m.pt_end;
                fd.spt_start = m.spt_start; fd.spt_end = m.spt_end;
                fd.pa_start  = m.pa_start;  fd.pa_end  = m.pa_end;
                fd.lm_start  = m.lm_start;  fd.lm_end  = m.lm_end;
                fd.sm_start  = m.sm_start;  fd.sm_end  = m.sm_end;
                fd.pid_start = m.pid_start; fd.pid_end = m.pid_end;
                fd.lex_start = m.lex_start; fd.lex_end = m.lex_end;
                fd.kw_start  = m.kw_start;  fd.kw_end  = m.kw_end;
                fd.out_lm_stride = m.lex_mode_stride;

                fd.cr_base  = static_cast<uint32_t>(all_crs.size());
                fd.cr_count = static_cast<uint32_t>(m.char_ranges.size());
                for (uint32_t ci = 0; ci < m.char_ranges.size(); ++ci) {
                    CharRangeDesc cd{};
                    cd.name_hash    = m.char_ranges[ci].name_hash;
                    cd.src_start    = m.char_ranges[ci].src_start;
                    cd.src_end      = m.char_ranges[ci].src_end;
                    cd.out_pair_off = total_cr_pairs;
                    cd.pair_cap     = m.char_ranges[ci].pair_cap;
                    cd.cr_local_idx = ci;
                    cd.file_id      = fi;
                    total_cr_pairs += cd.pair_cap;
                    all_crs.push_back(cd);
                }
            }

            // ================================================================
            // GPU Stage 1: Parallel Table Pre-Scans + Lex Case Anchor Discovery
            // ================================================================
            auto t_s1 = Clock::now();
            std::vector<ChunkJob> pt_chunks, spt_chunks, pa_chunks, lm_chunks, sm_chunks, pid_chunks, lex_chunks;
            for (uint32_t fi = 0; fi < nfiles; ++fi) {
                const auto& fd = fdescs[fi];
                add_chunks_for_range(pt_chunks,  fi, fd.pt_start,  fd.pt_end);
                add_chunks_for_range(spt_chunks, fi, fd.spt_start, fd.spt_end);
                add_chunks_for_range(pa_chunks,  fi, fd.pa_start,  fd.pa_end);
                add_chunks_for_range(lm_chunks,  fi, fd.lm_start,  fd.lm_end);
                add_chunks_for_range(sm_chunks,  fi, fd.sm_start,  fd.sm_end);
                add_chunks_for_range(pid_chunks, fi, fd.pid_start, fd.pid_end);
                add_chunks_for_range(lex_chunks, fi, fd.lex_start, fd.lex_end, 0u);
                if (fd.kw_end > fd.kw_start) {
                    add_chunks_for_range(lex_chunks, fi, fd.kw_start, fd.kw_end, 1u);
                }
            }

            const uint32_t n_pt  = static_cast<uint32_t>(pt_chunks.size());
            const uint32_t n_spt = static_cast<uint32_t>(spt_chunks.size());
            const uint32_t n_pa  = static_cast<uint32_t>(pa_chunks.size());
            const uint32_t n_lex_sc = static_cast<uint32_t>(lex_chunks.size());
            const uint32_t anchor_cap = std::max<uint32_t>(65536u, static_cast<uint32_t>(valid_src_bytes / 64u));

            id<MTLBuffer> pt_chunks_buf  = get_buf(10, pt_chunks.size()  * sizeof(ChunkJob));
            id<MTLBuffer> spt_chunks_buf = get_buf(11, spt_chunks.size() * sizeof(ChunkJob));
            id<MTLBuffer> pa_chunks_buf  = get_buf(12, pa_chunks.size()  * sizeof(ChunkJob));
            id<MTLBuffer> lex_chunks_buf = get_buf(13, lex_chunks.size() * sizeof(ChunkJob));
            if (!pt_chunks.empty())  std::memcpy([pt_chunks_buf contents],  pt_chunks.data(),  pt_chunks.size()  * sizeof(ChunkJob));
            if (!spt_chunks.empty()) std::memcpy([spt_chunks_buf contents], spt_chunks.data(), spt_chunks.size() * sizeof(ChunkJob));
            if (!pa_chunks.empty())  std::memcpy([pa_chunks_buf contents],  pa_chunks.data(),  pa_chunks.size()  * sizeof(ChunkJob));
            if (!lex_chunks.empty()) std::memcpy([lex_chunks_buf contents], lex_chunks.data(), lex_chunks.size() * sizeof(ChunkJob));

            id<MTLBuffer> pt_scan_buf   = get_buf(14, pt_chunks.size()  * sizeof(ChunkScanOut));
            id<MTLBuffer> spt_scan_buf  = get_buf(15, spt_chunks.size() * sizeof(ChunkScanOut));
            id<MTLBuffer> pa_lens_buf   = get_buf(16, size_t(nfiles)    * sizeof(uint32_t), true);
            id<MTLBuffer> anchors_buf   = get_buf(17, size_t(anchor_cap)* sizeof(LexCaseAnchor));
            id<MTLBuffer> anchor_cnt_buf= get_buf(18, sizeof(uint32_t), true);

            id<MTLCommandBuffer> cb1 = [queue commandBuffer];
            {
                id<MTLComputeCommandEncoder> enc = [cb1 computeCommandEncoder];
                // 1A: ts_parse_table row pre-scan
                [enc setBuffer:src_slab      offset:0 atIndex:0];
                [enc setBuffer:pt_chunks_buf offset:0 atIndex:1];
                [enc setBuffer:pt_scan_buf   offset:0 atIndex:2];
                [enc setBytes:&n_pt length:sizeof(n_pt) atIndex:3];
                dispatch_1d(enc, pso_scan_pt, n_pt);

                // 1B: ts_small_parse_table offset/count pre-scan
                [enc setBuffer:src_slab       offset:0 atIndex:0];
                [enc setBuffer:spt_chunks_buf offset:0 atIndex:1];
                [enc setBuffer:spt_scan_buf   offset:0 atIndex:2];
                [enc setBytes:&n_spt length:sizeof(n_spt) atIndex:3];
                dispatch_1d(enc, pso_scan_spt, n_spt);

                // 1C: ts_parse_actions length scan
                [enc setBuffer:src_slab      offset:0 atIndex:0];
                [enc setBuffer:pa_chunks_buf offset:0 atIndex:1];
                [enc setBuffer:pa_lens_buf   offset:0 atIndex:2];
                [enc setBytes:&n_pa length:sizeof(n_pa) atIndex:3];
                dispatch_1d(enc, pso_scan_pa, n_pa);

                // 1D: ts_lex & ts_lex_keywords case anchor discovery
                [enc setBuffer:src_slab       offset:0 atIndex:0];
                [enc setBuffer:lex_chunks_buf offset:0 atIndex:1];
                [enc setBuffer:anchors_buf    offset:0 atIndex:2];
                [enc setBuffer:anchor_cnt_buf offset:0 atIndex:3];
                [enc setBuffer:err_buf        offset:0 atIndex:4];
                [enc setBytes:&n_lex_sc   length:sizeof(n_lex_sc)   atIndex:5];
                [enc setBytes:&anchor_cap length:sizeof(anchor_cap) atIndex:6];
                dispatch_1d(enc, pso_scan_lex_cases, n_lex_sc);

                [enc endEncoding];
            }
            [cb1 commit];
            [cb1 waitUntilCompleted];
            tm.gpu_tbl_scan_wall += ms_since(t_s1);
            tm.gpu_tbl_scan_gpu  += (cb1.GPUEndTime - cb1.GPUStartTime) * 1000.0;

            {
                const uint32_t* e = static_cast<const uint32_t*>([err_buf contents]);
                if (e[0] != 0u) {
                    std::string gerr = format_gpu_err("Stage 1 (table & lex scan)", vjobs);
                    if (!partial_mode) { err = gerr; return false; }
                    if (e[2] < nfiles) {
                        (*partial_results)[vjobs[e[2]].orig_idx] = { false, gerr };
                        drop_bad_files({ e[2] });
                        continue;
                    }
                    for (const auto& vj : vjobs) (*partial_results)[vj.orig_idx] = { false, gerr };
                    vjobs.clear();
                    break;
                }
            }

            // ================================================================
            // Host Prefix Carry + Output Layout + Lex Case Job Construction
            // ================================================================
            auto t_pre = Clock::now();
            {
                const auto* pt_sc = static_cast<const ChunkScanOut*>([pt_scan_buf contents]);
                auto* pt_cj = static_cast<ChunkJob*>([pt_chunks_buf contents]);
                uint32_t cur_file = 0xFFFFFFFFu;
                uint32_t cur_row = 0u;
                for (uint32_t i = 0; i < n_pt; ++i) {
                    if (pt_cj[i].file_id != cur_file) {
                        cur_file = pt_cj[i].file_id;
                        cur_row = 0u;
                    }
                    pt_cj[i].aux = cur_row;
                    if (pt_sc[i].has_reset) cur_row = pt_sc[i].value;
                }
            }

            std::vector<uint32_t> spt_lens(nfiles, 0u);
            {
                const auto* spt_sc = static_cast<const ChunkScanOut*>([spt_scan_buf contents]);
                auto* spt_cj = static_cast<ChunkJob*>([spt_chunks_buf contents]);
                uint32_t cur_file = 0xFFFFFFFFu;
                uint32_t cur_idx = 0u;
                for (uint32_t i = 0; i < n_spt; ++i) {
                    if (spt_cj[i].file_id != cur_file) {
                        cur_file = spt_cj[i].file_id;
                        cur_idx = 0u;
                    }
                    spt_cj[i].aux = cur_idx;
                    if (spt_sc[i].has_reset) cur_idx = spt_sc[i].value;
                    else cur_idx += spt_sc[i].value;
                    if (cur_idx > spt_lens[cur_file]) spt_lens[cur_file] = cur_idx;
                }
            }

            const auto* pa_lens = static_cast<const uint32_t*>([pa_lens_buf contents]);

            // Assign unified GPU output offsets across all files
            uint32_t tot_pt_u16 = 0u, tot_spt_u16 = 0u, tot_pa = 0u, tot_lm_bytes = 0u, tot_sm_u32 = 0u, tot_pid_u16 = 0u;
            for (uint32_t fi = 0; fi < nfiles; ++fi) {
                auto& fd = fdescs[fi];
                fd.out_pt_u16_off  = tot_pt_u16;
                fd.out_pt_u16_len  = fd.large_state_count * fd.symbol_count;
                tot_pt_u16        += align_up_u32(fd.out_pt_u16_len, 4u);

                fd.out_spt_u16_off = tot_spt_u16;
                fd.out_spt_u16_len = std::max<uint32_t>(1u, spt_lens[fi]);
                tot_spt_u16       += align_up_u32(fd.out_spt_u16_len, 4u);

                fd.out_pa_entry_off = tot_pa;
                fd.out_pa_entry_len = std::max<uint32_t>(1u, pa_lens[fi]);
                tot_pa             += fd.out_pa_entry_len;

                fd.out_lm_byte_off  = tot_lm_bytes;
                tot_lm_bytes       += align_up_u32(fd.state_count * fd.out_lm_stride, 8u);

                fd.out_sm_u32_off   = tot_sm_u32;
                fd.out_sm_u32_len   = std::max<uint32_t>(1u, fd.state_count - fd.large_state_count);
                tot_sm_u32         += fd.out_sm_u32_len;

                fd.out_pid_u16_off  = tot_pid_u16;
                tot_pid_u16        += align_up_u32(fd.state_count, 4u);
            }

            // Organize discovered lex case anchors per (file_id, fn_kind)
            uint32_t n_anchors = *static_cast<const uint32_t*>([anchor_cnt_buf contents]);
            const auto* anch_ptr = static_cast<const LexCaseAnchor*>([anchors_buf contents]);
            fn_cases.assign(size_t(nfiles) * 2u, FnCases{});
            for (uint32_t i = 0; i < n_anchors; ++i) {
                const auto& a = anch_ptr[i];
                if (a.file_id < nfiles && a.fn_kind < 2u) {
                    fn_cases[size_t(a.file_id) * 2u + a.fn_kind].anchors.push_back(a);
                }
            }

            case_jobs.clear();
            case_jobs.reserve(n_anchors);
            uint32_t tot_code_cap = 0u, tot_fixup_cap = 0u, tot_adv_cap = 0u;

            for (uint32_t fi = 0; fi < nfiles; ++fi) {
                for (uint32_t fk = 0; fk < 2u; ++fk) {
                    auto& fc = fn_cases[size_t(fi) * 2u + fk];
                    if (fc.anchors.empty()) continue;
                    std::sort(fc.anchors.begin(), fc.anchors.end(),
                              [](const LexCaseAnchor& a, const LexCaseAnchor& b) {
                                  return a.byte_off < b.byte_off;
                              });
                    fc.job_start = static_cast<uint32_t>(case_jobs.size());
                    uint32_t fn_end = (fk == 0u) ? fdescs[fi].lex_end : fdescs[fi].kw_end;
                    for (size_t k = 0; k < fc.anchors.size(); ++k) {
                        const auto& a = fc.anchors[k];
                        if (a.case_id == 0xFFFFFFFFu) continue; // default: sentinel
                        uint32_t bstart = a.byte_off;
                        while (bstart < fn_end && src_ptr[bstart] != ':') ++bstart;
                        if (bstart < fn_end) ++bstart;
                        uint32_t bend = (k + 1 < fc.anchors.size()) ? fc.anchors[k + 1].byte_off : fn_end;
                        uint32_t blen = (bend > bstart) ? (bend - bstart) : 0u;

                        uint32_t ccap = std::max<uint32_t>(96u, blen * 2u);
                        uint32_t fcap = std::max<uint32_t>(32u, blen / 5u + 16u);
                        uint32_t acap = std::max<uint32_t>(16u, blen / 4u + 16u);

                        LexCaseJob cj{};
                        cj.file_id    = fi;
                        cj.fn_kind    = fk;
                        cj.case_id    = a.case_id;
                        cj.body_start = bstart;
                        cj.body_end   = bend;
                        cj.code_base  = tot_code_cap;
                        cj.code_cap   = ccap;
                        cj.fixup_base = tot_fixup_cap;
                        cj.fixup_cap  = fcap;
                        cj.adv_base   = tot_adv_cap;
                        cj.adv_cap    = acap;
                        case_jobs.push_back(cj);

                        tot_code_cap  += ccap;
                        tot_fixup_cap += fcap;
                        tot_adv_cap   += acap;
                        if (a.case_id > fc.max_case_id) fc.max_case_id = a.case_id;
                    }
                    fc.job_count = static_cast<uint32_t>(case_jobs.size()) - fc.job_start;
                }
            }
            tm.total_lex_cases = static_cast<uint32_t>(case_jobs.size());

            // Allocate Stage 2 & Stage 3 unified-memory buffers (pooled across warm iters!)
            id<MTLBuffer> fdescs_buf     = get_buf(20, fdescs.size() * sizeof(FileGPUDesc));
            id<MTLBuffer> ht_buf         = get_buf(21, all_ht.size() * sizeof(EnumHTEntry));
            id<MTLBuffer> cr_descs_buf   = get_buf(22, all_crs.size() * sizeof(CharRangeDesc));
            id<MTLBuffer> lm_chunks_buf  = get_buf(23, lm_chunks.size() * sizeof(ChunkJob));
            id<MTLBuffer> sm_chunks_buf  = get_buf(24, sm_chunks.size() * sizeof(ChunkJob));
            id<MTLBuffer> pid_chunks_buf = get_buf(25, pid_chunks.size() * sizeof(ChunkJob));
            id<MTLBuffer> case_jobs_buf  = get_buf(26, case_jobs.size() * sizeof(LexCaseJob));

            std::memcpy([fdescs_buf contents], fdescs.data(), fdescs.size() * sizeof(FileGPUDesc));
            if (!all_ht.empty())     std::memcpy([ht_buf contents],         all_ht.data(),     all_ht.size()     * sizeof(EnumHTEntry));
            if (!all_crs.empty())    std::memcpy([cr_descs_buf contents],   all_crs.data(),    all_crs.size()    * sizeof(CharRangeDesc));
            if (!lm_chunks.empty())  std::memcpy([lm_chunks_buf contents],  lm_chunks.data(),  lm_chunks.size()  * sizeof(ChunkJob));
            if (!sm_chunks.empty())  std::memcpy([sm_chunks_buf contents],  sm_chunks.data(),  sm_chunks.size()  * sizeof(ChunkJob));
            if (!pid_chunks.empty()) std::memcpy([pid_chunks_buf contents], pid_chunks.data(), pid_chunks.size() * sizeof(ChunkJob));
            if (!case_jobs.empty())  std::memcpy([case_jobs_buf contents],  case_jobs.data(),  case_jobs.size()  * sizeof(LexCaseJob));

            out_pt_buf  = get_buf(30, size_t(tot_pt_u16)   * sizeof(uint16_t), true);
            out_spt_buf = get_buf(31, size_t(tot_spt_u16)  * sizeof(uint16_t));
            out_pa_buf  = get_buf(32, size_t(tot_pa)       * sizeof(uint64_t), true);
            out_lm_buf  = get_buf(33, size_t(tot_lm_bytes), true);
            out_sm_buf  = get_buf(34, size_t(tot_sm_u32)   * sizeof(uint32_t), true);
            out_pid_buf = get_buf(35, size_t(tot_pid_u16)  * sizeof(uint16_t), true);
            out_cr_buf  = get_buf(36, std::max<size_t>(1, total_cr_pairs) * 2u * sizeof(int32_t));
            out_cr_cnts = get_buf(37, std::max<size_t>(1, all_crs.size()) * sizeof(uint32_t));
            if (!all_crs.empty()) {
                auto* host_cr_ptr = static_cast<int32_t*>([out_cr_buf contents]);
                auto* host_cr_cnt = static_cast<uint32_t*>([out_cr_cnts contents]);
                for (size_t idx = 0; idx < all_crs.size(); ++idx) {
                    const auto& cd = all_crs[idx];
                    const auto& ci = vmetas[cd.file_id].char_ranges[cd.cr_local_idx];
                    if (ci.is_host_precomputed) {
                        for (size_t k = 0; k < ci.host_pairs.size(); ++k) {
                            host_cr_ptr[(cd.out_pair_off + k) * 2u + 0u] = ci.host_pairs[k].first;
                            host_cr_ptr[(cd.out_pair_off + k) * 2u + 1u] = ci.host_pairs[k].second;
                        }
                        host_cr_cnt[idx] = static_cast<uint32_t>(ci.host_pairs.size());
                    }
                }
            }

            lex_code_buf  = get_buf(40, size_t(tot_code_cap)  * sizeof(uint32_t));
            lex_fixup_buf = get_buf(41, size_t(tot_fixup_cap) * sizeof(CaseFixup));
            lex_adv_buf   = get_buf(42, size_t(tot_adv_cap)   * sizeof(uint32_t));
            lex_res_buf   = get_buf(43, case_jobs.size()      * sizeof(LexCaseResult));

            tm.prefix_alloc_ms += ms_since(t_pre);

            // ================================================================
            // GPU Stage 2: Massively Parallel Table Materialization
            // GPU Stage 3: Massively Parallel ARM64 Lexer Codegen
            // ================================================================
            auto t_s2 = Clock::now();
            const uint32_t n_lm  = static_cast<uint32_t>(lm_chunks.size());
            const uint32_t n_sm  = static_cast<uint32_t>(sm_chunks.size());
            const uint32_t n_pid = static_cast<uint32_t>(pid_chunks.size());
            const uint32_t n_cr  = static_cast<uint32_t>(all_crs.size());
            const uint32_t n_cj  = static_cast<uint32_t>(case_jobs.size());

            id<MTLCommandBuffer> cb2 = [queue commandBuffer];
            {
                id<MTLComputeCommandEncoder> enc = [cb2 computeCommandEncoder];
                // 2A: ts_parse_table
                [enc setBuffer:src_slab      offset:0 atIndex:0];
                [enc setBuffer:fdescs_buf    offset:0 atIndex:1];
                [enc setBuffer:ht_buf        offset:0 atIndex:2];
                [enc setBuffer:pt_chunks_buf offset:0 atIndex:3];
                [enc setBuffer:out_pt_buf    offset:0 atIndex:4];
                [enc setBuffer:err_buf       offset:0 atIndex:5];
                [enc setBytes:&n_pt length:sizeof(n_pt) atIndex:6];
                dispatch_1d(enc, pso_mat_pt, n_pt);

                // 2B: ts_small_parse_table
                [enc setBuffer:src_slab       offset:0 atIndex:0];
                [enc setBuffer:fdescs_buf     offset:0 atIndex:1];
                [enc setBuffer:ht_buf         offset:0 atIndex:2];
                [enc setBuffer:spt_chunks_buf offset:0 atIndex:3];
                [enc setBuffer:out_spt_buf    offset:0 atIndex:4];
                [enc setBuffer:err_buf        offset:0 atIndex:5];
                [enc setBytes:&n_spt length:sizeof(n_spt) atIndex:6];
                dispatch_1d(enc, pso_mat_spt, n_spt);

                // 2C: ts_parse_actions
                [enc setBuffer:src_slab      offset:0 atIndex:0];
                [enc setBuffer:fdescs_buf    offset:0 atIndex:1];
                [enc setBuffer:ht_buf        offset:0 atIndex:2];
                [enc setBuffer:pa_chunks_buf offset:0 atIndex:3];
                [enc setBuffer:out_pa_buf    offset:0 atIndex:4];
                [enc setBuffer:err_buf       offset:0 atIndex:5];
                [enc setBytes:&n_pa length:sizeof(n_pa) atIndex:6];
                dispatch_1d(enc, pso_mat_pa, n_pa);

                // 2D: ts_lex_modes
                [enc setBuffer:src_slab      offset:0 atIndex:0];
                [enc setBuffer:fdescs_buf    offset:0 atIndex:1];
                [enc setBuffer:lm_chunks_buf offset:0 atIndex:2];
                [enc setBuffer:out_lm_buf    offset:0 atIndex:3];
                [enc setBuffer:err_buf       offset:0 atIndex:4];
                [enc setBytes:&n_lm length:sizeof(n_lm) atIndex:5];
                dispatch_1d(enc, pso_mat_lm, n_lm);

                // 2E: ts_small_parse_table_map
                if (n_sm > 0u) {
                    [enc setBuffer:src_slab      offset:0 atIndex:0];
                    [enc setBuffer:fdescs_buf    offset:0 atIndex:1];
                    [enc setBuffer:sm_chunks_buf offset:0 atIndex:2];
                    [enc setBuffer:out_sm_buf    offset:0 atIndex:3];
                    [enc setBuffer:err_buf       offset:0 atIndex:4];
                    [enc setBytes:&n_sm length:sizeof(n_sm) atIndex:5];
                    dispatch_1d(enc, pso_mat_sm, n_sm);
                }

                // 2F: ts_primary_state_ids
                if (n_pid > 0u) {
                    [enc setBuffer:src_slab       offset:0 atIndex:0];
                    [enc setBuffer:fdescs_buf     offset:0 atIndex:1];
                    [enc setBuffer:pid_chunks_buf offset:0 atIndex:2];
                    [enc setBuffer:out_pid_buf    offset:0 atIndex:3];
                    [enc setBuffer:err_buf        offset:0 atIndex:4];
                    [enc setBytes:&n_pid length:sizeof(n_pid) atIndex:5];
                    dispatch_1d(enc, pso_mat_pid, n_pid);
                }

                // 2G: TSCharacterRange arrays
                if (n_cr > 0u) {
                    [enc setBuffer:src_slab     offset:0 atIndex:0];
                    [enc setBuffer:cr_descs_buf offset:0 atIndex:1];
                    [enc setBuffer:out_cr_buf   offset:0 atIndex:2];
                    [enc setBuffer:out_cr_cnts  offset:0 atIndex:3];
                    [enc setBuffer:err_buf      offset:0 atIndex:4];
                    [enc setBytes:&n_cr length:sizeof(n_cr) atIndex:5];
                    dispatch_1d(enc, pso_mat_cr, n_cr);
                }

                [enc endEncoding];
            }
            [cb2 commit];

            id<MTLCommandBuffer> cb3 = [queue commandBuffer];
            {
                id<MTLComputeCommandEncoder> enc = [cb3 computeCommandEncoder];
                [enc setBuffer:src_slab      offset:0 atIndex:0];
                [enc setBuffer:fdescs_buf    offset:0 atIndex:1];
                [enc setBuffer:ht_buf        offset:0 atIndex:2];
                [enc setBuffer:cr_descs_buf  offset:0 atIndex:3];
                [enc setBuffer:case_jobs_buf offset:0 atIndex:4];
                [enc setBuffer:lex_code_buf  offset:0 atIndex:5];
                [enc setBuffer:lex_fixup_buf offset:0 atIndex:6];
                [enc setBuffer:lex_adv_buf   offset:0 atIndex:7];
                [enc setBuffer:lex_res_buf   offset:0 atIndex:8];
                [enc setBuffer:err_buf       offset:0 atIndex:9];
                [enc setBytes:&n_cj length:sizeof(n_cj) atIndex:10];
                dispatch_1d(enc, pso_codegen_lex_cases, n_cj);
                [enc endEncoding];
            }
            [cb3 commit];

            [cb2 waitUntilCompleted];
            tm.gpu_tbl_mat_wall += ms_since(t_s2);
            tm.gpu_tbl_mat_gpu  += (cb2.GPUEndTime - cb2.GPUStartTime) * 1000.0;

            auto t_s3_wait = Clock::now();
            [cb3 waitUntilCompleted];
            tm.gpu_lex_cg_wall += ms_since(t_s3_wait);
            tm.gpu_lex_cg_gpu  += (cb3.GPUEndTime - cb3.GPUStartTime) * 1000.0;

            const auto* lres_ptr_chk = static_cast<const LexCaseResult*>([lex_res_buf contents]);
            const uint32_t* e = static_cast<const uint32_t*>([err_buf contents]);
            std::unordered_set<uint32_t> bad_set;
            if (e[0] != 0u) {
                std::string gerr = format_gpu_err("Stage 2/3 (GPU table materialize & lex codegen)", vjobs);
                if (!partial_mode) { err = gerr; return false; }
                if (e[2] < nfiles) {
                    (*partial_results)[vjobs[e[2]].orig_idx] = { false, gerr };
                    bad_set.insert(e[2]);
                }
            }
            for (uint32_t i = 0; i < n_cj; ++i) {
                if (lres_ptr_chk[i].error_code != TS_ERR_OK) {
                    uint32_t bfi = case_jobs[i].file_id;
                    std::string cerr = "GPU lex codegen error code=" + std::to_string(lres_ptr_chk[i].error_code) +
                                       " file=" + vjobs[bfi].raw_input_path +
                                       " fn=" + std::to_string(case_jobs[i].fn_kind) +
                                       " case=" + std::to_string(case_jobs[i].case_id);
                    if (!partial_mode) { err = cerr; return false; }
                    if (bad_set.insert(bfi).second) {
                        (*partial_results)[vjobs[bfi].orig_idx] = { false, cerr };
                    }
                }
            }
            if (e[0] != 0u && bad_set.empty()) {
                std::string gerr = format_gpu_err("Stage 2/3 (GPU table materialize & lex codegen)", vjobs);
                for (const auto& vj : vjobs) (*partial_results)[vj.orig_idx] = { false, gerr };
                vjobs.clear();
                break;
            }
            if (!bad_set.empty()) {
                drop_bad_files(bad_set);
                continue;
            }
            break;
        }

        if (vjobs.empty()) {
            tm.file_count = 0u;
            tm.total_ms = read_ms + ms_since(t_total);
            return true;
        }

        const uint32_t nfiles = static_cast<uint32_t>(vjobs.size());
        tm.file_count = nfiles;

        const auto* out_pt_ptr  = static_cast<const uint16_t*>([out_pt_buf contents]);
        const auto* out_spt_ptr = static_cast<const uint16_t*>([out_spt_buf contents]);
        const auto* out_pa_ptr  = static_cast<const uint64_t*>([out_pa_buf contents]);
        const auto* out_lm_ptr  = static_cast<const uint8_t*>([out_lm_buf contents]);
        const auto* out_sm_ptr  = static_cast<const uint32_t*>([out_sm_buf contents]);
        const auto* out_pid_ptr = static_cast<const uint16_t*>([out_pid_buf contents]);
        const auto* out_cr_ptr  = static_cast<const int32_t*>([out_cr_buf contents]);
        const auto* out_cr_cnt  = static_cast<const uint32_t*>([out_cr_cnts contents]);
        const auto* lcode_ptr   = static_cast<const uint32_t*>([lex_code_buf contents]);
        const auto* lfix_ptr    = static_cast<const CaseFixup*>([lex_fixup_buf contents]);
        const auto* ladv_ptr    = static_cast<const uint32_t*>([lex_adv_buf contents]);
        const auto* lres_ptr    = static_cast<const LexCaseResult*>([lex_res_buf contents]);

        // ====================================================================
        // Stage 4: Parallel Assembly Stitching & Mach-O Object Build
        // ====================================================================
        auto t_macho = Clock::now();
        std::vector<std::vector<uint8_t>> obj_buffers(nfiles);
        std::vector<MachOEmitStats> obj_stats(nfiles);
        std::atomic<bool> macho_failed{false};

        parallel_for(nfiles, [&](size_t fi) {
            const auto& m  = vmetas[fi];
            const auto& fd = fdescs[fi];

            MachOObjectInput mo;
            auto add_sym = [&](const std::string& name, uint8_t sect, bool is_ext, uint64_t off, bool is_pext = false) -> uint32_t {
                uint32_t id = static_cast<uint32_t>(mo.symbols.size());
                mo.symbols.push_back(MachOSymDef{ name, sect, is_ext, off, is_pext });
                return id;
            };

            auto append_const = [&](const void* data, size_t nbytes, size_t align, const std::string& sym_name) -> uint32_t {
                size_t off = align_up_sz(mo.const_bytes.size(), align);
                mo.const_bytes.resize(off, 0u);
                if (nbytes > 0) {
                    const auto* b = static_cast<const uint8_t*>(data);
                    mo.const_bytes.insert(mo.const_bytes.end(), b, b + nbytes);
                } else {
                    mo.const_bytes.push_back(0u);
                }
                return add_sym(sym_name, SECT_CONST, false, off);
            };

            // 4A. Place GPU-materialized tables + host metadata tables into __TEXT,__const
            uint32_t sym_pt  = append_const(out_pt_ptr  + fd.out_pt_u16_off,   size_t(fd.out_pt_u16_len)  * 2u, 8, "ts_parse_table");
            uint32_t sym_spt = append_const(out_spt_ptr + fd.out_spt_u16_off,  size_t(fd.out_spt_u16_len) * 2u, 8, "ts_small_parse_table");
            uint32_t sym_sm  = append_const(out_sm_ptr  + fd.out_sm_u32_off,   size_t(fd.out_sm_u32_len)  * 4u, 8, "ts_small_parse_table_map");
            uint32_t sym_pa  = append_const(out_pa_ptr  + fd.out_pa_entry_off, size_t(fd.out_pa_entry_len)* 8u, 8, "ts_parse_actions");
            uint32_t sym_lm  = append_const(out_lm_ptr  + fd.out_lm_byte_off,  size_t(fd.state_count) * fd.out_lm_stride, 4, "ts_lex_modes");
            uint32_t sym_pid = 0u;
            if (m.abi_version >= 14u && m.pid_end > m.pid_start) {
                sym_pid = append_const(out_pid_ptr + fd.out_pid_u16_off, size_t(fd.state_count) * 2u, 4, "ts_primary_state_ids");
            }

            // Character range arrays
            std::vector<uint32_t> sym_crs(fd.cr_count, 0u);
            for (uint32_t ci = 0; ci < fd.cr_count; ++ci) {
                const auto& cd = all_crs[fd.cr_base + ci];
                uint32_t cnt = out_cr_cnt[fd.cr_base + ci];
                sym_crs[ci] = append_const(out_cr_ptr + cd.out_pair_off * 2u, size_t(cnt) * 8u, 4,
                                           "ts_cr_" + std::to_string(ci));
            }

            // Small host tables
            uint32_t sym_smap  = append_const(m.symbol_map.data(), m.symbol_map.size() * 2u, 2, "ts_symbol_map");
            uint32_t sym_smeta = append_const(m.symbol_metadata.data(), m.symbol_metadata.size() * sizeof(TsSymbolMetadataABI), 1, "ts_symbol_metadata");
            uint32_t sym_aseq  = append_const(m.alias_sequences.data(), m.alias_sequences.size() * 2u, 2, "ts_alias_sequences");
            uint32_t sym_namap = append_const(m.non_terminal_alias_map.data(), m.non_terminal_alias_map.size() * 2u, 2, "ts_non_terminal_alias_map");

            uint32_t sym_fms = 0u, sym_fme = 0u;
            if (m.has_field_map) {
                sym_fms = append_const(m.field_map_slices.data(), m.field_map_slices.size() * sizeof(TsMapSliceABI), 2, "ts_field_map_slices");
                sym_fme = append_const(m.field_map_entries.data(), m.field_map_entries.size() * sizeof(TsFieldMapEntryABI), 2, "ts_field_map_entries");
            }
            uint32_t sym_ext_states = 0u, sym_ext_smap = 0u;
            if (m.has_ext_scanner_tables) {
                sym_ext_states = append_const(m.ext_scanner_states.data(), m.ext_scanner_states.size(), 1, "ts_external_scanner_states");
                sym_ext_smap   = append_const(m.ext_scanner_symbol_map.data(), m.ext_scanner_symbol_map.size() * 2u, 2, "ts_external_scanner_symbol_map");
            }
            uint32_t sym_resw = 0u;
            if (m.has_reserved_words) {
                sym_resw = append_const(m.reserved_words.data(), m.reserved_words.size() * 2u, 2, "ts_reserved_words");
            }
            uint32_t sym_st_syms = 0u, sym_st_slices = 0u, sym_st_entries = 0u;
            if (m.has_supertypes) {
                sym_st_syms    = append_const(m.supertype_symbols.data(), m.supertype_symbols.size() * 2u, 2, "ts_supertype_symbols");
                sym_st_slices  = append_const(m.supertype_map_slices.data(), m.supertype_map_slices.size() * sizeof(TsMapSliceABI), 2, "ts_supertype_map_slices");
                sym_st_entries = append_const(m.supertype_map_entries.data(), m.supertype_map_entries.size() * 2u, 2, "ts_supertype_map_entries");
            }

            // 4B. Assemble __TEXT,__text (helpers + ts_lex + optional ts_lex_keywords + tree_sitter_<lang>)
            std::vector<uint32_t> text_words;
            text_words.reserve(65536);

            bool need_set_contains = (fd.cr_count > 0u);
            bool need_adv_map = false;
            for (uint32_t fk = 0; fk < 2u; ++fk) {
                const auto& fc = fn_cases[fi * 2u + fk];
                for (uint32_t j = 0; j < fc.job_count; ++j) {
                    if (lres_ptr[fc.job_start + j].adv_words > 0u) {
                        need_adv_map = true;
                        break;
                    }
                }
            }

            uint32_t set_contains_w = 0u;
            if (need_set_contains) {
                set_contains_w = static_cast<uint32_t>(text_words.size());
                emit_helper_set_contains(text_words);
            }
            uint32_t adv_map_w = 0u;
            if (need_adv_map) {
                adv_map_w = static_cast<uint32_t>(text_words.size());
                emit_helper_adv_map(text_words);
            }

            uint32_t adv_tbl_counter = 0u;

            auto emit_lex_fn = [&](uint32_t fk, const std::string& fn_name) -> uint32_t {
                const auto& fc = fn_cases[fi * 2u + fk];
                uint32_t fn_word_start = static_cast<uint32_t>(text_words.size());
                uint32_t fn_sym = add_sym(fn_name, SECT_TEXT, false, uint64_t(fn_word_start) * 4ull);

                // Prologue (save x29,x30, x19..x26 -> 80 bytes = 16-byte aligned)
                append_u32(text_words, enc_stp_pre_x(29u, 30u, 31u, -80));
                append_u32(text_words, enc_mov_fp_sp());
                append_u32(text_words, enc_stp_off_x(19u, 20u, 31u, 16));
                append_u32(text_words, enc_stp_off_x(21u, 22u, 31u, 32));
                append_u32(text_words, enc_stp_off_x(23u, 24u, 31u, 48));
                append_u32(text_words, enc_stp_off_x(25u, 26u, 31u, 64));
                append_u32(text_words, enc_mov_x(21u, 0u));           // x21 = lexer
                append_u32(text_words, enc_uxth_w(19u, 1u));          // w19 = (uint16_t)state
                append_u32(text_words, enc_movz_w(22u, 0u, 0u));      // w22 = result = false
                append_u32(text_words, enc_ldr_uoff_x(24u, 21u, 8u)); // x24 = lexer->advance
                append_u32(text_words, enc_ldr_uoff_x(25u, 21u, 16u));// x25 = lexer->mark_end
                append_u32(text_words, enc_ldr_uoff_x(26u, 21u, 40u));// x26 = lexer->eof
                uint32_t b_to_start_w = static_cast<uint32_t>(text_words.size());
                append_u32(text_words, enc_b(0)); // patched -> start

                uint32_t next_skip_w = static_cast<uint32_t>(text_words.size());
                append_u32(text_words, enc_movz_w(1u, 1u, 0u));
                append_u32(text_words, enc_b(2)); // -> do_advance

                uint32_t next_adv_w = static_cast<uint32_t>(text_words.size());
                append_u32(text_words, enc_movz_w(1u, 0u, 0u));

                // do_advance:
                append_u32(text_words, enc_mov_x(0u, 21u));
                append_u32(text_words, enc_blr(24u));

                uint32_t start_w = static_cast<uint32_t>(text_words.size());
                text_words[b_to_start_w] = enc_b(int32_t(start_w) - int32_t(b_to_start_w));

                append_u32(text_words, enc_ldr_uoff_w(20u, 21u, 0u)); // w20 = lexer->lookahead
                append_u32(text_words, enc_mov_x(0u, 21u));
                append_u32(text_words, enc_blr(26u));                 // w0 = lexer->eof(lexer)
                append_u32(text_words, enc_mov_w(23u, 0u));           // w23 = eof

                // O(1) PC-relative switch(state) jump table
                uint32_t tbl_len = (fc.job_count > 0u) ? (fc.max_case_id + 1u) : 0u;
                append_u32(text_words, enc_movz_w(8u, tbl_len & 0xFFFFu, 0u));
                append_u32(text_words, enc_cmp_reg_w(19u, 8u));
                uint32_t b_default_w = static_cast<uint32_t>(text_words.size());
                append_u32(text_words, enc_b_cond(COND_HS, 0)); // patched -> default_ret_false
                uint32_t adr_jt_w = static_cast<uint32_t>(text_words.size());
                append_u32(text_words, enc_adr(8u, 0));         // patched -> jump_table
                append_u32(text_words, enc_ldr_reg_lsl2_w(9u, 8u, 19u));
                append_u32(text_words, enc_add_x_sxtw(8u, 8u, 9u));
                append_u32(text_words, enc_br(8u));

                uint32_t default_w = static_cast<uint32_t>(text_words.size());
                text_words[b_default_w] = enc_b_cond(COND_HS, int32_t(default_w) - int32_t(b_default_w));
                append_u32(text_words, enc_movz_w(0u, 0u, 0u)); // return false
                uint32_t b_def_epi_w = static_cast<uint32_t>(text_words.size());
                append_u32(text_words, enc_b(0)); // patched -> epilogue_restore

                uint32_t jt_w = static_cast<uint32_t>(text_words.size());
                text_words[adr_jt_w] = enc_adr(8u, (int32_t(jt_w) - int32_t(adr_jt_w)) * 4);

                int32_t default_rel_bytes = (int32_t(default_w) - int32_t(jt_w)) * 4;
                text_words.resize(jt_w + tbl_len, static_cast<uint32_t>(default_rel_bytes));

                // Stitch all GPU-compiled case bodies
                struct PendingEpiFixup { uint32_t word_idx; };
                std::vector<PendingEpiFixup> epi_fixups;
                epi_fixups.reserve(fc.job_count * 2u);

                for (uint32_t j = 0; j < fc.job_count; ++j) {
                    const auto& cj = case_jobs[fc.job_start + j];
                    const auto& cr = lres_ptr[fc.job_start + j];
                    uint32_t case_w = static_cast<uint32_t>(text_words.size());
                    text_words[jt_w + cj.case_id] = static_cast<uint32_t>((int32_t(case_w) - int32_t(jt_w)) * 4);

                    text_words.insert(text_words.end(),
                                      lcode_ptr + cj.code_base,
                                      lcode_ptr + cj.code_base + cr.code_words);

                    // Cache unique ADVANCE_MAP symbols within this case (by rel offset)
                    uint32_t last_adv_rel = 0xFFFFFFFFu;
                    uint32_t last_adv_sym = 0u;

                    for (uint32_t fx = 0; fx < cr.fixup_count; ++fx) {
                        const auto& f = lfix_ptr[cj.fixup_base + fx];
                        uint32_t widx = case_w + f.word_off;
                        switch (f.kind) {
                            case FIXUP_B_NEXT_ADV:
                                text_words[widx] = enc_b(int32_t(next_adv_w) - int32_t(widx));
                                break;
                            case FIXUP_B_NEXT_SKIP:
                                text_words[widx] = enc_b(int32_t(next_skip_w) - int32_t(widx));
                                break;
                            case FIXUP_B_EPILOGUE:
                                epi_fixups.push_back({ widx });
                                break;
                            case FIXUP_BL_SET_CONTAINS:
                                text_words[widx] = enc_bl(int32_t(set_contains_w) - int32_t(widx));
                                break;
                            case FIXUP_BL_ADV_MAP:
                                text_words[widx] = enc_bl(int32_t(adv_map_w) - int32_t(widx));
                                break;
                            case FIXUP_ADRP_CHAR_RANGE:
                                mo.text_relocs.push_back({ widx * 4u, sym_crs[f.aux], MREL_PAGE21 });
                                break;
                            case FIXUP_ADD_CHAR_RANGE:
                                mo.text_relocs.push_back({ widx * 4u, sym_crs[f.aux], MREL_PAGEOFF12 });
                                break;
                            case FIXUP_ADRP_ADV_TABLE: {
                                if (f.aux != last_adv_rel) {
                                    last_adv_rel = f.aux;
                                    last_adv_sym = append_const(
                                        ladv_ptr + cj.adv_base + f.aux,
                                        size_t(f.aux2) * 4u,
                                        4,
                                        "ts_adv_" + std::to_string(adv_tbl_counter++)
                                    );
                                }
                                mo.text_relocs.push_back({ widx * 4u, last_adv_sym, MREL_PAGE21 });
                                break;
                            }
                            case FIXUP_ADD_ADV_TABLE:
                                mo.text_relocs.push_back({ widx * 4u, last_adv_sym, MREL_PAGEOFF12 });
                                break;
                            default:
                                break;
                        }
                    }
                }

                uint32_t epi_result_w = static_cast<uint32_t>(text_words.size());
                append_u32(text_words, enc_mov_w(0u, 22u)); // return result

                uint32_t epi_restore_w = static_cast<uint32_t>(text_words.size());
                append_u32(text_words, enc_ldp_off_x(25u, 26u, 31u, 64));
                append_u32(text_words, enc_ldp_off_x(23u, 24u, 31u, 48));
                append_u32(text_words, enc_ldp_off_x(21u, 22u, 31u, 32));
                append_u32(text_words, enc_ldp_off_x(19u, 20u, 31u, 16));
                append_u32(text_words, enc_ldp_post_x(29u, 30u, 31u, 80));
                append_u32(text_words, enc_ret());

                text_words[b_def_epi_w] = enc_b(int32_t(epi_restore_w) - int32_t(b_def_epi_w));
                for (const auto& ef : epi_fixups) {
                    text_words[ef.word_idx] = enc_b(int32_t(epi_result_w) - int32_t(ef.word_idx));
                }

                return fn_sym;
            };

            uint32_t sym_ts_lex = emit_lex_fn(0u, "ts_lex");
            uint32_t sym_ts_kw  = 0u;
            if (m.has_keyword_lex_fn && fn_cases[fi * 2u + 1u].job_count > 0u) {
                sym_ts_kw = emit_lex_fn(1u, "ts_lex_keywords");
            }

            // 4C. Intern strings into __TEXT,__cstring
            std::unordered_map<std::string, uint32_t> cstr_map;
            cstr_map.reserve(m.symbol_names.size() + m.field_names.size() + 8);
            uint32_t str_counter = 0u;
            auto intern_cstr = [&](const std::string& s) -> uint32_t {
                auto it = cstr_map.find(s);
                if (it != cstr_map.end()) return it->second;
                size_t off = mo.cstring_bytes.size();
                mo.cstring_bytes.insert(mo.cstring_bytes.end(), s.begin(), s.end());
                mo.cstring_bytes.push_back(0u);
                uint32_t sid = add_sym("ts_str_" + std::to_string(str_counter++), SECT_CSTRING, false, off);
                cstr_map.emplace(s, sid);
                return sid;
            };

            // 4D. Build __DATA_CONST,__const: ts_symbol_names[], ts_field_names[], TSLanguage language
            auto emit_ptr_table = [&](const std::vector<std::optional<std::string>>& arr, const std::string& sym_name) -> uint32_t {
                size_t base_off = align_up_sz(mo.data_const_bytes.size(), 8);
                mo.data_const_bytes.resize(base_off + arr.size() * 8u, 0u);
                uint32_t tsym = add_sym(sym_name, SECT_DATA_CONST, false, base_off);
                for (size_t i = 0; i < arr.size(); ++i) {
                    if (arr[i].has_value()) {
                        uint32_t ssym = intern_cstr(*arr[i]);
                        mo.data_const_relocs.push_back({ static_cast<uint32_t>(base_off + i * 8u), ssym, MREL_UNSIGNED8 });
                    }
                }
                return tsym;
            };

            uint32_t sym_sym_names = emit_ptr_table(m.symbol_names, "ts_symbol_names");
            uint32_t sym_fld_names = 0u;
            if (m.has_field_names) {
                sym_fld_names = emit_ptr_table(m.field_names, "ts_field_names");
            }

            // External scanner undefined symbols
            uint32_t sym_ext_create = 0u, sym_ext_destroy = 0u, sym_ext_scan = 0u, sym_ext_ser = 0u, sym_ext_deser = 0u;
            if (m.has_external_scanner) {
                sym_ext_create  = add_sym(m.ext_fn_create,      0u, true, 0ull);
                sym_ext_destroy = add_sym(m.ext_fn_destroy,     0u, true, 0ull);
                sym_ext_scan    = add_sym(m.ext_fn_scan,        0u, true, 0ull);
                sym_ext_ser     = add_sym(m.ext_fn_serialize,   0u, true, 0ull);
                sym_ext_deser   = add_sym(m.ext_fn_deserialize, 0u, true, 0ull);
            }

            // TSLanguage struct (v13 = 224B, v14 = 232B, v15 = 288B)
            size_t lang_off = align_up_sz(mo.data_const_bytes.size(), 8);
            size_t lang_sz  = (m.abi_version >= 15u)
                ? sizeof(TsLanguageV15ABI)
                : ((m.abi_version >= 14u) ? sizeof(TsLanguageV14ABI) : offsetof(TsLanguageV14ABI, primary_state_ids));
            mo.data_const_bytes.resize(lang_off + lang_sz, 0u);
            uint32_t sym_language = add_sym("ts_language", SECT_DATA_CONST, false, lang_off);

            auto write_u32_at = [&](size_t field_off, uint32_t v) {
                std::memcpy(mo.data_const_bytes.data() + lang_off + field_off, &v, sizeof(v));
            };
            auto write_u16_at = [&](size_t field_off, uint16_t v) {
                std::memcpy(mo.data_const_bytes.data() + lang_off + field_off, &v, sizeof(v));
            };
            auto write_u8_at = [&](size_t field_off, uint8_t v) {
                mo.data_const_bytes[lang_off + field_off] = v;
            };
            auto write_ptr_at = [&](size_t field_off, uint32_t target_sym) {
                mo.data_const_relocs.push_back({ static_cast<uint32_t>(lang_off + field_off), target_sym, MREL_UNSIGNED8 });
            };

            write_u32_at(offsetof(TsLanguageV14ABI, version),                   m.abi_version);
            write_u32_at(offsetof(TsLanguageV14ABI, symbol_count),              m.symbol_count);
            write_u32_at(offsetof(TsLanguageV14ABI, alias_count),               m.alias_count);
            write_u32_at(offsetof(TsLanguageV14ABI, token_count),               m.token_count);
            write_u32_at(offsetof(TsLanguageV14ABI, external_token_count),      m.external_token_count);
            write_u32_at(offsetof(TsLanguageV14ABI, state_count),               m.state_count);
            write_u32_at(offsetof(TsLanguageV14ABI, large_state_count),         m.large_state_count);
            write_u32_at(offsetof(TsLanguageV14ABI, production_id_count),       m.production_id_count);
            write_u32_at(offsetof(TsLanguageV14ABI, field_count),               m.field_count);
            write_u16_at(offsetof(TsLanguageV14ABI, max_alias_sequence_length), static_cast<uint16_t>(m.max_alias_sequence_length));

            write_ptr_at(offsetof(TsLanguageV14ABI, parse_table),           sym_pt);
            write_ptr_at(offsetof(TsLanguageV14ABI, small_parse_table),     sym_spt);
            write_ptr_at(offsetof(TsLanguageV14ABI, small_parse_table_map), sym_sm);
            write_ptr_at(offsetof(TsLanguageV14ABI, parse_actions),         sym_pa);
            write_ptr_at(offsetof(TsLanguageV14ABI, symbol_names),          sym_sym_names);
            if (m.has_field_names) write_ptr_at(offsetof(TsLanguageV14ABI, field_names), sym_fld_names);
            if (m.has_field_map) {
                write_ptr_at(offsetof(TsLanguageV14ABI, field_map_slices),  sym_fms);
                write_ptr_at(offsetof(TsLanguageV14ABI, field_map_entries), sym_fme);
            }
            write_ptr_at(offsetof(TsLanguageV14ABI, symbol_metadata),       sym_smeta);
            write_ptr_at(offsetof(TsLanguageV14ABI, public_symbol_map),     sym_smap);
            write_ptr_at(offsetof(TsLanguageV14ABI, alias_map),             sym_namap);
            write_ptr_at(offsetof(TsLanguageV14ABI, alias_sequences),       sym_aseq);
            write_ptr_at(offsetof(TsLanguageV14ABI, lex_modes),             sym_lm);
            write_ptr_at(offsetof(TsLanguageV14ABI, lex_fn),                sym_ts_lex);
            if (m.has_keyword_lex_fn && sym_ts_kw != 0u) {
                write_ptr_at(offsetof(TsLanguageV14ABI, keyword_lex_fn),    sym_ts_kw);
                write_u16_at(offsetof(TsLanguageV14ABI, keyword_capture_token), m.keyword_capture_token);
            }
            if (m.has_external_scanner) {
                write_ptr_at(offsetof(TsLanguageV14ABI, external_scanner.states),      sym_ext_states);
                write_ptr_at(offsetof(TsLanguageV14ABI, external_scanner.symbol_map),  sym_ext_smap);
                write_ptr_at(offsetof(TsLanguageV14ABI, external_scanner.create),      sym_ext_create);
                write_ptr_at(offsetof(TsLanguageV14ABI, external_scanner.destroy),     sym_ext_destroy);
                write_ptr_at(offsetof(TsLanguageV14ABI, external_scanner.scan),        sym_ext_scan);
                write_ptr_at(offsetof(TsLanguageV14ABI, external_scanner.serialize),   sym_ext_ser);
                write_ptr_at(offsetof(TsLanguageV14ABI, external_scanner.deserialize), sym_ext_deser);
            }
            if (m.abi_version >= 14u && sym_pid != 0u) {
                write_ptr_at(offsetof(TsLanguageV14ABI, primary_state_ids), sym_pid);
            }

            if (m.abi_version >= 15u) {
                if (m.has_lang_name) {
                    write_ptr_at(offsetof(TsLanguageV15ABI, name), intern_cstr(m.lang_name));
                }
                if (m.has_reserved_words) {
                    write_ptr_at(offsetof(TsLanguageV15ABI, reserved_words), sym_resw);
                }
                write_u16_at(offsetof(TsLanguageV15ABI, max_reserved_word_set_size), static_cast<uint16_t>(m.max_reserved_word_set_size));
                write_u32_at(offsetof(TsLanguageV15ABI, supertype_count), m.supertype_count);
                if (m.has_supertypes) {
                    write_ptr_at(offsetof(TsLanguageV15ABI, supertype_symbols),     sym_st_syms);
                    write_ptr_at(offsetof(TsLanguageV15ABI, supertype_map_slices),  sym_st_slices);
                    write_ptr_at(offsetof(TsLanguageV15ABI, supertype_map_entries), sym_st_entries);
                }
                write_u8_at(offsetof(TsLanguageV15ABI, major_version), m.meta_major);
                write_u8_at(offsetof(TsLanguageV15ABI, minor_version), m.meta_minor);
                write_u8_at(offsetof(TsLanguageV15ABI, patch_version), m.meta_patch);
            }

            // 4E. Exported function: const TSLanguage *tree_sitter_<lang>(void) { return &language; }
            uint32_t exp_w = static_cast<uint32_t>(text_words.size());
            add_sym(m.export_fn_name, SECT_TEXT, true, uint64_t(exp_w) * 4ull, vjobs[fi].hide_symbols);
            mo.text_relocs.push_back({ exp_w * 4u,       sym_language, MREL_PAGE21 });
            append_u32(text_words, enc_adrp(0u));
            mo.text_relocs.push_back({ (exp_w + 1u) * 4u, sym_language, MREL_PAGEOFF12 });
            append_u32(text_words, enc_add_imm_x(0u, 0u, 0u));
            append_u32(text_words, enc_ret());

            // Finalize text bytes & build Mach-O
            mo.text_bytes.resize(text_words.size() * 4u);
            std::memcpy(mo.text_bytes.data(), text_words.data(), mo.text_bytes.size());

            obj_stats[fi] = build_macho_arm64(mo, obj_buffers[fi]);
            if (!obj_stats[fi].ok) {
                macho_failed.store(true, std::memory_order_relaxed);
            }
        });

        tm.macho_build_ms = ms_since(t_macho);
        if (!partial_mode && macho_failed.load()) {
            for (uint32_t fi = 0; fi < nfiles; ++fi) {
                if (!obj_stats[fi].ok) {
                    err = vjobs[fi].raw_input_path + ": " + obj_stats[fi].error;
                    return false;
                }
            }
            err = "Mach-O build failed";
            return false;
        }

        for (uint32_t fi = 0; fi < nfiles; ++fi) {
            if (!obj_stats[fi].ok) continue;
            tm.total_obj_bytes   += obj_stats[fi].total_bytes;
            tm.total_text_bytes  += obj_stats[fi].text_bytes;
            tm.total_const_bytes += obj_stats[fi].const_bytes;
        }

        // Write .o and optional Make depfiles in parallel (unless --no-write)
        std::vector<std::string> wr_errs(nfiles);
        std::vector<uint8_t> wrote_o(nfiles, 0u);
        std::vector<uint8_t> wrote_d(nfiles, 0u);
        std::atomic<bool> wr_failed{false};

        if (!opts.no_write) {
            auto t_wr = Clock::now();
            parallel_for(nfiles, [&](size_t fi) {
                if (!obj_stats[fi].ok) return;
                const auto& vj = vjobs[fi];
                if (!vj.resolved_output.empty()) {
                    if (!write_bytes_atomic(vj.resolved_output, obj_buffers[fi], wr_errs[fi])) {
                        wr_failed.store(true, std::memory_order_relaxed);
                        return;
                    }
                    wrote_o[fi] = 1u;
                }
                if (!vj.resolved_depfile.empty()) {
                    const std::string& target = vj.dep_target.empty() ? vj.raw_output_path : vj.dep_target;
                    std::string dep_str = format_make_depfile(target, vj.raw_input_path, vj.resolved_header);
                    if (!write_string_atomic(vj.resolved_depfile, dep_str, 0644, wr_errs[fi])) {
                        if (wrote_o[fi]) {
                            ::unlink(vj.resolved_output.c_str());
                            wrote_o[fi] = 0u;
                        }
                        wr_failed.store(true, std::memory_order_relaxed);
                        return;
                    }
                    wrote_d[fi] = 1u;
                }
            });
            tm.macho_write_ms = ms_since(t_wr);
        }

        if (partial_mode) {
            for (uint32_t fi = 0; fi < nfiles; ++fi) {
                if (!obj_stats[fi].ok) {
                    (*partial_results)[vjobs[fi].orig_idx] = {
                        false, obj_stats[fi].error.empty() ? "Mach-O build failed" : obj_stats[fi].error
                    };
                } else if (!wr_errs[fi].empty()) {
                    (*partial_results)[vjobs[fi].orig_idx] = { false, wr_errs[fi] };
                } else {
                    (*partial_results)[vjobs[fi].orig_idx] = { true, "" };
                }
            }
        } else if (wr_failed.load()) {
            for (uint32_t fi = 0; fi < nfiles; ++fi) {
                if (wrote_o[fi]) ::unlink(vjobs[fi].resolved_output.c_str());
                if (wrote_d[fi]) ::unlink(vjobs[fi].resolved_depfile.c_str());
            }
            for (uint32_t fi = 0; fi < nfiles; ++fi) {
                if (!wr_errs[fi].empty()) { err = wr_errs[fi]; return false; }
            }
            err = "Failed writing output object files";
            return false;
        }

        tm.total_ms = read_ms + ms_since(t_total);
        return true;
    }
}

bool MetalTsCompiler::Impl::prepare_and_read(
    const std::vector<CompileJobSpec>& jobs,
    const CompileOptions& opts,
    bool partial_mode,
    std::vector<PreparedJob>& out_prep,
    std::vector<FileScanRange>& out_ranges,
    __strong id<MTLBuffer>& out_slab,
    size_t& out_slab_bytes,
    size_t& out_total_src,
    double& out_read_ms,
    std::vector<CompileJobResult>* partial_results,
    std::string& err
) {
    auto t_rd = Clock::now();
    out_prep.clear();
    out_ranges.clear();
    out_slab = nil;
    out_slab_bytes = 0;
    out_total_src = 0;
    out_read_ms = 0.0;

    std::vector<PreparedJob> cand_jobs;
    std::vector<FileScanRange> cand_ranges;
    cand_jobs.reserve(jobs.size());
    cand_ranges.reserve(jobs.size());

    size_t total_slab = 0;
    size_t total_src = 0;

    auto fail_one = [&](size_t idx, const std::string& msg) -> bool {
        if (partial_mode) {
            (*partial_results)[idx] = { false, msg };
            return true;
        }
        err = msg;
        return false;
    };

    for (size_t i = 0; i < jobs.size(); ++i) {
        const auto& j = jobs[i];
        if (j.input_path.empty()) {
            if (!fail_one(i, "Empty input path")) return false;
            continue;
        }
        std::string res_in  = resolve_path(j.cwd, j.input_path);
        std::string res_out = j.output_path.empty() ? std::string{} : resolve_path(j.cwd, j.output_path);
        std::string res_dep = j.depfile_path.empty() ? std::string{} : resolve_path(j.cwd, j.depfile_path);

        if (!opts.no_write && res_out.empty()) {
            if (!fail_one(i, "Missing output path for: " + j.input_path)) return false;
            continue;
        }

        std::string res_hdr;
        if (!res_dep.empty()) {
            if (!resolve_parser_header(j.cwd, j.input_path, j.include_dirs, res_hdr)) {
                if (!fail_one(i, "Cannot resolve tree_sitter/parser.h for depfile: " + j.input_path)) return false;
                continue;
            }
        }

        struct stat st{};
        if (::stat(res_in.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) {
            if (!fail_one(i, "Cannot stat input file: " + j.input_path)) return false;
            continue;
        }
        size_t fsz = static_cast<size_t>(st.st_size);
        if (fsz == 0 || fsz > 0x7FFFFFFFu) {
            if (!fail_one(i, "Invalid file size for: " + j.input_path)) return false;
            continue;
        }
        if (total_slab + fsz + 64u > 0x7FFFFFFFu) {
            if (!fail_one(i, "Batch slab size overflow for: " + j.input_path)) return false;
            continue;
        }

        uint32_t fi = static_cast<uint32_t>(cand_jobs.size());
        FileScanRange fr{};
        fr.slab_off    = static_cast<uint32_t>(total_slab);
        fr.byte_len    = static_cast<uint32_t>(fsz);
        fr.marker_base = fi * TS_MAX_MARKERS_PER_FILE;
        fr.marker_cap  = TS_MAX_MARKERS_PER_FILE;
        cand_ranges.push_back(fr);

        PreparedJob pj{};
        pj.orig_idx         = i;
        pj.raw_input_path   = j.input_path;
        pj.raw_output_path  = j.output_path;
        pj.resolved_input   = std::move(res_in);
        pj.resolved_output  = std::move(res_out);
        pj.resolved_depfile = std::move(res_dep);
        pj.resolved_header  = std::move(res_hdr);
        pj.dep_target       = j.dep_target;
        pj.hide_symbols     = j.hide_symbols;
        cand_jobs.push_back(std::move(pj));

        total_src += fsz;
        total_slab = align_up_sz(total_slab + fsz + 16u, 64u);
    }

    if (cand_jobs.empty()) {
        out_read_ms = ms_since(t_rd);
        return true;
    }

    id<MTLBuffer> src_slab = get_buf(99, total_slab);
    if (!src_slab) {
        std::string msg = "Failed to allocate unified-memory source slab (" + std::to_string(total_slab) + " bytes)";
        if (partial_mode) {
            for (const auto& cj : cand_jobs) (*partial_results)[cj.orig_idx] = { false, msg };
            out_read_ms = ms_since(t_rd);
            return true;
        }
        err = msg;
        return false;
    }
    uint8_t* slab_ptr = static_cast<uint8_t*>([src_slab contents]);

    const size_t ncand = cand_jobs.size();
    std::atomic<bool> rd_fail{false};
    std::vector<std::string> rd_errs(ncand);
    parallel_for(ncand, [&](size_t fi) {
        int fd = ::open(cand_jobs[fi].resolved_input.c_str(), O_RDONLY);
        if (fd < 0) {
            rd_errs[fi] = "Failed to open: " + cand_jobs[fi].raw_input_path;
            rd_fail.store(true, std::memory_order_relaxed);
            return;
        }
        uint8_t* dst = slab_ptr + cand_ranges[fi].slab_off;
        size_t rem = cand_ranges[fi].byte_len;
        size_t off = 0;
        while (rem > 0) {
            ssize_t n = ::pread(fd, dst + off, rem, static_cast<off_t>(off));
            if (n <= 0) {
                rd_errs[fi] = "Failed reading: " + cand_jobs[fi].raw_input_path;
                rd_fail.store(true, std::memory_order_relaxed);
                break;
            }
            off += static_cast<size_t>(n);
            rem -= static_cast<size_t>(n);
        }
        size_t tail_end = align_up_sz(cand_ranges[fi].slab_off + cand_ranges[fi].byte_len + 16u, 64u);
        std::memset(slab_ptr + cand_ranges[fi].slab_off + cand_ranges[fi].byte_len, 0,
                    tail_end - (cand_ranges[fi].slab_off + cand_ranges[fi].byte_len));
        ::close(fd);
    });

    if (rd_fail.load()) {
        if (!partial_mode) {
            for (const auto& e : rd_errs) if (!e.empty()) { err = e; break; }
            return false;
        }
        // Compact out any failed reads while preserving slab_off and re-indexing marker_base
        size_t kept_src = 0;
        for (size_t fi = 0; fi < ncand; ++fi) {
            if (!rd_errs[fi].empty()) {
                (*partial_results)[cand_jobs[fi].orig_idx] = { false, rd_errs[fi] };
                // Zero this file's slice in slab so Stage 0 SWAR scan ignores it cleanly
                std::memset(slab_ptr + cand_ranges[fi].slab_off, 0, cand_ranges[fi].byte_len);
                continue;
            }
            FileScanRange fr = cand_ranges[fi];
            fr.marker_base = static_cast<uint32_t>(out_prep.size()) * TS_MAX_MARKERS_PER_FILE;
            out_ranges.push_back(fr);
            out_prep.push_back(std::move(cand_jobs[fi]));
            kept_src += fr.byte_len;
        }
        out_total_src = kept_src;
    } else {
        out_prep = std::move(cand_jobs);
        out_ranges = std::move(cand_ranges);
        out_total_src = total_src;
    }

    out_slab = src_slab;
    out_slab_bytes = total_slab;
    out_read_ms = ms_since(t_rd);
    return true;
}

bool MetalTsCompiler::compile_batch(
    const std::vector<CompileJobSpec>& jobs,
    const CompileOptions& opts,
    StageTimings& out_timings,
    std::vector<StageTimings>* out_warm_timings,
    std::string& err
) {
    @autoreleasepool {
        if (jobs.empty()) {
            err = "No input files provided";
            return false;
        }

        std::vector<PreparedJob> prep;
        std::vector<FileScanRange> ranges;
        id<MTLBuffer> src_slab = nil;
        size_t total_slab = 0;
        size_t total_src = 0;
        double read_ms = 0.0;

        if (!impl_->prepare_and_read(jobs, opts, false, prep, ranges, src_slab,
                                     total_slab, total_src, read_ms, nullptr, err)) {
            return false;
        }

        if (!impl_->run_once(src_slab, total_slab, ranges, prep, opts, false, nullptr,
                             total_src, read_ms, out_timings, err)) {
            return false;
        }

        if (opts.warm_iters > 0 && out_warm_timings) {
            out_warm_timings->clear();
            out_warm_timings->reserve(opts.warm_iters);
            for (int it = 0; it < opts.warm_iters; ++it) {
                StageTimings wtm;
                if (!impl_->run_once(src_slab, total_slab, ranges, prep, opts, false, nullptr,
                                     total_src, 0.0, wtm, err)) {
                    return false;
                }
                out_warm_timings->push_back(wtm);
            }
        }
        return true;
    }
}

void MetalTsCompiler::compile_batch_partial(
    const std::vector<CompileJobSpec>& jobs,
    const CompileOptions& opts,
    std::vector<CompileJobResult>& out_results,
    StageTimings* out_timings
) {
    @autoreleasepool {
        out_results.assign(jobs.size(), CompileJobResult{ false, "" });
        StageTimings local_tm{};
        if (jobs.empty()) {
            if (out_timings) *out_timings = local_tm;
            return;
        }

        std::vector<PreparedJob> prep;
        std::vector<FileScanRange> ranges;
        id<MTLBuffer> src_slab = nil;
        size_t total_slab = 0;
        size_t total_src = 0;
        double read_ms = 0.0;
        std::string unused_err;

        impl_->prepare_and_read(jobs, opts, true, prep, ranges, src_slab,
                                total_slab, total_src, read_ms, &out_results, unused_err);
        if (!prep.empty()) {
            impl_->run_once(src_slab, total_slab, ranges, prep, opts, true, &out_results,
                            total_src, read_ms, local_tm, unused_err);
        } else {
            local_tm.read_slab_ms = read_ms;
            local_tm.total_ms = read_ms;
        }
        if (out_timings) *out_timings = local_tm;
    }
}

} // namespace tscc
