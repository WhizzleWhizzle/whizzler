#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tscc {

struct CompileJobSpec {
    std::string input_path;
    std::string output_path; // empty if no_write
    std::string depfile_path;
    std::string dep_target;
    std::vector<std::string> include_dirs;
    bool hide_symbols = false;
    std::string cwd;
};

struct CompileJobResult {
    bool        ok = false;
    std::string error; // non-empty when !ok
};

struct StageTimings {
    double read_slab_ms       = 0.0;
    double gpu_sec_scan_wall  = 0.0;
    double gpu_sec_scan_gpu   = 0.0;
    double meta_enum_ms       = 0.0;
    double gpu_tbl_scan_wall  = 0.0;
    double gpu_tbl_scan_gpu   = 0.0;
    double prefix_alloc_ms    = 0.0;
    double gpu_tbl_mat_wall   = 0.0;
    double gpu_tbl_mat_gpu    = 0.0;
    double gpu_lex_cg_wall    = 0.0;
    double gpu_lex_cg_gpu     = 0.0;
    double macho_build_ms     = 0.0;
    double macho_write_ms     = 0.0;
    double total_ms           = 0.0;

    size_t   total_src_bytes   = 0;
    size_t   total_obj_bytes   = 0;
    size_t   total_text_bytes  = 0;
    size_t   total_const_bytes = 0;
    uint32_t total_lex_cases   = 0;
    uint32_t file_count        = 0;
};

struct CompileOptions {
    bool no_write   = false;
    int  warm_iters = 0;     // if > 0, run N warm iterations keeping source slab in unified memory
    bool verbose    = false;
};

class MetalTsCompiler {
public:
    MetalTsCompiler();
    ~MetalTsCompiler();

    // Initialize Metal device, command queue, and PSOs (using MTLBinaryArchive cache).
    // Uses exe_dir/ts_shaders.metallib if present beside the executable, else embedded metallib.
    // Binary archive is cached at (cache_dir.empty() ? exe_dir : cache_dir)/metal-tscc-v1.binarchive.
    bool init(
        const std::string& exe_dir,
        std::string& err,
        double* init_ms_out = nullptr,
        const std::string& cache_dir = ""
    );

    // Compile 1 or many tree-sitter parser.c files in a single GPU batch.
    // Fails closed (returns false, writes ZERO .o/depfile files) if ANY file is invalid or unsupported.
    bool compile_batch(
        const std::vector<CompileJobSpec>& jobs,
        const CompileOptions& opts,
        StageTimings& out_timings,
        std::vector<StageTimings>* out_warm_timings,
        std::string& err
    );

    // Compile 1 or many jobs in a single GPU batch with strict per-file failure isolation.
    // Invalid jobs fail individually (writing zero files) while all valid jobs succeed on the GPU.
    void compile_batch_partial(
        const std::vector<CompileJobSpec>& jobs,
        const CompileOptions& opts,
        std::vector<CompileJobResult>& out_results,
        StageTimings* out_timings = nullptr
    );

    std::string device_name() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace tscc
