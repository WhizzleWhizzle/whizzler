#include "daemon.hpp"
#include "gpu_pipeline.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <mach-o/dyld.h>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

std::string get_exe_dir() {
    uint32_t sz = 0;
    _NSGetExecutablePath(nullptr, &sz);
    std::string buf(sz, '\0');
    if (_NSGetExecutablePath(buf.data(), &sz) == 0) {
        std::error_code ec;
        auto p = fs::canonical(fs::path(buf.c_str()), ec);
        if (!ec) return p.parent_path().string();
        return fs::path(buf.c_str()).parent_path().string();
    }
    return ".";
}

bool is_supported_arch(const std::string& arch) {
    return arch == "arm64" || arch == "aarch64";
}

bool is_supported_target(const std::string& target) {
    bool arch_ok = (target == "arm64" || target == "aarch64" ||
                    target.rfind("arm64-", 0) == 0 ||
                    target.rfind("aarch64-", 0) == 0);
    if (!arch_ok) return false;
    if (target.find('-') != std::string::npos) {
        bool is_macos = (target.find("darwin") != std::string::npos ||
                         target.find("macos") != std::string::npos);
        if (!is_macos) return false;
    }
    return true;
}

void handle_define_macro(const std::string& macro, bool& define_hide_symbols) {
    if (macro == "TREE_SITTER_HIDE_SYMBOLS" ||
        macro.rfind("TREE_SITTER_HIDE_SYMBOLS=", 0) == 0) {
        define_hide_symbols = true;
    }
}

void handle_undef_macro(const std::string& macro, bool& define_hide_symbols) {
    if (macro == "TREE_SITTER_HIDE_SYMBOLS") {
        define_hide_symbols = false;
    }
}

void print_timings(const char* label, const tscc::StageTimings& t, double init_ms) {
    double total_gpu = t.gpu_sec_scan_gpu + t.gpu_tbl_scan_gpu + t.gpu_tbl_mat_gpu + t.gpu_lex_cg_gpu;
    double mb = static_cast<double>(t.total_src_bytes) / 1e6;
    double throughput = (t.total_ms > 0.0) ? (mb / (t.total_ms / 1000.0)) : 0.0;

    std::printf(
        "[metal-tscc] %s: %u file(s), %.2f MB src -> %.2f MB .o (%u lex cases)\n"
        "  Metal Init:        %6.2f ms\n"
        "  Read/Slab:         %6.2f ms\n"
        "  GPU Section Scan:  %6.2f ms wall  (%5.2f ms GPU)\n"
        "  Meta/Enum Host:    %6.2f ms\n"
        "  GPU Table Scan:    %6.2f ms wall  (%5.2f ms GPU)\n"
        "  Prefix/Alloc:      %6.2f ms\n"
        "  GPU Table Mat:     %6.2f ms wall  (%5.2f ms GPU)\n"
        "  GPU Lex Codegen:   %6.2f ms wall  (%5.2f ms GPU)\n"
        "  Mach-O Build:      %6.2f ms\n"
        "  Mach-O Write:      %6.2f ms\n"
        "  TOTAL:             %6.2f ms wall  (%5.2f ms GPU)  [%.1f MB/s]\n",
        label,
        t.file_count,
        mb,
        static_cast<double>(t.total_obj_bytes) / 1e6,
        t.total_lex_cases,
        init_ms,
        t.read_slab_ms,
        t.gpu_sec_scan_wall, t.gpu_sec_scan_gpu,
        t.meta_enum_ms,
        t.gpu_tbl_scan_wall, t.gpu_tbl_scan_gpu,
        t.prefix_alloc_ms,
        t.gpu_tbl_mat_wall, t.gpu_tbl_mat_gpu,
        t.gpu_lex_cg_wall, t.gpu_lex_cg_gpu,
        t.macho_build_ms,
        t.macho_write_ms,
        t.total_ms, total_gpu,
        throughput
    );
}

void print_usage() {
    std::fprintf(stderr,
        "Usage:\n"
        "  Single-file mode (drop-in C compiler):\n"
        "    metal-tscc -c <parser.c> -o <parser.o> [-I <dir>] [-MF <dep>] [-MT <tgt>]\n"
        "               [-DTREE_SITTER_HIDE_SYMBOLS -fvisibility=hidden] [--cache-dir <dir>] [-v]\n"
        "  Batch GPU mode:\n"
        "    metal-tscc --batch -o <out_dir> [--cache-dir <dir>] [--warm-iters N] [--no-write] [-v] <file1.c> ...\n"
        "  Resident Daemon mode:\n"
        "    metal-tscc --daemon --socket <path> [--idle-secs N] [--cache-dir <dir>] [-v]\n"
    );
}

std::string make_batch_out_name(const std::string& input_path, size_t idx) {
    fs::path p(input_path);
    // Include parent dirs so multiple `src/parser.c` files get unique .o names
    std::vector<std::string> parts;
    for (auto it = p.begin(); it != p.end(); ++it) {
        parts.push_back(it->string());
    }
    std::string tag;
    for (size_t i = (parts.size() > 4 ? parts.size() - 4 : 0); i < parts.size(); ++i) {
        if (parts[i] == "src" || parts[i] == "parser.c") continue;
        if (!tag.empty()) tag += "__";
        tag += parts[i];
    }
    if (tag.empty()) tag = "grammar_" + std::to_string(idx);
    for (char& c : tag) {
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-')) {
            c = '_';
        }
    }
    return tag + ".o";
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 2;
    }

    bool daemon_mode  = false;
    bool batch_mode   = false;
    bool compile_only = false;
    tscc::CompileOptions opts;

    std::string socket_path;
    std::string cache_dir;
    int idle_secs = 300;

    std::string out_arg;
    std::string depfile_path;
    std::string dep_target;
    std::vector<std::string> iquote_dirs;
    std::vector<std::string> i_dirs;
    std::vector<std::string> isystem_dirs;
    bool define_hide_symbols = false;
    bool visibility_hidden   = false;

    std::vector<std::string> inputs;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--daemon") {
            daemon_mode = true;
        } else if (a == "--socket" && i + 1 < argc) {
            socket_path = argv[++i];
        } else if (a.rfind("--socket=", 0) == 0) {
            socket_path = a.substr(9);
        } else if (a == "--idle-secs" && i + 1 < argc) {
            idle_secs = std::atoi(argv[++i]);
        } else if (a.rfind("--idle-secs=", 0) == 0) {
            idle_secs = std::atoi(a.substr(12).c_str());
        } else if (a == "--cache-dir" && i + 1 < argc) {
            cache_dir = argv[++i];
        } else if (a.rfind("--cache-dir=", 0) == 0) {
            cache_dir = a.substr(12);
        } else if (a == "--batch") {
            batch_mode = true;
        } else if (a == "--no-write") {
            opts.no_write = true;
        } else if (a == "--warm-iters" && i + 1 < argc) {
            opts.warm_iters = std::atoi(argv[++i]);
        } else if (a == "-v" || a == "--verbose" || a == "--timings") {
            opts.verbose = true;
        } else if (a == "-c") {
            compile_only = true;
        } else if (a == "-o" && i + 1 < argc) {
            out_arg = argv[++i];
        } else if (a.rfind("-o", 0) == 0 && a.size() > 2) {
            out_arg = a.substr(2);
        } else if (a == "-I" && i + 1 < argc) {
            i_dirs.push_back(argv[++i]);
        } else if (a.rfind("-I", 0) == 0 && a.size() > 2) {
            i_dirs.push_back(a.substr(2));
        } else if (a == "-iquote" && i + 1 < argc) {
            iquote_dirs.push_back(argv[++i]);
        } else if (a.rfind("-iquote", 0) == 0 && a.size() > 7) {
            iquote_dirs.push_back(a.substr(7));
        } else if (a == "-isystem" && i + 1 < argc) {
            isystem_dirs.push_back(argv[++i]);
        } else if (a.rfind("-isystem", 0) == 0 && a.size() > 8) {
            isystem_dirs.push_back(a.substr(8));
        } else if (a == "-MF" && i + 1 < argc) {
            depfile_path = argv[++i];
        } else if (a.rfind("-MF", 0) == 0 && a.size() > 3) {
            depfile_path = a.substr(3);
        } else if ((a == "-MT" || a == "-MQ") && i + 1 < argc) {
            dep_target = argv[++i];
        } else if ((a.rfind("-MT", 0) == 0 || a.rfind("-MQ", 0) == 0) && a.size() > 3) {
            dep_target = a.substr(3);
        } else if (a == "-D" && i + 1 < argc) {
            handle_define_macro(argv[++i], define_hide_symbols);
        } else if (a.rfind("-D", 0) == 0 && a.size() > 2) {
            handle_define_macro(a.substr(2), define_hide_symbols);
        } else if (a == "-U" && i + 1 < argc) {
            handle_undef_macro(argv[++i], define_hide_symbols);
        } else if (a.rfind("-U", 0) == 0 && a.size() > 2) {
            handle_undef_macro(a.substr(2), define_hide_symbols);
        } else if (a.rfind("-fvisibility=", 0) == 0) {
            visibility_hidden = (a == "-fvisibility=hidden");
        } else if (a == "-arch" && i + 1 < argc) {
            std::string arch = argv[++i];
            if (!is_supported_arch(arch)) {
                std::fprintf(stderr, "metal-tscc: FAIL-CLOSED: unsupported -arch %s (only arm64 supported)\n", arch.c_str());
                return 1;
            }
        } else if ((a == "-target" || a == "--target") && i + 1 < argc) {
            std::string tgt = argv[++i];
            if (!is_supported_target(tgt)) {
                std::fprintf(stderr, "metal-tscc: FAIL-CLOSED: unsupported target %s (only arm64 macOS supported)\n", tgt.c_str());
                return 1;
            }
        } else if (a.rfind("--target=", 0) == 0) {
            std::string tgt = a.substr(9);
            if (!is_supported_target(tgt)) {
                std::fprintf(stderr, "metal-tscc: FAIL-CLOSED: unsupported target %s (only arm64 macOS supported)\n", tgt.c_str());
                return 1;
            }
        } else if (a == "-include") {
            if (i + 1 < argc) ++i;
        } else if (a.rfind("-O", 0) == 0 || a.rfind("-std=", 0) == 0 || a.rfind("-f", 0) == 0 ||
                   a.rfind("-W", 0) == 0 || a.rfind("-m", 0) == 0 || a.rfind("-g", 0) == 0 ||
                   a == "-w" || a == "-MD" || a == "-MMD" || a == "-MP" || a == "-pipe" || a == "-pthread") {
            // Benign compiler flags ignored
        } else if (a == "-h" || a == "--help") {
            print_usage();
            return 0;
        } else if (!a.empty() && a[0] == '-') {
            std::fprintf(stderr, "metal-tscc: unsupported flag: %s\n", a.c_str());
            return 1;
        } else {
            inputs.push_back(a);
        }
    }

    const std::string exe_dir = get_exe_dir();

    if (daemon_mode) {
        if (idle_secs < 0) {
            std::fprintf(stderr, "metal-tscc --daemon: --idle-secs must be >= 0\n");
            return 2;
        }
        tscc::DaemonConfig dcfg;
        dcfg.socket_path = socket_path;
        dcfg.cache_dir   = cache_dir;
        dcfg.exe_dir     = exe_dir;
        dcfg.idle_secs   = idle_secs;
        dcfg.verbose     = opts.verbose;
        return tscc::run_daemon(dcfg);
    }

    if (inputs.empty()) {
        std::fprintf(stderr, "metal-tscc: no input files\n");
        return 2;
    }

    std::vector<std::string> all_inc_dirs;
    all_inc_dirs.reserve(iquote_dirs.size() + i_dirs.size() + isystem_dirs.size());
    all_inc_dirs.insert(all_inc_dirs.end(), iquote_dirs.begin(), iquote_dirs.end());
    all_inc_dirs.insert(all_inc_dirs.end(), i_dirs.begin(), i_dirs.end());
    all_inc_dirs.insert(all_inc_dirs.end(), isystem_dirs.begin(), isystem_dirs.end());

    const bool hide_symbols = (define_hide_symbols && visibility_hidden);

    std::vector<tscc::CompileJobSpec> jobs;
    if (batch_mode) {
        if (!opts.no_write && out_arg.empty()) {
            std::fprintf(stderr, "metal-tscc: --batch requires -o <out_dir> (or --no-write)\n");
            return 2;
        }
        if (!opts.no_write) {
            std::error_code ec;
            fs::create_directories(out_arg, ec);
        }
        for (size_t i = 0; i < inputs.size(); ++i) {
            tscc::CompileJobSpec spec;
            spec.input_path   = inputs[i];
            spec.output_path  = opts.no_write ? std::string{} : (fs::path(out_arg) / make_batch_out_name(inputs[i], i)).string();
            spec.include_dirs = all_inc_dirs;
            spec.hide_symbols = hide_symbols;
            jobs.push_back(std::move(spec));
        }
    } else {
        if (inputs.size() != 1) {
            std::fprintf(stderr, "metal-tscc: single-file mode expects 1 input (use --batch for multiple)\n");
            return 2;
        }
        std::string op = out_arg;
        if (!opts.no_write && op.empty()) {
            fs::path p(inputs[0]);
            p.replace_extension(".o");
            op = p.filename().string();
        }
        (void)compile_only;
        tscc::CompileJobSpec spec;
        spec.input_path   = inputs[0];
        spec.output_path  = opts.no_write ? std::string{} : op;
        spec.depfile_path = depfile_path;
        spec.dep_target   = dep_target;
        spec.include_dirs = all_inc_dirs;
        spec.hide_symbols = hide_symbols;
        jobs.push_back(std::move(spec));
    }

    tscc::MetalTsCompiler compiler;
    std::string err;
    double init_ms = 0.0;
    if (!compiler.init(exe_dir, err, &init_ms, cache_dir)) {
        std::fprintf(stderr, "metal-tscc: init failed: %s\n", err.c_str());
        return 1;
    }

    tscc::StageTimings cold_tm;
    std::vector<tscc::StageTimings> warm_tms;
    if (!compiler.compile_batch(jobs, opts, cold_tm, opts.warm_iters > 0 ? &warm_tms : nullptr, err)) {
        std::fprintf(stderr, "metal-tscc: FAIL-CLOSED: %s\n", err.c_str());
        return 1;
    }

    if (opts.verbose || batch_mode) {
        std::printf("[metal-tscc] Device: %s\n", compiler.device_name().c_str());
        print_timings(opts.no_write ? "COLD (no-write)" : "COLD", cold_tm, init_ms);
        if (!warm_tms.empty()) {
            tscc::StageTimings best = warm_tms[0];
            for (const auto& w : warm_tms) {
                if (w.total_ms < best.total_ms) best = w;
            }
            print_timings(opts.no_write ? "WARM BEST (no-write)" : "WARM BEST (+write)", best, 0.0);
        }
    }

    return 0;
}
