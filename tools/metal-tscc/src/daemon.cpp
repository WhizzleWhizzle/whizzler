#include "daemon.hpp"
#include "gpu_pipeline.hpp"
#include "io_util.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <poll.h>
#include <string>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/un.h>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

namespace tscc {

namespace {

using Clock = std::chrono::steady_clock;

constexpr uint32_t kMaxFrameBytes = 1048576u; // 1 MiB
constexpr size_t   kMaxBatchSize  = 32u;
constexpr int      kSockTimeoutSec = 5;

volatile sig_atomic_t g_stop_requested = 0;
int g_sig_pipe_w = -1;

void handle_stop_signal(int /*sig*/) {
    g_stop_requested = 1;
    int fd = g_sig_pipe_w;
    if (fd >= 0) {
        uint8_t b = 1u;
        ssize_t r = ::write(fd, &b, 1);
        (void)r;
    }
}

std::string generate_hex_token_64() {
    uint8_t raw[32];
    ::arc4random_buf(raw, sizeof(raw));
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (uint8_t b : raw) {
        out.push_back(kHex[(b >> 4) & 0xFu]);
        out.push_back(kHex[b & 0xFu]);
    }
    return out;
}

bool ct_equal(const std::string& a, const std::string& b) {
    volatile uint8_t diff = static_cast<uint8_t>(a.size() != b.size());
    size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        diff = static_cast<uint8_t>(diff | (static_cast<uint8_t>(a[i]) ^ static_cast<uint8_t>(b[i])));
    }
    return diff == 0u;
}

void set_fd_cloexec(int fd) {
    int fl = ::fcntl(fd, F_GETFD);
    if (fl >= 0) ::fcntl(fd, F_SETFD, fl | FD_CLOEXEC);
}

void set_fd_nonblock(int fd, bool nonblock) {
    int fl = ::fcntl(fd, F_GETFL);
    if (fl < 0) return;
    if (nonblock) fl |= O_NONBLOCK;
    else fl &= ~O_NONBLOCK;
    ::fcntl(fd, F_SETFL, fl);
}

void configure_client_socket(int cfd) {
    set_fd_cloexec(cfd);
    // macOS accept() inherits O_NONBLOCK from listen_fd; restore blocking mode with explicit timeouts.
    set_fd_nonblock(cfd, false);

    int one = 1;
    ::setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));

    struct timeval tv{};
    tv.tv_sec  = kSockTimeoutSec;
    tv.tv_usec = 0;
    ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

enum class ReadExactResult {
    Ok,
    EofAtStart,
    Error,
};

ReadExactResult read_exact(int fd, void* dst, size_t n, bool allow_eof_at_start) {
    auto* p = static_cast<uint8_t*>(dst);
    size_t got = 0;
    while (got < n) {
        ssize_t r = ::read(fd, p + got, n - got);
        if (r > 0) {
            got += static_cast<size_t>(r);
            continue;
        }
        if (r == 0) {
            if (got == 0 && allow_eof_at_start) return ReadExactResult::EofAtStart;
            return ReadExactResult::Error;
        }
        if (errno == EINTR) {
            if (g_stop_requested) return ReadExactResult::Error;
            continue;
        }
        return ReadExactResult::Error;
    }
    return ReadExactResult::Ok;
}

bool write_all(int fd, const void* src, size_t n) {
    const auto* p = static_cast<const uint8_t*>(src);
    size_t sent = 0;
    while (sent < n) {
        ssize_t w = ::write(fd, p + sent, n - sent);
        if (w > 0) {
            sent += static_cast<size_t>(w);
            continue;
        }
        if (w < 0 && errno == EINTR) continue;
        return false;
    }
    return true;
}

void send_frame(int fd, const std::vector<std::string>& fields) {
    std::string payload;
    size_t est = 0;
    for (const auto& f : fields) est += f.size() + 1;
    payload.reserve(est);
    for (const auto& f : fields) {
        for (char c : f) {
            payload.push_back(c == '\0' ? ' ' : c);
        }
        payload.push_back('\0');
    }
    uint32_t len = static_cast<uint32_t>(payload.size());
    uint8_t hdr[4] = {
        static_cast<uint8_t>(len & 0xFFu),
        static_cast<uint8_t>((len >> 8) & 0xFFu),
        static_cast<uint8_t>((len >> 16) & 0xFFu),
        static_cast<uint8_t>((len >> 24) & 0xFFu),
    };
    if (!write_all(fd, hdr, 4)) return;
    if (!payload.empty()) write_all(fd, payload.data(), payload.size());
}

enum class FrameStatus {
    Ok,
    EofEmpty,
    ProtocolErr,
    IoErr,
};

FrameStatus read_frame(int fd, std::vector<std::string>& out_fields, std::string& out_err) {
    out_fields.clear();
    uint8_t hdr[4];
    ReadExactResult hr = read_exact(fd, hdr, 4, true);
    if (hr == ReadExactResult::EofAtStart) return FrameStatus::EofEmpty;
    if (hr == ReadExactResult::Error) {
        out_err = "incomplete frame header or read timeout";
        return FrameStatus::IoErr;
    }

    uint32_t payload_len = static_cast<uint32_t>(hdr[0]) |
                           (static_cast<uint32_t>(hdr[1]) << 8) |
                           (static_cast<uint32_t>(hdr[2]) << 16) |
                           (static_cast<uint32_t>(hdr[3]) << 24);
    if (payload_len == 0u || payload_len > kMaxFrameBytes) {
        out_err = "invalid frame payload length: " + std::to_string(payload_len);
        return FrameStatus::ProtocolErr;
    }

    std::string buf(payload_len, '\0');
    ReadExactResult pr = read_exact(fd, buf.data(), payload_len, false);
    if (pr != ReadExactResult::Ok) {
        out_err = "incomplete frame payload or read timeout";
        return FrameStatus::IoErr;
    }

    if (buf.back() != '\0') {
        out_err = "malformed frame: missing trailing NUL";
        return FrameStatus::ProtocolErr;
    }

    size_t pos = 0;
    while (pos < buf.size()) {
        size_t nul = buf.find('\0', pos);
        if (nul == std::string::npos) {
            out_err = "malformed frame: unterminated field";
            return FrameStatus::ProtocolErr;
        }
        out_fields.emplace_back(buf.data() + pos, nul - pos);
        pos = nul + 1;
    }
    return FrameStatus::Ok;
}

struct PendingCompile {
    int            fd = -1;
    CompileJobSpec job;
};

// Classify and handle one already-accepted client connection.
// If it's a valid COMPILE request, pushes onto `batch` (caller owns fd until reply).
// For all other requests (PING, SHUTDOWN, ERR, EOF), replies and closes `cfd` immediately.
void process_client(
    int cfd,
    const std::string& token,
    std::vector<PendingCompile>& batch,
    bool& shutdown_requested
) {
    configure_client_socket(cfd);

    std::vector<std::string> fields;
    std::string ferr;
    FrameStatus st = read_frame(cfd, fields, ferr);
    if (st == FrameStatus::EofEmpty) {
        ::close(cfd);
        return;
    }
    if (st == FrameStatus::ProtocolErr) {
        send_frame(cfd, { "ERR", ferr });
        ::close(cfd);
        return;
    }
    if (st == FrameStatus::IoErr) {
        ::close(cfd);
        return;
    }

    if (fields.size() < 3) {
        send_frame(cfd, { "ERR", "too few fields" });
        ::close(cfd);
        return;
    }
    if (fields[0] != "WZTS1") {
        send_frame(cfd, { "ERR", "unsupported protocol version" });
        ::close(cfd);
        return;
    }
    if (!ct_equal(fields[1], token)) {
        send_frame(cfd, { "ERR", "invalid auth token" });
        ::close(cfd);
        return;
    }

    const std::string& op = fields[2];
    if (op == "PING") {
        send_frame(cfd, { "OK", "PONG" });
        ::close(cfd);
        return;
    }
    if (op == "SHUTDOWN") {
        send_frame(cfd, { "OK", "BYE" });
        ::close(cfd);
        shutdown_requested = true;
        return;
    }
    if (op == "COMPILE") {
        if (fields.size() < 9) {
            send_frame(cfd, { "ERR", "COMPILE requires at least 9 fields" });
            ::close(cfd);
            return;
        }
        if (fields[8] != "0" && fields[8] != "1") {
            send_frame(cfd, { "ERR", "invalid hide_symbols field (expected '0' or '1')" });
            ::close(cfd);
            return;
        }
        if (fields[4].empty() || fields[5].empty()) {
            send_frame(cfd, { "ERR", "COMPILE requires non-empty input_path and output_path" });
            ::close(cfd);
            return;
        }

        CompileJobSpec spec;
        spec.cwd          = fields[3];
        spec.input_path   = fields[4];
        spec.output_path  = fields[5];
        spec.depfile_path = fields[6];
        spec.dep_target   = fields[7];
        spec.hide_symbols = (fields[8] == "1");
        spec.include_dirs.reserve(fields.size() - 9);
        for (size_t i = 9; i < fields.size(); ++i) {
            spec.include_dirs.push_back(fields[i]);
        }
        batch.push_back(PendingCompile{ cfd, std::move(spec) });
        return;
    }

    send_frame(cfd, { "ERR", "unknown op: " + op });
    ::close(cfd);
}

struct DaemonCleanup {
    int         lock_fd    = -1;
    int         listen_fd  = -1;
    int         sig_pipe_r = -1;
    int         sig_pipe_w = -1;
    std::string socket_path;
    std::string token_path;
    bool        wrote_token  = false;
    bool        bound_socket = false;

    ~DaemonCleanup() {
        g_sig_pipe_w = -1;
        if (listen_fd >= 0)  ::close(listen_fd);
        if (sig_pipe_r >= 0) ::close(sig_pipe_r);
        if (sig_pipe_w >= 0) ::close(sig_pipe_w);
        if (bound_socket && !socket_path.empty()) ::unlink(socket_path.c_str());
        if (wrote_token  && !token_path.empty())  ::unlink(token_path.c_str());
        if (lock_fd >= 0)    ::close(lock_fd);
    }
};

} // namespace

int run_daemon(const DaemonConfig& cfg) {
    if (cfg.socket_path.empty()) {
        std::fprintf(stderr, "metal-tscc --daemon: --socket <path> is required\n");
        return 2;
    }

    struct sockaddr_un addr{};
    if (cfg.socket_path.size() >= sizeof(addr.sun_path)) {
        std::fprintf(stderr, "metal-tscc --daemon: socket path too long (max %zu bytes): %s\n",
                     sizeof(addr.sun_path) - 1, cfg.socket_path.c_str());
        return 1;
    }

    // Ignore SIGPIPE so disconnected clients never kill the daemon
    std::signal(SIGPIPE, SIG_IGN);

    DaemonCleanup cleanup;
    cleanup.socket_path = cfg.socket_path;
    cleanup.token_path  = cfg.socket_path + ".token";

    // Create self-pipe for race-free SIGINT/SIGTERM wakeup inside poll()
    int sp[2] = { -1, -1 };
    if (::pipe(sp) != 0) {
        std::fprintf(stderr, "metal-tscc --daemon: pipe() failed: %s\n", std::strerror(errno));
        return 1;
    }
    cleanup.sig_pipe_r = sp[0];
    cleanup.sig_pipe_w = sp[1];
    set_fd_cloexec(sp[0]);
    set_fd_cloexec(sp[1]);
    set_fd_nonblock(sp[0], true);
    set_fd_nonblock(sp[1], true);
    g_stop_requested = 0;
    g_sig_pipe_w = sp[1];

    struct sigaction sa{};
    sa.sa_handler = handle_stop_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    ::sigaction(SIGINT,  &sa, nullptr);
    ::sigaction(SIGTERM, &sa, nullptr);

    // Ensure parent directories for socket exist
    fs::path sock_p(cfg.socket_path);
    fs::path sock_parent = sock_p.parent_path();
    if (!sock_parent.empty()) {
        std::error_code ec;
        fs::create_directories(sock_parent, ec);
        if (ec) {
            std::fprintf(stderr, "metal-tscc --daemon: failed creating socket parent dir %s: %s\n",
                         sock_parent.c_str(), ec.message().c_str());
            return 1;
        }
    }

    // Acquire non-blocking exclusive flock on `<socket>.lock` so concurrent lazy spawners
    // never race or unlink a live daemon's socket/token.
    std::string lock_path = cfg.socket_path + ".lock";
    int lock_fd = ::open(lock_path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
    if (lock_fd >= 0) {
        if (::flock(lock_fd, LOCK_EX | LOCK_NB) != 0) {
            ::close(lock_fd);
            return 0; // Another live daemon already owns this socket
        }
        cleanup.lock_fd = lock_fd;
    }

    // Default cache_dir to dirname(socket) in daemon mode
    std::string effective_cache_dir = cfg.cache_dir;
    if (effective_cache_dir.empty()) {
        effective_cache_dir = sock_parent.empty() ? "." : sock_parent.string();
    }

    // Initialize MetalTsCompiler ONCE before writing token or accepting connections
    MetalTsCompiler compiler;
    std::string err;
    double init_ms = 0.0;
    if (!compiler.init(cfg.exe_dir, err, &init_ms, effective_cache_dir)) {
        std::fprintf(stderr, "metal-tscc --daemon: Metal init failed: %s\n", err.c_str());
        return 1;
    }

    // Generate 256-bit random auth token and write atomically with 0600 perms BEFORE listening
    std::string token = generate_hex_token_64();
    if (!write_string_atomic(cleanup.token_path, token, 0600, err)) {
        std::fprintf(stderr, "metal-tscc --daemon: failed writing auth token: %s\n", err.c_str());
        return 1;
    }
    cleanup.wrote_token = true;

    // Unlink stale socket, bind with restrictive umask + explicit chmod(0600), and listen
    ::unlink(cfg.socket_path.c_str());

    int listen_fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (listen_fd < 0) {
        std::fprintf(stderr, "metal-tscc --daemon: socket() failed: %s\n", std::strerror(errno));
        return 1;
    }
    cleanup.listen_fd = listen_fd;
    set_fd_cloexec(listen_fd);
    set_fd_nonblock(listen_fd, true);

    addr.sun_family = AF_UNIX;
    std::strncpy(addr.sun_path, cfg.socket_path.c_str(), sizeof(addr.sun_path) - 1);

    mode_t old_umask = ::umask(0177);
    int bind_rc = ::bind(listen_fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr));
    int bind_errno = errno;
    ::umask(old_umask);
    if (bind_rc != 0) {
        std::fprintf(stderr, "metal-tscc --daemon: bind(%s) failed: %s\n",
                     cfg.socket_path.c_str(), std::strerror(bind_errno));
        return 1;
    }
    cleanup.bound_socket = true;

    if (::chmod(cfg.socket_path.c_str(), 0600) != 0) {
        std::fprintf(stderr, "metal-tscc --daemon: chmod(0600) failed: %s\n", std::strerror(errno));
        return 1;
    }
    if (::listen(listen_fd, 128) != 0) {
        std::fprintf(stderr, "metal-tscc --daemon: listen() failed: %s\n", std::strerror(errno));
        return 1;
    }

    if (cfg.verbose) {
        std::fprintf(stderr,
            "[metal-tscc-daemon] listening on %s (device=%s, init=%.2f ms, idle=%ds)\n",
            cfg.socket_path.c_str(), compiler.device_name().c_str(), init_ms, cfg.idle_secs);
    }

    const int64_t idle_ms = (cfg.idle_secs > 0) ? (int64_t(cfg.idle_secs) * 1000LL) : -1LL;
    auto last_activity = Clock::now();
    bool shutdown_requested = false;

    std::vector<PendingCompile> batch;
    batch.reserve(kMaxBatchSize);
    CompileOptions comp_opts;
    comp_opts.no_write   = false;
    comp_opts.warm_iters = 0;
    comp_opts.verbose    = false;

    while (!shutdown_requested && !g_stop_requested) {
        int poll_timeout = -1;
        if (idle_ms > 0) {
            auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                Clock::now() - last_activity).count();
            int64_t rem = idle_ms - elapsed_ms;
            if (rem <= 0) break;
            poll_timeout = static_cast<int>(std::min<int64_t>(rem, 60000LL));
        }

        struct pollfd pfds[2];
        pfds[0].fd      = listen_fd;
        pfds[0].events  = POLLIN;
        pfds[0].revents = 0;
        pfds[1].fd      = cleanup.sig_pipe_r;
        pfds[1].events  = POLLIN;
        pfds[1].revents = 0;

        int prc = ::poll(pfds, 2, poll_timeout);
        if (prc < 0) {
            if (errno == EINTR) continue;
            std::fprintf(stderr, "metal-tscc --daemon: poll() failed: %s\n", std::strerror(errno));
            break;
        }
        if (prc == 0) {
            if (idle_ms > 0) {
                auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    Clock::now() - last_activity).count();
                if (elapsed_ms >= idle_ms) break;
            }
            continue;
        }
        if (pfds[1].revents & POLLIN) {
            break;
        }
        if (!(pfds[0].revents & POLLIN)) {
            continue;
        }

        batch.clear();
        int first_fd = ::accept(listen_fd, nullptr, nullptr);
        if (first_fd < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) continue;
            std::fprintf(stderr, "metal-tscc --daemon: accept() failed: %s\n", std::strerror(errno));
            continue;
        }

        last_activity = Clock::now();
        process_client(first_fd, token, batch, shutdown_requested);

        // If we got a valid COMPILE job, non-blockingly drain up to kMaxBatchSize queued clients
        // (with a short <= 1ms coalesce window to catch concurrent micro-bursts!).
        if (!batch.empty() && !shutdown_requested && !g_stop_requested) {
            auto coalesce_end = Clock::now() + std::chrono::milliseconds(1);
            while (batch.size() < kMaxBatchSize && !shutdown_requested && !g_stop_requested) {
                int cfd = ::accept(listen_fd, nullptr, nullptr);
                if (cfd >= 0) {
                    process_client(cfd, token, batch, shutdown_requested);
                    continue;
                }
                if (errno != EAGAIN && errno != EWOULDBLOCK) {
                    break;
                }
                auto now = Clock::now();
                if (now >= coalesce_end) break;

                struct pollfd dpfd[2];
                dpfd[0].fd = listen_fd;          dpfd[0].events = POLLIN; dpfd[0].revents = 0;
                dpfd[1].fd = cleanup.sig_pipe_r; dpfd[1].events = POLLIN; dpfd[1].revents = 0;
                int drc = ::poll(dpfd, 2, 1);
                if (drc <= 0 || (dpfd[1].revents & POLLIN) || !(dpfd[0].revents & POLLIN)) {
                    break;
                }
            }
        }

        if (!batch.empty()) {
            std::vector<CompileJobSpec> jobs;
            jobs.reserve(batch.size());
            for (const auto& p : batch) jobs.push_back(p.job);

            std::vector<CompileJobResult> results;
            StageTimings tm{};
            compiler.compile_batch_partial(jobs, comp_opts, results, &tm);

            size_t ok_cnt = 0;
            for (size_t i = 0; i < batch.size(); ++i) {
                if (i < results.size() && results[i].ok) {
                    send_frame(batch[i].fd, { "OK" });
                    ++ok_cnt;
                } else {
                    std::string reason = (i < results.size() && !results[i].error.empty())
                        ? results[i].error
                        : "fail-closed rejection";
                    send_frame(batch[i].fd, { "FALLBACK", reason });
                }
                ::close(batch[i].fd);
            }
            batch.clear();
            last_activity = Clock::now();

            if (cfg.verbose) {
                double gpu_ms = tm.gpu_sec_scan_gpu + tm.gpu_tbl_scan_gpu + tm.gpu_tbl_mat_gpu + tm.gpu_lex_cg_gpu;
                std::fprintf(stderr,
                    "[metal-tscc-daemon] batch=%zu ok=%zu fallback=%zu wall=%.2fms gpu=%.2fms\n",
                    jobs.size(), ok_cnt, jobs.size() - ok_cnt, tm.total_ms, gpu_ms);
            }
        }
    }

    if (cfg.verbose) {
        std::fprintf(stderr, "[metal-tscc-daemon] shutting down cleanly\n");
    }
    return 0;
}

} // namespace tscc
