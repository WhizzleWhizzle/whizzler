#pragma once

#include <string>

namespace tscc {

struct DaemonConfig {
    std::string socket_path;
    std::string cache_dir; // empty => defaults to dirname(socket_path)
    std::string exe_dir;
    int         idle_secs = 300;
    bool        verbose   = false;
};

// Run resident Unix-domain socket daemon until SHUTDOWN, idle timeout, or SIGINT/SIGTERM.
// Returns 0 on clean exit, non-zero on startup/bind failure.
int run_daemon(const DaemonConfig& cfg);

} // namespace tscc
