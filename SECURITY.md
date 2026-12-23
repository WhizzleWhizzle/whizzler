# Reporting a security vulnerability

[Report a vulnerability privately on GitHub](https://github.com/WhizzleWhizzle/whizzler/security/advisories/new).
Sign in to GitHub to submit the report. If you are unsure whether a bug has a
security impact, use the private form first. Keep sensitive details out of
public issues, pull requests and CI logs.

Use this channel for problems such as a build accepting a tampered artifact,
a local user gaining access to another user's build data, or a compiler error
that causes a security check in the compiled program to fail.

## What to include

- The Whizzler version or commit, operating system, CPU architecture, Rust
  toolchain and target triple.
- What an attacker would need to control and who or what could be affected.
- A minimal example with synthetic data, the commands you ran and the
  difference between the expected and observed behavior.
- Any relevant settings, such as use of a shared store, mirror or custom
  backend. Redact credentials, private URLs and identifying paths.

Please leave out raw build caches, environment dumps and proprietary code.
Use the private report thread to share follow-up details and coordinate
disclosure with the maintainers.

See [Security and integrity](docs/security-and-integrity.md) for how Whizzler
checks build artifacts and backend plugins. For ordinary bugs, see
[Contributing](CONTRIBUTING.md).
