#!/usr/bin/env python3
"""Deterministic release archive packager & SHA256SUMS generator for Whizzler v2.

Matches the exact contract consumed by `whizzler kit upgrade` and `whizzler -vV`:
  - Archive filename: `whizzler-<tag>-<target>.tar.gz`
  - Layout inside archive:
      bin/whizzler[.exe]
      bin/whizzlerd-v2[.exe]
      backend/<plugin_dylib>
      backend/<plugin_stem>.rustc-version
      manifest.json
      LICENSE
  - Checksums file: `SHA256SUMS.txt` (`<64-char-hex>  <filename>`)

Usage:
  python3 scripts/package_release.py package \
      --tag v2.0.0 --target x86_64-unknown-linux-gnu --channel stable \
      --sha <git-sha> --toolchain nightly-2026-11-13 \
      --whizzler target/release/whizzler \
      --whizzlerd v2/crates/wz-mir/target/release/whizzlerd-v2 \
      --plugin v2/crates/wz-mir/target/release/librustc_codegen_whizzler_v2.so \
      --rustc-vv-file rustc-vv.txt --out-dir dist

  python3 scripts/package_release.py checksums --dir dist
  python3 scripts/package_release.py --self-test
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import io
import json
import os
import pathlib
import sys
import tarfile
import tempfile
import urllib.error
import urllib.parse
import urllib.request

KNOWN_TARGETS = {
    "x86_64-unknown-linux-gnu": ("whizzler", "whizzlerd-v2", "librustc_codegen_whizzler_v2.so"),
    "aarch64-unknown-linux-gnu": ("whizzler", "whizzlerd-v2", "librustc_codegen_whizzler_v2.so"),
    "aarch64-apple-darwin": ("whizzler", "whizzlerd-v2", "librustc_codegen_whizzler_v2.dylib"),
    "x86_64-apple-darwin": ("whizzler", "whizzlerd-v2", "librustc_codegen_whizzler_v2.dylib"),
    "x86_64-pc-windows-msvc": ("whizzler.exe", "whizzlerd-v2.exe", "rustc_codegen_whizzler_v2.dll"),
}


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def vv_marker_name(plugin_name: str) -> str:
    """Matches `Path::with_extension("rustc-version")` in plugin_file.rs."""
    stem = pathlib.PurePosixPath(plugin_name).stem
    return f"{stem}.rustc-version"


def build_manifest(
    *,
    tag: str,
    git_sha: str,
    channel: str,
    target: str,
    toolchain: str,
    epoch: int,
) -> bytes:
    built_at = datetime.datetime.fromtimestamp(epoch, tz=datetime.timezone.utc).strftime("%Y-%m-%d")
    payload = {
        "version": tag,
        "git_sha": git_sha,
        "channel": channel,
        "target": target,
        "built_at": built_at,
        "rustc_toolchain": toolchain,
        "rustc_toolchains": [toolchain],
    }
    return (json.dumps(payload, indent=2) + "\n").encode("utf-8")


def build_vv_marker(rustc_vv: str, toolchain: str) -> bytes:
    body = rustc_vv.rstrip("\r\n")
    return f"{body}\ntoolchain: {toolchain}\n".encode("utf-8")


def add_bytes(tf: tarfile.TarFile, arcname: str, data: bytes, mode: int, mtime: int) -> None:
    info = tarfile.TarInfo(name=arcname)
    info.size = len(data)
    info.mode = mode
    info.mtime = mtime
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    tf.addfile(info, io.BytesIO(data))


def package_release(args: argparse.Namespace) -> pathlib.Path:
    if args.target not in KNOWN_TARGETS:
        raise SystemExit(f"error: unsupported target `{args.target}`; expected one of {sorted(KNOWN_TARGETS)}")

    whizzler_leaf, daemon_leaf, plugin_leaf = KNOWN_TARGETS[args.target]
    whizzler_path = pathlib.Path(args.whizzler)
    daemon_path = pathlib.Path(args.whizzlerd)
    plugin_path = pathlib.Path(args.plugin)
    for label, p in [("whizzler", whizzler_path), ("whizzlerd", daemon_path), ("plugin", plugin_path)]:
        if not p.is_file():
            raise SystemExit(f"error: missing {label} artifact: {p}")

    if args.rustc_vv_file:
        rustc_vv = pathlib.Path(args.rustc_vv_file).read_text(encoding="utf-8")
    elif args.rustc_vv:
        rustc_vv = args.rustc_vv
    else:
        raise SystemExit("error: provide --rustc-vv or --rustc-vv-file")

    epoch = int(args.source_date_epoch or os.environ.get("SOURCE_DATE_EPOCH") or 0)
    if epoch <= 0:
        epoch = int(datetime.datetime.now(tz=datetime.timezone.utc).timestamp())

    manifest_bytes = build_manifest(
        tag=args.tag,
        git_sha=args.sha,
        channel=args.channel,
        target=args.target,
        toolchain=args.toolchain,
        epoch=epoch,
    )
    marker_bytes = build_vv_marker(rustc_vv, args.toolchain)

    entries: list[tuple[str, bytes, int]] = [
        (f"backend/{plugin_leaf}", plugin_path.read_bytes(), 0o755),
        (f"backend/{vv_marker_name(plugin_leaf)}", marker_bytes, 0o644),
        (f"bin/{whizzler_leaf}", whizzler_path.read_bytes(), 0o755),
        (f"bin/{daemon_leaf}", daemon_path.read_bytes(), 0o755),
        ("manifest.json", manifest_bytes, 0o644),
    ]
    if getattr(args, "whizzler_cc", None):
        cc_path = pathlib.Path(args.whizzler_cc)
        if not cc_path.is_file():
            raise SystemExit(f"error: missing whizzler-cc artifact: {cc_path}")
        cc_leaf = "whizzler-cc.exe" if whizzler_leaf.endswith(".exe") else "whizzler-cc"
        entries.append((f"bin/{cc_leaf}", cc_path.read_bytes(), 0o755))

    repo_root = pathlib.Path(args.repo_root) if args.repo_root else pathlib.Path(__file__).resolve().parent.parent
    license_path = repo_root / "LICENSE"
    if not license_path.is_file():
        raise SystemExit(f"error: missing required license file: {license_path}")
    entries.append(("LICENSE", license_path.read_bytes(), 0o644))

    entries.sort(key=lambda item: item[0])

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    archive_name = f"whizzler-{args.tag}-{args.target}.tar.gz"
    archive_path = out_dir / archive_name

    # Deterministic gzip header (mtime=0, empty filename) wrapping deterministic tar entries.
    with archive_path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tf:
                for arcname, data, mode in entries:
                    add_bytes(tf, arcname, data, mode, epoch)

    digest = sha256_file(archive_path)
    print(f"Packaged {archive_path} ({archive_path.stat().st_size} bytes, sha256={digest})")
    return archive_path


def write_checksums(directory: pathlib.Path) -> pathlib.Path:
    archives = sorted(p for p in directory.iterdir() if p.is_file() and p.name.endswith(".tar.gz"))
    if not archives:
        raise SystemExit(f"error: no .tar.gz archives found in {directory}")
    lines = [f"{sha256_file(p)}  {p.name}\n" for p in archives]
    sums_path = directory / "SHA256SUMS.txt"
    sums_path.write_text("".join(lines), encoding="utf-8", newline="\n")
    print(f"Wrote {sums_path} ({len(archives)} archives)")
    return sums_path


def verify_checksums(directory: pathlib.Path) -> None:
    sums_path = directory / "SHA256SUMS.txt"
    if not sums_path.is_file():
        raise SystemExit(f"error: missing {sums_path}")
    count = 0
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise SystemExit(f"error: malformed checksum line: {line!r}")
        expected, name = parts[0].lower(), parts[1].lstrip("*").strip()
        target = directory / name
        if not target.is_file():
            raise SystemExit(f"error: checksum file missing: {target}")
        actual = sha256_file(target)
        if actual != expected:
            raise SystemExit(f"error: sha256 mismatch for {name}: expected {expected}, got {actual}")
        count += 1
    if count == 0:
        raise SystemExit(f"error: {sums_path} had no entries")
    print(f"Verified {count} archive checksum(s) in {sums_path}")


def run_self_test() -> None:
    with tempfile.TemporaryDirectory(prefix="wz-pkg-selftest-") as td:
        root = pathlib.Path(td)
        fake_bin = root / "whizzler"
        fake_cc = root / "whizzler-cc"
        fake_daemon = root / "whizzlerd-v2"
        fake_plugin = root / "librustc_codegen_whizzler_v2.so"
        fake_license = root / "LICENSE"
        fake_bin.write_bytes(b"ELF-whizzler")
        fake_cc.write_bytes(b"ELF-whizzler-cc")
        fake_daemon.write_bytes(b"ELF-whizzlerd")
        fake_plugin.write_bytes(b"ELF-plugin")
        fake_license.write_bytes(b"Apache License 2.0\n")
        out1 = root / "out1"
        out2 = root / "out2"
        out_cc = root / "out_cc"
        expected_epoch = 1797600000

        def make_ns(out_dir: pathlib.Path, repo_root: pathlib.Path, whizzler_cc: str | None = None) -> argparse.Namespace:
            return argparse.Namespace(
                tag="v2.0.0",
                target="x86_64-unknown-linux-gnu",
                channel="stable",
                sha="0123456789abcdef0123456789abcdef01234567",
                toolchain="nightly-2026-11-13",
                whizzler=str(fake_bin),
                whizzler_cc=whizzler_cc,
                whizzlerd=str(fake_daemon),
                plugin=str(fake_plugin),
                rustc_vv="rustc 1.102.0-nightly (8eb778d04 2026-11-12)\nhost: x86_64-unknown-linux-gnu",
                rustc_vv_file=None,
                source_date_epoch=str(expected_epoch),
                out_dir=str(out_dir),
                repo_root=str(repo_root),
            )

        for out in (out1, out2):
            package_release(make_ns(out, root))
        package_release(make_ns(out_cc, root, str(fake_cc)))
        with tarfile.open(out_cc / "whizzler-v2.0.0-x86_64-unknown-linux-gnu.tar.gz", "r:gz") as tf:
            assert "bin/whizzler-cc" in tf.getnames(), f"missing bin/whizzler-cc in {tf.getnames()}"
            assert tf.getmember("bin/whizzler-cc").mode == 0o755

        a1 = out1 / "whizzler-v2.0.0-x86_64-unknown-linux-gnu.tar.gz"
        a2 = out2 / "whizzler-v2.0.0-x86_64-unknown-linux-gnu.tar.gz"
        assert a1.read_bytes() == a2.read_bytes(), "packaging must be byte-for-byte deterministic"

        with tarfile.open(a1, "r:gz") as tf:
            names = tf.getnames()
            assert names == [
                "LICENSE",
                "backend/librustc_codegen_whizzler_v2.rustc-version",
                "backend/librustc_codegen_whizzler_v2.so",
                "bin/whizzler",
                "bin/whizzlerd-v2",
                "manifest.json",
            ], f"unexpected archive members: {names}"
            info = tf.getmember("LICENSE")
            assert info.mode == 0o644, f"expected mode 0o644 for LICENSE, got {oct(info.mode)}"
            assert info.mtime == expected_epoch, f"expected mtime {expected_epoch} for LICENSE, got {info.mtime}"
            assert info.uid == 0 and info.gid == 0, "expected uid/gid 0 for LICENSE"
            assert tf.extractfile("LICENSE").read() == fake_license.read_bytes(), "content mismatch for LICENSE"
            manifest = json.loads(tf.extractfile("manifest.json").read().decode("utf-8"))
            assert manifest["version"] == "v2.0.0"
            assert manifest["channel"] == "stable"
            assert manifest["rustc_toolchains"] == ["nightly-2026-11-13"]
            marker = tf.extractfile("backend/librustc_codegen_whizzler_v2.rustc-version").read().decode("utf-8")
            assert marker.endswith("toolchain: nightly-2026-11-13\n")

        # Missing LICENSE must fail loudly instead of silently omitting it.
        neg_repo = root / "missing-LICENSE"
        neg_out = root / "out-missing-LICENSE"
        neg_repo.mkdir()
        try:
            package_release(make_ns(neg_out, neg_repo))
        except SystemExit as exc:
            assert "LICENSE" in str(exc), f"error should name LICENSE, got: {exc}"
            assert not neg_out.exists(), "should not create output dir when LICENSE is missing"
        else:
            raise AssertionError("expected SystemExit when LICENSE is missing")

        write_checksums(out1)
        verify_checksums(out1)

        # Also check Windows naming convention.
        assert vv_marker_name("rustc_codegen_whizzler_v2.dll") == "rustc_codegen_whizzler_v2.rustc-version"
        assert vv_marker_name("librustc_codegen_whizzler_v2.dylib") == "librustc_codegen_whizzler_v2.rustc-version"

    print("package_release.py self-test PASSED")


def _gh_token() -> str:
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or ""
    if not token:
        raise SystemExit("error: GITHUB_TOKEN or GH_TOKEN must be set for GitHub Release operations")
    return token


def _gh_repo(explicit: str | None) -> str:
    repo = explicit or os.environ.get("GITHUB_REPOSITORY") or ""
    if not repo or "/" not in repo:
        raise SystemExit("error: provide --repo owner/name or set GITHUB_REPOSITORY")
    return repo


class _StripAuthOnRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is not None:
            new_req.headers.pop("Authorization", None)
            new_req.unredirected_hdrs.pop("Authorization", None)
        return new_req


def _gh_api_json(
    method: str,
    url: str,
    token: str,
    payload: dict | None = None,
) -> dict | list | None:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "whizzler-release-packager",
    }
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw = resp.read()
            if not raw:
                return None
            return json.loads(raw.decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(f"error: GitHub API {method} {url} failed ({exc.code}): {body}") from exc


def _gh_upload_asset(repo: str, release_id: int, file_path: pathlib.Path, token: str) -> None:
    if not file_path.is_file():
        raise SystemExit(f"error: missing release asset to upload: {file_path}")
    assets = _gh_api_json(
        "GET",
        f"https://api.github.com/repos/{repo}/releases/{release_id}/assets?per_page=100",
        token,
    )
    for asset in assets or []:
        if asset.get("name") == file_path.name:
            _gh_api_json(
                "DELETE",
                f"https://api.github.com/repos/{repo}/releases/assets/{asset['id']}",
                token,
            )

    data = file_path.read_bytes()
    ctype = "application/gzip" if file_path.name.endswith(".tar.gz") else "text/plain; charset=utf-8"
    qname = urllib.parse.quote(file_path.name, safe="")
    upload_url = f"https://uploads.github.com/repos/{repo}/releases/{release_id}/assets?name={qname}"
    req = urllib.request.Request(
        upload_url,
        data=data,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "whizzler-release-packager",
            "Content-Type": ctype,
            "Content-Length": str(len(data)),
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            resp.read()
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise SystemExit(f"error: asset upload {file_path.name} failed ({exc.code}): {body}") from exc
    print(f"Uploaded {file_path.name} ({len(data)} bytes) to release {release_id}")


def gh_prepare_release(args: argparse.Namespace) -> None:
    token = _gh_token()
    repo = _gh_repo(args.repo)
    releases = _gh_api_json(
        "GET",
        f"https://api.github.com/repos/{repo}/releases?per_page=100",
        token,
    )
    existing = next((r for r in (releases or []) if r.get("tag_name") == args.tag), None)
    payload: dict[str, object] = {
        "tag_name": args.tag,
        "name": args.name,
        "prerelease": bool(args.prerelease),
    }
    if args.sha:
        payload["target_commitish"] = args.sha
    if existing is not None:
        release_id = int(existing["id"])
        _gh_api_json(
            "PATCH",
            f"https://api.github.com/repos/{repo}/releases/{release_id}",
            token,
            payload,
        )
    else:
        payload["draft"] = True
        created = _gh_api_json(
            "POST",
            f"https://api.github.com/repos/{repo}/releases",
            token,
            payload,
        )
        release_id = int(created["id"])
    if args.out_id_file:
        pathlib.Path(args.out_id_file).write_text(f"{release_id}\n", encoding="utf-8")
    print(release_id)


def gh_upload_files(args: argparse.Namespace) -> None:
    token = _gh_token()
    repo = _gh_repo(args.repo)
    for file_str in args.files:
        _gh_upload_asset(repo, int(args.release_id), pathlib.Path(file_str), token)


def gh_finalize_release(args: argparse.Namespace) -> None:
    token = _gh_token()
    repo = _gh_repo(args.repo)
    release_id = int(args.release_id)
    out_dir = pathlib.Path(args.dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    assets = _gh_api_json(
        "GET",
        f"https://api.github.com/repos/{repo}/releases/{release_id}/assets?per_page=100",
        token,
    )
    opener = urllib.request.build_opener(_StripAuthOnRedirect)
    downloaded = 0
    for asset in assets or []:
        name = str(asset.get("name", ""))
        if not name.endswith(".tar.gz"):
            continue
        asset_url = f"https://api.github.com/repos/{repo}/releases/assets/{asset['id']}"
        req = urllib.request.Request(
            asset_url,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/octet-stream",
                "X-GitHub-Api-Version": "2022-11-28",
                "User-Agent": "whizzler-release-packager",
            },
            method="GET",
        )
        with opener.open(req, timeout=600) as resp:
            data = resp.read()
        dest = out_dir / name
        dest.write_bytes(data)
        print(f"Downloaded {name} ({len(data)} bytes) from release {release_id}")
        downloaded += 1

    if downloaded == 0:
        raise SystemExit(f"error: no .tar.gz assets found on release {release_id}")

    sums_path = write_checksums(out_dir)
    verify_checksums(out_dir)

    _gh_upload_asset(repo, release_id, sums_path, token)
    for extra in args.extra_file or []:
        _gh_upload_asset(repo, release_id, pathlib.Path(extra), token)

    if args.publish:
        patch: dict[str, object] = {
            "draft": False,
            "prerelease": bool(args.prerelease),
            "make_latest": "false" if args.prerelease else "true",
        }
        if args.tag:
            try:
                notes = _gh_api_json(
                    "POST",
                    f"https://api.github.com/repos/{repo}/releases/generate-notes",
                    token,
                    {"tag_name": args.tag},
                )
                if isinstance(notes, dict) and notes.get("body"):
                    patch["body"] = notes["body"]
            except SystemExit:
                pass
        _gh_api_json(
            "PATCH",
            f"https://api.github.com/repos/{repo}/releases/{release_id}",
            token,
            patch,
        )
        print(f"Published GitHub Release {release_id} ({args.tag or ''})")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Package Whizzler v2 release archives")
    parser.add_argument("--self-test", action="store_true", help="Run built-in self-tests")
    sub = parser.add_subparsers(dest="cmd")

    pkg = sub.add_parser("package", help="Build a single target release tarball")
    pkg.add_argument("--tag", required=True)
    pkg.add_argument("--target", required=True)
    pkg.add_argument("--channel", required=True, choices=["stable", "nightly"])
    pkg.add_argument("--sha", required=True)
    pkg.add_argument("--toolchain", required=True)
    pkg.add_argument("--whizzler", required=True)
    pkg.add_argument("--whizzler-cc")
    pkg.add_argument("--whizzlerd", required=True)
    pkg.add_argument("--plugin", required=True)
    pkg.add_argument("--rustc-vv")
    pkg.add_argument("--rustc-vv-file")
    pkg.add_argument("--source-date-epoch")
    pkg.add_argument("--out-dir", required=True)
    pkg.add_argument("--repo-root")

    cs = sub.add_parser("checksums", help="Generate and verify SHA256SUMS.txt")
    cs.add_argument("--dir", required=True)
    cs.add_argument("--verify-only", action="store_true")

    gp = sub.add_parser("gh-prepare", help="Create or update draft GitHub Release and print its id")
    gp.add_argument("--repo")
    gp.add_argument("--tag", required=True)
    gp.add_argument("--name", required=True)
    gp.add_argument("--sha")
    gp.add_argument("--prerelease", action="store_true")
    gp.add_argument("--out-id-file")

    gu = sub.add_parser("gh-upload", help="Upload one or more files directly to a GitHub Release")
    gu.add_argument("--repo")
    gu.add_argument("--release-id", required=True)
    gu.add_argument("files", nargs="+")

    gf = sub.add_parser("gh-finalize", help="Download tarballs from release, write SHA256SUMS, upload scripts, and publish")
    gf.add_argument("--repo")
    gf.add_argument("--release-id", required=True)
    gf.add_argument("--dir", required=True)
    gf.add_argument("--tag")
    gf.add_argument("--prerelease", action="store_true")
    gf.add_argument("--publish", action="store_true")
    gf.add_argument("--extra-file", action="append", default=[])

    args = parser.parse_args(argv)
    if args.self_test:
        run_self_test()
        return 0
    if args.cmd == "package":
        package_release(args)
        return 0
    if args.cmd == "checksums":
        directory = pathlib.Path(args.dir)
        if not args.verify_only:
            write_checksums(directory)
        verify_checksums(directory)
        return 0
    if args.cmd == "gh-prepare":
        gh_prepare_release(args)
        return 0
    if args.cmd == "gh-upload":
        gh_upload_files(args)
        return 0
    if args.cmd == "gh-finalize":
        gh_finalize_release(args)
        return 0
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
