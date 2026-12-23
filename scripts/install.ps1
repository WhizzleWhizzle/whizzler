<#
.SYNOPSIS
    Installs Whizzler v2 on Windows (x86_64-pc-windows-msvc).

.DESCRIPTION
    Downloads the release tarball and SHA256SUMS.txt from GitHub Releases,
    verifies the SHA-256 checksum before extracting, installs into
    $env:WHIZZLER_HOME (default: $HOME\.whizzler), installs the matching
    rustup nightly toolchain from manifest.json, and adds $HomeDir\bin to
    the user PATH.

.EXAMPLE
    irm https://github.com/WhizzleWhizzle/whizzler/releases/latest/download/install.ps1 | iex
#>
[CmdletBinding()]
param(
    [string]$Version = $(if ($env:WHIZZLER_VERSION) { $env:WHIZZLER_VERSION } else { "latest" }),
    [string]$HomeDir = $(if ($env:WHIZZLER_HOME) { $env:WHIZZLER_HOME } else { Join-Path $HOME ".whizzler" }),
    [string]$Repo = $(if ($env:WHIZZLER_KIT_REPO) { $env:WHIZZLER_KIT_REPO } else { "WhizzleWhizzle/whizzler" }),
    [switch]$SkipToolchain = ($env:WHIZZLER_SKIP_TOOLCHAIN -eq "1"),
    [switch]$NoModifyPath = ($env:WHIZZLER_NO_MODIFY_PATH -eq "1")
)

$ErrorActionPreference = "Stop"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

function Write-Info([string]$Message) {
    Write-Host "[whizzler install] $Message"
}

function Resolve-Target {
    $arch = $env:PROCESSOR_ARCHITECTURE
    if ($arch -eq "AMD64") {
        return "x86_64-pc-windows-msvc"
    }
    throw "Unsupported Windows architecture '$arch'. Whizzler v2 Windows releases currently support x86_64-pc-windows-msvc."
}

function Resolve-ReleaseTag([string]$Requested, [string]$KitRepo) {
    $headers = @{
        "Accept"     = "application/vnd.github+json"
        "User-Agent" = "whizzler-installer"
    }
    if ($Requested -eq "latest") {
        $resp = Invoke-RestMethod -Uri "https://api.github.com/repos/$KitRepo/releases/latest" -Headers $headers -TimeoutSec 60
        if (-not $resp.tag_name) { throw "Could not resolve latest release tag from $KitRepo." }
        return [string]$resp.tag_name
    }
    if ($Requested -eq "nightly") {
        $resp = Invoke-RestMethod -Uri "https://api.github.com/repos/$KitRepo/releases?per_page=30" -Headers $headers -TimeoutSec 60
        $pre = $resp | Where-Object { $_.prerelease -eq $true -and $_.draft -ne $true } | Select-Object -First 1
        if (-not $pre -or -not $pre.tag_name) { throw "No nightly/prerelease found in $KitRepo." }
        return [string]$pre.tag_name
    }
    return $Requested
}

$target = Resolve-Target
$tag = Resolve-ReleaseTag -Requested $Version -KitRepo $Repo
$archive = "whizzler-$tag-$target.tar.gz"
$baseUrl = "https://github.com/$Repo/releases/download/$tag"

$staging = Join-Path ([System.IO.Path]::GetTempPath()) ("whizzler-install-" + [System.Guid]::NewGuid().ToString("N"))
$unpacked = Join-Path $staging "unpacked"
New-Item -ItemType Directory -Path $unpacked -Force | Out-Null

try {
    $sumsPath = Join-Path $staging "SHA256SUMS.txt"
    $archivePath = Join-Path $staging $archive

    Write-Info "Downloading $archive ($tag) from $Repo..."
    Invoke-WebRequest -Uri "$baseUrl/SHA256SUMS.txt" -OutFile $sumsPath -UseBasicParsing -TimeoutSec 60
    Invoke-WebRequest -Uri "$baseUrl/$archive" -OutFile $archivePath -UseBasicParsing -TimeoutSec 900

    $expected = $null
    foreach ($line in (Get-Content -LiteralPath $sumsPath)) {
        $trimmed = $line.Trim()
        if (-not $trimmed) { continue }
        $parts = $trimmed -split "\s+", 2
        if ($parts.Count -eq 2 -and $parts[1].TrimStart("*") -eq $archive) {
            $expected = $parts[0].ToLowerInvariant()
            break
        }
    }
    if (-not $expected) {
        throw "$archive was not listed in SHA256SUMS.txt."
    }

    $actual = (Get-FileHash -LiteralPath $archivePath -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($actual -ne $expected) {
        throw "SHA-256 mismatch for $archive (expected $expected, got $actual)."
    }
    Write-Info "SHA-256 verified ($actual)."

    $tarExe = Get-Command tar.exe -ErrorAction SilentlyContinue
    if (-not $tarExe) {
        throw "tar.exe was not found on PATH (required to extract $archive)."
    }
    & $tarExe.Source -xzf $archivePath -C $unpacked
    if ($LASTEXITCODE -ne 0) {
        throw "tar.exe failed to extract $archive (exit code $LASTEXITCODE)."
    }

    $stagedWhizzler = Join-Path $unpacked "bin\whizzler.exe"
    if (-not (Test-Path -LiteralPath $stagedWhizzler)) {
        throw "Archive $archive did not contain bin\whizzler.exe."
    }
    & $stagedWhizzler -vV | Out-Null
    if ($LASTEXITCODE -ne 0) {
        throw "Downloaded whizzler.exe failed -vV self-check."
    }

    $binDest = Join-Path $HomeDir "bin"
    $backendDest = Join-Path $HomeDir "backend"
    New-Item -ItemType Directory -Path $binDest, $backendDest -Force | Out-Null

    foreach ($sub in @("bin", "backend")) {
        $srcDir = Join-Path $unpacked $sub
        if (-not (Test-Path -LiteralPath $srcDir)) { continue }
        Get-ChildItem -LiteralPath $srcDir -File | ForEach-Object {
            $destFile = Join-Path (Join-Path $HomeDir $sub) $_.Name
            Copy-Item -LiteralPath $_.FullName -Destination $destFile -Force
        }
    }

    foreach ($doc in @("manifest.json", "LICENSE")) {
        $docSrc = Join-Path $unpacked $doc
        if (Test-Path -LiteralPath $docSrc) {
            Copy-Item -LiteralPath $docSrc -Destination (Join-Path $HomeDir $doc) -Force
        }
    }
    $manifestDest = Join-Path $HomeDir "manifest.json"

    if (-not $SkipToolchain -and (Test-Path -LiteralPath $manifestDest)) {
        $rustup = Get-Command rustup.exe -ErrorAction SilentlyContinue
        if ($rustup) {
            $manifest = Get-Content -LiteralPath $manifestDest -Raw | ConvertFrom-Json
            $tc = $manifest.rustc_toolchain
            if ($tc) {
                Write-Info "Ensuring Rust toolchain $tc is installed..."
                & $rustup.Source toolchain install $tc --profile minimal --no-self-update -c rustc-dev -c rust-src -c llvm-tools
                if ($LASTEXITCODE -ne 0) {
                    throw "rustup failed to install $tc (exit code $LASTEXITCODE)."
                }
            }
        }
    }

    if (-not $NoModifyPath) {
        $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
        $entries = @()
        if ($userPath) { $entries = $userPath.Split(";") | Where-Object { $_ -ne "" } }
        if (-not ($entries | Where-Object { $_.TrimEnd("\") -ieq $binDest.TrimEnd("\") })) {
            $newPath = if ($userPath) { "$binDest;$userPath" } else { $binDest }
            [Environment]::SetEnvironmentVariable("Path", $newPath, "User")
            Write-Info "Added $binDest to your user PATH (open a new terminal to pick it up)."
        }
    }

    Write-Info "Installed Whizzler $tag to $HomeDir."
    & (Join-Path $binDest "whizzler.exe") -vV
}
finally {
    if (Test-Path -LiteralPath $staging) {
        Remove-Item -LiteralPath $staging -Recurse -Force -ErrorAction SilentlyContinue
    }
}
