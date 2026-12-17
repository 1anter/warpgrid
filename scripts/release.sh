#!/usr/bin/env bash
# Standardized WarpGrid release builder and publisher.
#
# Builds:
#   - darwin-arm64 (local macOS Metal host)
#   - linux-aarch64-sm121a-cuda13.0 (remote DGX Spark, R580+ / CUDA 13.0-13.4 compatible)
#   - linux-aarch64-sm121a-cuda13.5 (remote DGX Spark, R620+ / CUDA 13.5+ optimized)
#   - Optional linux-x86_64 builds when --x86-host is provided
#   - Verified SHA256SUMS manifest
#
# By default runs in STAGING mode (builds & packages into dist/<tag>/ without tagging or pushing).
# Pass --publish to create the annotated git tag, push it, and publish the GitHub Release.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

TAG=""
TITLE=""
NOTES_FILE=""
SPARK_HOST="${WARPGRID_SPARK_HOST:-danp@10.1.1.59}"
X86_HOST="${WARPGRID_X86_HOST:-}"
X86_ARCH="${WARPGRID_X86_ARCH:-sm_120a}"
CUDA_VERSIONS=("13.0" "13.5")
GH_REPO="${WARPGRID_GH_REPO:-cglab-public/warpgrid}"
GIT_REMOTE="${WARPGRID_GIT_REMOTE:-origin}"
SKIP_MAC=0
SKIP_SPARK=0
SKIP_TESTS=0
DOGFOOD_URL="${WARPGRID_DOGFOOD_URL:-}"
DOGFOOD_MULTI_DEV="${WARPGRID_DOGFOOD_MULTI_DEV:-}"
DOGFOOD_SKIP_VISION="${WARPGRID_DOGFOOD_SKIP_VISION:-0}"
SKIP_DOGFOOD=0
ALLOW_DIRTY=0
PUBLISH=0
DRAFT=0

usage() {
  cat <<'EOF'
Usage: scripts/release.sh <tag> [options]

Arguments:
  <tag>                     Release tag (semver, e.g. v0.8.0 or v0.8.0-rc.1)

Options:
  --title <str>             Release title (default: "WarpGrid <tag>")
  --notes-file <path>       Markdown release notes file (default: GitHub --generate-notes)
  --spark-host <user@host>  DGX Spark build host for linux-aarch64-sm121a (default: danp@10.1.1.59)
  --x86-host <user@host>    Optional Linux x86_64 CUDA build host
  --x86-arch <sm_XX>        CUDA arch for --x86-host (default: sm_120a)
  --cuda-versions <csv>     Comma-separated CUDA toolkits to build (default: 13.0,13.5)
  --repo <owner/name>       GitHub repo for gh release (default: cglab-public/warpgrid)
  --remote <name>           Git remote for tag push (default: origin)
  --skip-mac                Skip local darwin-arm64 build
  --skip-spark              Skip remote DGX Spark linux-aarch64 builds
  --skip-tests              Skip unit test suites (not recommended for production releases)
  --dogfood-url <url>       OpenAI /v1 URL to run scripts/dogfood_gate.py against (required for --publish)
  --dogfood-multi-dev <csv> Optional jittered multi-dev phases for larger boxes (e.g. "2,4,8")
  --dogfood-skip-vision     Skip vision tests in scripts/e2e_hardening_suite.py (for text-only endpoints)
  --skip-dogfood            Skip the multi-turn agentic dogfood gate (staging only unless explicitly forced)
  --allow-dirty             Allow uncommitted changes (staging only; blocked with --publish)
  --draft                   Create GitHub release as a draft (implies --publish)
  --publish                 Tag HEAD, push tag, and create GitHub Release
  -h, --help                Show this help message

Examples:
  # Stage and verify all binaries + SHA256SUMS locally (no tag/push):
  scripts/release.sh v0.8.0

  # Stage with release notes and publish as a draft GitHub Release:
  scripts/release.sh v0.8.0 --title "v0.8.0 — DeepSeek-V4.1 & CUDA 13.5" --notes-file RELEASE_NOTES.md --draft

  # Full production release:
  scripts/release.sh v0.8.0 --title "v0.8.0 — DeepSeek-V4.1 & CUDA 13.5" --notes-file RELEASE_NOTES.md --publish
EOF
}

die() {
  printf 'ERROR: %s\n' "$*" >&2
  exit 1
}

log() {
  printf '\n[%s] %s\n' "$(date '+%H:%M:%S')" "$*"
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --title)
      [[ $# -ge 2 ]] || die "--title requires an argument"
      TITLE="$2"
      shift 2
      ;;
    --notes-file)
      [[ $# -ge 2 ]] || die "--notes-file requires an argument"
      NOTES_FILE="$2"
      shift 2
      ;;
    --spark-host)
      [[ $# -ge 2 ]] || die "--spark-host requires an argument"
      SPARK_HOST="$2"
      shift 2
      ;;
    --x86-host)
      [[ $# -ge 2 ]] || die "--x86-host requires an argument"
      X86_HOST="$2"
      shift 2
      ;;
    --x86-arch)
      [[ $# -ge 2 ]] || die "--x86-arch requires an argument"
      X86_ARCH="$2"
      shift 2
      ;;
    --cuda-versions)
      [[ $# -ge 2 ]] || die "--cuda-versions requires an argument"
      IFS=',' read -r -a CUDA_VERSIONS <<< "$2"
      shift 2
      ;;
    --repo)
      [[ $# -ge 2 ]] || die "--repo requires an argument"
      GH_REPO="$2"
      shift 2
      ;;
    --remote)
      [[ $# -ge 2 ]] || die "--remote requires an argument"
      GIT_REMOTE="$2"
      shift 2
      ;;
    --skip-mac)
      SKIP_MAC=1
      shift
      ;;
    --skip-spark)
      SKIP_SPARK=1
      shift
      ;;
    --skip-tests)
      SKIP_TESTS=1
      shift
      ;;
    --dogfood-url)
      [[ $# -ge 2 ]] || die "--dogfood-url requires an argument"
      DOGFOOD_URL="$2"
      shift 2
      ;;
    --dogfood-multi-dev)
      [[ $# -ge 2 ]] || die "--dogfood-multi-dev requires an argument"
      DOGFOOD_MULTI_DEV="$2"
      shift 2
      ;;
    --dogfood-skip-vision)
      DOGFOOD_SKIP_VISION=1
      shift
      ;;
    --skip-dogfood)
      SKIP_DOGFOOD=1
      shift
      ;;
    --allow-dirty)
      ALLOW_DIRTY=1
      shift
      ;;
    --draft)
      DRAFT=1
      PUBLISH=1
      shift
      ;;
    --publish)
      PUBLISH=1
      shift
      ;;
    -*)
      die "Unknown option: $1"
      ;;
    *)
      if [[ -z "$TAG" ]]; then
        TAG="$1"
      else
        die "Unexpected positional argument: $1"
      fi
      shift
      ;;
  esac
done

[[ -n "$TAG" ]] || { usage; exit 1; }
[[ "$TAG" =~ ^v[0-9]+\.[0-9]+\.[0-9]+([-.][A-Za-z0-9.]+)?$ ]] || die "Tag '$TAG' must match semver (e.g. v0.8.0 or v0.8.0-rc.1)"
[[ -n "$TITLE" ]] || TITLE="WarpGrid $TAG"

if [[ -n "$NOTES_FILE" && ! -f "$NOTES_FILE" ]]; then
  die "Notes file not found: $NOTES_FILE"
fi

if [[ "$PUBLISH" -eq 1 && "$ALLOW_DIRTY" -eq 1 ]]; then
  die "--allow-dirty cannot be combined with --publish"
fi

if [[ "$PUBLISH" -eq 1 && "$SKIP_DOGFOOD" -eq 0 && -z "$DOGFOOD_URL" ]]; then
  die "--publish requires --dogfood-url <http://host:port/v1> to run scripts/dogfood_gate.py (or pass --skip-dogfood to explicitly waive)"
fi

cd "$REPO_ROOT"

# --- Pre-flight checks ---
log "Pre-flight checks for $TAG (publish=$PUBLISH, draft=$DRAFT)"

if [[ "$ALLOW_DIRTY" -eq 0 ]]; then
  if [[ -n "$(git status --porcelain)" ]]; then
    die "Working tree is dirty. Commit/stash changes or pass --allow-dirty for staging."
  fi
fi

if [[ "$PUBLISH" -eq 1 ]]; then
  command -v gh >/dev/null 2>&1 || die "gh CLI is required for --publish"
  gh auth status >/dev/null 2>&1 || die "gh CLI is not authenticated (run 'gh auth login')"
  if git rev-parse "$TAG" >/dev/null 2>&1; then
    die "Git tag '$TAG' already exists locally"
  fi
  if git ls-remote --tags "$GIT_REMOTE" "refs/tags/$TAG" | grep -q .; then
    die "Git tag '$TAG' already exists on remote '$GIT_REMOTE'"
  fi
fi

DIST_DIR="$REPO_ROOT/dist/$TAG"
rm -rf "$DIST_DIR"
mkdir -p "$DIST_DIR"

SRC_TARBALL="$DIST_DIR/.source-$TAG.tar.gz"
cleanup() {
  rm -f "$SRC_TARBALL"
}
trap cleanup EXIT

# Archive HEAD for reproducible remote builds (avoids shipping untracked/local junk).
git archive --format=tar.gz -o "$SRC_TARBALL" HEAD

package_tarball() {
  local bin_path="$1"
  local out_tar="$2"
  local stage_dir
  stage_dir="$(mktemp -d)"
  cp "$bin_path" "$stage_dir/warpgrid"
  chmod +x "$stage_dir/warpgrid"
  [[ -f "$REPO_ROOT/LICENSE" ]] && cp "$REPO_ROOT/LICENSE" "$stage_dir/LICENSE"
  [[ -f "$REPO_ROOT/README.md" ]] && cp "$REPO_ROOT/README.md" "$stage_dir/README.md"
  tar -C "$stage_dir" -czf "$out_tar" .
  rm -rf "$stage_dir"
}

# --- Step 1: macOS darwin-arm64 ---
if [[ "$SKIP_MAC" -eq 0 ]]; then
  [[ "$(uname -s)" == "Darwin" ]] || die "Local build requires macOS (or pass --skip-mac)"
  log "Building darwin-arm64 (Metal) for $TAG..."
  make clean
  make -j"$(sysctl -n hw.ncpu)" WARPGRID_VERSION="$TAG"
  if [[ "$SKIP_TESTS" -eq 0 ]]; then
    log "Running macOS host + Metal unit tests..."
    make test WARPGRID_VERSION="$TAG"
  fi
  ./warpgrid --help >/dev/null 2>&1 || true
  package_tarball "$REPO_ROOT/warpgrid" "$DIST_DIR/warpgrid-$TAG-darwin-arm64.tar.gz"
  log "Packaged: dist/$TAG/warpgrid-$TAG-darwin-arm64.tar.gz"
fi

# --- Helper for remote Linux CUDA dual-version builds ---
build_remote_cuda() {
  local host="$1"
  local arch_label="$2"
  local cuda_arch_flag="$3"
  local remote_dir="/tmp/warpgrid-release-$TAG-$$"

  log "Syncing clean source archive to $host:$remote_dir..."
  ssh -o BatchMode=yes "$host" "rm -rf '$remote_dir' && mkdir -p '$remote_dir'"
  scp -q "$SRC_TARBALL" "$host:$remote_dir/src.tar.gz"
  ssh -o BatchMode=yes "$host" "tar -xzf '$remote_dir/src.tar.gz' -C '$remote_dir' && rm -f '$remote_dir/src.tar.gz'"

  local last_ver="${CUDA_VERSIONS[${#CUDA_VERSIONS[@]}-1]}"
  for ver in "${CUDA_VERSIONS[@]}"; do
    local nvcc_bin="/usr/local/cuda-$ver/bin/nvcc"
    log "Building $arch_label with CUDA $ver on $host..."
    ssh -o BatchMode=yes "$host" "
      set -euo pipefail
      [[ -x '$nvcc_bin' ]] || { echo 'ERROR: missing $nvcc_bin on $host' >&2; exit 1; }
      cd '$remote_dir'
      make clean
      NVCC='$nvcc_bin' CUDA_ARCH='$cuda_arch_flag' WARPGRID_VERSION='$TAG' make -j\$(nproc)
      if [[ '$SKIP_TESTS' -eq 0 && '$ver' == '$last_ver' ]]; then
        echo 'Running CUDA unit tests with CUDA $ver...'
        NVCC='$nvcc_bin' CUDA_ARCH='$cuda_arch_flag' WARPGRID_VERSION='$TAG' make test
      fi
      mkdir -p '$remote_dir/pkg-$ver'
      cp warpgrid '$remote_dir/pkg-$ver/warpgrid'
      [[ -f LICENSE ]] && cp LICENSE '$remote_dir/pkg-$ver/LICENSE' || true
      [[ -f README.md ]] && cp README.md '$remote_dir/pkg-$ver/README.md' || true
      tar -C '$remote_dir/pkg-$ver' -czf '$remote_dir/warpgrid-$TAG-$arch_label-cuda$ver.tar.gz' .
    "
    scp -q "$host:$remote_dir/warpgrid-$TAG-$arch_label-cuda$ver.tar.gz" \
      "$DIST_DIR/warpgrid-$TAG-$arch_label-cuda$ver.tar.gz"
    log "Packaged: dist/$TAG/warpgrid-$TAG-$arch_label-cuda$ver.tar.gz"
  done

  ssh -o BatchMode=yes "$host" "rm -rf '$remote_dir'" || true
}

# --- Step 2: DGX Spark linux-aarch64-sm121a (CUDA 13.0 + 13.5) ---
if [[ "$SKIP_SPARK" -eq 0 ]]; then
  build_remote_cuda "$SPARK_HOST" "linux-aarch64-sm121a" "sm_121a"
fi

# --- Step 3: Optional Linux x86_64 CUDA build ---
if [[ -n "$X86_HOST" ]]; then
  build_remote_cuda "$X86_HOST" "linux-x86_64-$X86_ARCH" "$X86_ARCH"
fi

# --- Step 4: Checksums ---
log "Generating and verifying SHA256SUMS..."
shopt -s nullglob
tarballs=("$DIST_DIR"/*.tar.gz)
shopt -u nullglob
[[ ${#tarballs[@]} -gt 0 ]] || die "No release tarballs were produced in $DIST_DIR"

(
  cd "$DIST_DIR"
  shasum -a 256 ./*.tar.gz | sed 's| \./| |' > SHA256SUMS
  shasum -a 256 -c SHA256SUMS
)

log "Staged release artifacts in dist/$TAG/:"
ls -lh "$DIST_DIR"

# --- Step 4b: Automated Multi-Turn Agentic Dogfood Gate ---
if [[ "$SKIP_DOGFOOD" -eq 0 && -n "$DOGFOOD_URL" ]]; then
  log "Running multi-turn agentic dogfood gate against $DOGFOOD_URL..."
  DOGFOOD_ARGS=(--url "$DOGFOOD_URL")
  if [[ -n "$DOGFOOD_MULTI_DEV" ]]; then
    DOGFOOD_ARGS+=(--multi-dev "$DOGFOOD_MULTI_DEV")
  fi
  python3 "$SCRIPT_DIR/dogfood_gate.py" "${DOGFOOD_ARGS[@]}"
  log "Running 6-suite E2E inference hardening suite against $DOGFOOD_URL..."
  HARDENING_ARGS=(--base-url "$DOGFOOD_URL" --json-out "$DIST_DIR/e2e-hardening-$TAG.json")
  if [[ "$DOGFOOD_SKIP_VISION" -eq 1 ]]; then
    HARDENING_ARGS+=(--skip-vision)
  fi
  python3 "$SCRIPT_DIR/e2e_hardening_suite.py" "${HARDENING_ARGS[@]}"
fi

# --- Step 5: Tag & Publish (only if --publish) ---
if [[ "$PUBLISH" -eq 0 ]]; then
  cat <<EOF

Staging complete! No git tag or GitHub release was created.
To publish this exact release after inspecting dist/$TAG/:
  git tag -a "$TAG" -m "$TITLE"
  git push "$GIT_REMOTE" "$TAG"
  gh release create "$TAG" "$DIST_DIR"/*.tar.gz "$DIST_DIR/SHA256SUMS" \\
    -R "$GH_REPO" --title "$TITLE" $( [[ -n "$NOTES_FILE" ]] && printf -- '--notes-file "%s"' "$NOTES_FILE" || printf -- '--generate-notes' )
EOF
  exit 0
fi

log "Creating annotated git tag $TAG and pushing to $GIT_REMOTE..."
git tag -a "$TAG" -m "$TITLE"
git push "$GIT_REMOTE" "$TAG"

gh_args=(release create "$TAG" "${tarballs[@]}" "$DIST_DIR/SHA256SUMS" -R "$GH_REPO" --title "$TITLE")
if [[ -n "$NOTES_FILE" ]]; then
  gh_args+=(--notes-file "$NOTES_FILE")
else
  gh_args+=(--generate-notes)
fi
if [[ "$DRAFT" -eq 1 ]]; then
  gh_args+=(--draft)
fi

log "Publishing GitHub Release on $GH_REPO..."
gh "${gh_args[@]}"
log "Release $TAG published successfully!"
