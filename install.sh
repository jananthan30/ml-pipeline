#!/bin/sh
# Install a tagged local marketplace, leaving existing host credentials alone.
set -eu
release=v1.3.0
repo=https://github.com/jananthan30/ml-pipeline.git
plugin=ml-pipeline@ml-pipeline
fail() { printf '%s\n' "$*" >&2; exit 2; }
[ "$#" = 1 ] || fail "Usage: sh install.sh codex | claude"
host=$1
case "$host" in codex|claude) ;; *) fail "Choose codex or claude" ;; esac
for tool in git uvx "$host"; do
  command -v "$tool" >/dev/null || fail "Missing $tool. Install Git, uv (https://docs.astral.sh/uv/) and your host CLI first."
done
if [ "$host" = claude ]; then
  command -v python3 >/dev/null || fail "Claude Code hooks require python3."
fi
"$host" --version
if [ -n "${ML_PIPELINE_SOURCE:-}" ]; then
  # Explicit opt-in for developers testing a local, trusted release tree.
  root=$(CDPATH='' cd -- "$ML_PIPELINE_SOURCE" && pwd)
else
  root="${XDG_DATA_HOME:-$HOME/.local/share}/ml-pipeline/$release"
  if [ ! -e "$root" ]; then
    mkdir -p "$(dirname "$root")"
    git clone --quiet --depth 1 --branch "$release" "$repo" "$root"
  fi
  [ "$(git -C "$root" remote get-url origin)" = "$repo" ] &&
    git -C "$root" describe --exact-match --tags HEAD | grep -Fxq "$release" &&
    [ -z "$(git -C "$root" status --porcelain)" ] ||
      fail "Unexpected checkout at $root. Move it aside and retry."
fi
printf 'Preparing ML Pipeline %s in an isolated Python environment…\n' "$release"
version=$("$root/ml-pipeline" --version)
[ "v$version" = "$release" ] || fail "Expected $release, found $version"
case "$host" in
  codex)
    codex plugin marketplace add "$root"
    codex plugin add "$plugin"
    ;;
  claude)
    claude plugin marketplace add "$root" --scope user
    claude plugin install "$plugin" --scope user
    ;;
esac
printf 'ML Pipeline %s installed. Start a new %s session and try:\n' "$release" "$host"
printf '%s\n' 'Use ML Pipeline to run the bundled Seeds example in fast mode. Handle all gates autonomously.'
