#!/usr/bin/env bash
#
#   scripts/release/fetch-carried.sh <previous-dir> <owner/name> <package> <out-dir>
#
# Downloads the zip of a package that an earlier release built, checks it and
# the LGPL sources beside it, and prints the https root it came from.
set -euo pipefail

usage="usage: fetch-carried.sh <previous-dir> <owner/name> <package> <out-dir>"
previous=${1:?$usage}
repository=${2:?$usage}
package=${3:?$usage}
out=${4:?$usage}
release=$(cd "$(dirname "$0")" && pwd)/release.rkt
mkdir -p "$out"

root=$(racket "$release" natives-root "$previous/manifest.json" "$repository" "$package")
for file in "$package.zip" "$package.zip.CHECKSUM"; do
  curl -fsSL --retry 3 -o "$out/$file" "$root/$file"
done
racket "$release" check-carried "$previous" "$package" "$out/$package.zip" >&2

urls=$(racket "$release" carried-sources "$previous/manifest.json" "$repository" "$package")
for url in $urls; do
  curl -fsSIL --retry 3 -o /dev/null "$url"
done
echo "$root"
