#!/usr/bin/env bash
# Download and verify a ChEMBL SQLite dump.
#
# The dump is large (ChEMBL 37: ~5.4 GiB compressed, ~30 GB unpacked), so this
# resumes interrupted transfers and verifies the published SHA256 before
# unpacking.
#
#   ./tools/fetch_chembl_dump.sh                 # latest release, into ./chembl
#   ./tools/fetch_chembl_dump.sh -r 37 -d /data  # a specific release
#
set -euo pipefail

RELEASE="latest"
DEST="./chembl"
KEEP_ARCHIVE=0

usage() {
    sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
    echo
    echo "Options:"
    echo "  -r RELEASE   ChEMBL release number (e.g. 37), or 'latest' (default)"
    echo "  -d DIR       Destination directory (default: ./chembl)"
    echo "  -k           Keep the .tar.gz after unpacking"
    exit "${1:-0}"
}

while getopts ":r:d:kh" opt; do
    case "$opt" in
        r) RELEASE="$OPTARG" ;;
        d) DEST="$OPTARG" ;;
        k) KEEP_ARCHIVE=1 ;;
        h) usage 0 ;;
        *) usage 1 ;;
    esac
done

BASE="https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases"
if [ "$RELEASE" = "latest" ]; then
    URL_DIR="https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/latest"
    echo "Resolving latest release ..."
    ARCHIVE=$(curl -fsS "$URL_DIR/" \
        | grep -oE 'chembl_[0-9]+_sqlite\.tar\.gz' | head -1)
    [ -n "$ARCHIVE" ] || { echo "Could not determine the latest release." >&2; exit 1; }
else
    URL_DIR="$BASE/chembl_${RELEASE}"
    ARCHIVE="chembl_${RELEASE}_sqlite.tar.gz"
fi
echo "Release archive: $ARCHIVE"

mkdir -p "$DEST"
cd "$DEST"

# --- checksum -------------------------------------------------------------
echo "Fetching checksums ..."
curl -fsS -o checksums.txt "$URL_DIR/checksums.txt"
EXPECTED=$(grep -F "$ARCHIVE" checksums.txt | awk '{print $1}' | head -1)
[ -n "$EXPECTED" ] || { echo "No checksum published for $ARCHIVE." >&2; exit 1; }
echo "Expected SHA256: $EXPECTED"

# --- download (resumable) --------------------------------------------------
# Multi-GB transfers are sometimes cut off by intermediate proxies; -C - resumes
# where the last attempt stopped, so repeated attempts make progress.
attempt=1
max_attempts=50
while [ "$attempt" -le "$max_attempts" ]; do
    actual=$(sha256sum "$ARCHIVE" 2>/dev/null | awk '{print $1}' || true)
    if [ "$actual" = "$EXPECTED" ]; then
        echo "Archive complete and verified."
        break
    fi
    echo "Download attempt $attempt/$max_attempts ..."
    curl -fSL --retry 5 --retry-delay 5 -C - -o "$ARCHIVE" "$URL_DIR/$ARCHIVE" || true
    attempt=$((attempt + 1))
done

actual=$(sha256sum "$ARCHIVE" | awk '{print $1}')
if [ "$actual" != "$EXPECTED" ]; then
    echo "Checksum mismatch after $max_attempts attempts." >&2
    echo "  expected $EXPECTED" >&2
    echo "  actual   $actual" >&2
    echo "Re-run this script to continue the download." >&2
    exit 1
fi

# --- unpack ----------------------------------------------------------------
echo "Unpacking (this needs roughly 30 GB free) ..."
tar -xzf "$ARCHIVE"
DB=$(find . -name 'chembl_*.db' -print -quit)
[ -n "$DB" ] || { echo "No chembl_*.db found in the archive." >&2; exit 1; }
DB_ABS=$(cd "$(dirname "$DB")" && pwd)/$(basename "$DB")

[ "$KEEP_ARCHIVE" -eq 1 ] || { echo "Removing archive ..."; rm -f "$ARCHIVE"; }

cat <<MSG

Done. ChEMBL SQLite database:
  $DB_ABS

Point mmp_kg at it with either:
  export MMPKG_CHEMBL_SQLITE_DB=$DB_ABS
or by adding this line to a .env file in your working directory:
  MMPKG_CHEMBL_SQLITE_DB=$DB_ABS
MSG
