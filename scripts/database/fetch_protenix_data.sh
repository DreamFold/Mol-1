#!/usr/bin/env bash
# Fetch the full Protenix 2026.01.01 data release into a self-contained root.
#
# Based on Protenix's own scripts/database/download_protenix_data.sh, with
# three deliberate differences:
#   * no `v` on tar -- these archives hold millions of files and the verbose
#     listing is larger than anything useful in a log;
#   * smallest archives first, so indices and the recentPDB eval set are
#     usable within minutes rather than after a day of mmcif_msa_template;
#   * a free-space guard and per-archive done-markers, so an interrupted run
#     resumes instead of restarting 373 GB of transfer.
#
# Each archive is removed after it extracts, so peak usage is the extracted
# set plus one archive, not the sum of both.
set -uo pipefail

ROOT=${ROOT:-/mnt/shared_storage/.cache/mol1/protenix}
BASE=https://protenix.tos-cn-beijing.volces.com/protenix.20260101
MIN_FREE_GB=${MIN_FREE_GB:-120}

# Ascending by compressed size. The first five total under 11 GB.
FILES=(
  indices                    # 0.07 GB -- index CSVs, needed by every dataset
  posebusters_bioassembly    # 0.04
  posebusters_mmcif          # 0.11
  common                     # 0.26 -- CCD + clusters, Protenix's own copy
  recentPDB_bioassembly      # 1.31 -- the held-out folding eval set
  rna_msa                    # 8.20
  search_database            # 28.6
  mmcif_bioassembly          # 38.6 -- THE training structures
  mmcif                      # 97.5 -- raw CIFs, templates only
  mmcif_msa_template         # 198.7 -- precomputed MSAs + template hits
)

mkdir -p "$ROOT/.done"
echo "=== root $ROOT"
echo "=== start $(date -Is)"

for name in "${FILES[@]}"; do
    marker="$ROOT/.done/$name"
    if [[ -f "$marker" ]]; then
        echo "[skip] $name (done $(cat "$marker"))"
        continue
    fi

    free_gb=$(df -BG --output=avail "$ROOT" | tail -1 | tr -dc '0-9')
    if (( free_gb < MIN_FREE_GB )); then
        echo "[STOP] only ${free_gb}G free, below MIN_FREE_GB=${MIN_FREE_GB}G. Stopping before $name."
        exit 3
    fi

    echo "=== $name  $(date +%H:%M:%S)  (${free_gb}G free)"
    if ! wget -c -q --show-progress --progress=dot:giga \
            -O "$ROOT/$name.tar.gz" "$BASE/$name.tar.gz"; then
        echo "[FAIL] download $name -- leaving the partial file for -c to resume"
        continue
    fi

    if tar -xzf "$ROOT/$name.tar.gz" -C "$ROOT"; then
        rm -f "$ROOT/$name.tar.gz"
        date -Is > "$marker"
        echo "[ok]   $name extracted"
    else
        echo "[FAIL] extract $name -- archive kept at $ROOT/$name.tar.gz"
    fi
done

echo "=== finished $(date -Is)"
df -h "$ROOT" | tail -1
du -sh "$ROOT"/* 2>/dev/null | sort -rh
