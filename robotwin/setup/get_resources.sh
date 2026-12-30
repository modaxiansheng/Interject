#!/bin/bash
# Checks, and on request downloads, the RoboTwin assets and the weights listed in resources.tsv (path, bytes, sha256, source, repository, file), then unpacks the assets.
# Usage: bash robotwin/setup/get_resources.sh [check|download]     check (default) only reports; download needs about 39 GB of traffic and more space for the unpacked assets
#   files are kept in RT_CKPT_DIR (rows ckpt/...) and $RT_HOME/assets_zip (rows assets/...); a file with another sha256 is refused
# One-machine rewrite of the setup that was used; the rewrite itself has not been run.
set -uo pipefail
RTB="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; . "$RTB/env.sh"; M="${1:-check}"; case "$M" in check|download) ;; *) echo "usage: $0 [check|download]"; exit 2;; esac
good() { [ -f "$1" ] && [ "$(stat -c %s "$1")" = "$2" ] && [ "$(sha256sum "$1" | cut -c1-64)" = "$3" ]; }
bad=0
while IFS=$'\t' read -r rel size sha src repo file; do
  case "$rel" in ckpt/*) dst="$RT_CKPT_DIR/${rel#ckpt/}";; *) dst="$RT_HOME/assets_zip/${rel#assets/}"; [ -e "$ROBOTWIN_ROOT/assets/.unzipped_$(basename "$rel" .zip)" ] && { say "UNPACKED $rel"; continue; };; esac
  good "$dst" "$size" "$sha" && { say "OK $dst"; continue; }
  case "$src" in huggingface) u="https://huggingface.co/$repo/resolve/main/$file";; modelscope) u="https://modelscope.cn/models/$repo/resolve/master/$file";; *) u="";; esac
  if [ "$M" = download ]; then mkdir -p "$(dirname "$dst")"
    if [ -n "$u" ]; then curl -sSL --fail --retry 8 --retry-delay 10 -C - -o "$dst" "$u"; elif [ "$src" = copy ]; then cp "$RT_CKPT_DIR/${file#ckpt/}" "$dst"; elif [ "$src" = repo ]; then cp "$RTB/$file" "$dst"; fi
    good "$dst" "$size" "$sha" && { say "OK $dst"; continue; }; fi
  say "NOT_OK $dst ($size bytes, sha256 $sha; ${u:-$file})"; bad=1
done < "$RTB/setup/resources.tsv"
[ "$M" = download ] || exit $bad
ln -sfn ../lingbot-vla-4b-posttrain-robotwin/model.safetensors "$RT_CKPT_DIR/lingbot_rep_view/model.safetensors"
for z in background_texture embodiments objects; do [ -e "$ROBOTWIN_ROOT/assets/.unzipped_$z" ] && continue; [ -s "$RT_HOME/assets_zip/$z.zip" ] || { bad=1; continue; }
  ( cd "$ROBOTWIN_ROOT/assets" && unzip -q -o "$RT_HOME/assets_zip/$z.zip" ) && touch "$ROBOTWIN_ROOT/assets/.unzipped_$z" || { say "UNZIP_FAILED $z"; bad=1; }; done
# writes the absolute paths of this machine into the robot configurations (script of RoboTwin; its folder is script/ or scripts/)
( cd "$ROBOTWIN_ROOT" && for s in script scripts; do [ -f "$s/update_embodiment_config_path.py" ] && { "$PY_ROBOTWIN" "./$s/update_embodiment_config_path.py"; exit; }; done; exit 1 ) || { say "FAILED update_embodiment_config_path.py"; bad=1; }
exit $bad
