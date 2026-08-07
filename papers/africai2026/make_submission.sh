#!/usr/bin/env bash
# Assemble the final AFRICAI 2026 camera-ready submission bundle.
#
# Prerequisite: save the complete signed License to Publish as
#   AFRICAI_13_licence_signed.pdf
# in this directory, then run:  bash make_submission.sh
set -euo pipefail
cd "$(dirname "$0")"

LICENCE="AFRICAI_13_licence_signed.pdf"
REQUIRED=("AFRICAI_13.pdf" "AFRICAI_13_source.zip" "AFRICAI_13_changes.pdf" "$LICENCE")

missing=0
for f in "${REQUIRED[@]}"; do
  if [ ! -f "$f" ]; then
    echo "MISSING: $f"
    missing=1
  fi
done
if [ "$missing" -ne 0 ]; then
  echo
  echo "Save the signed licence as $LICENCE in this directory, then re-run."
  exit 1
fi

# Warn if the licence looks like a single page (should be the full 6-page document)
pages=$(pdfinfo "$LICENCE" 2>/dev/null | awk '/^Pages/{print $2}')
if [ -n "${pages:-}" ] && [ "$pages" -lt 5 ]; then
  echo "WARNING: $LICENCE has only $pages page(s). Springer's LTP is 6 pages —"
  echo "         send the complete signed document, not just the signature page."
  echo
fi

rm -f AFRICAI_13.zip
zip -q AFRICAI_13.zip "${REQUIRED[@]}"

echo "Built AFRICAI_13.zip:"
unzip -l AFRICAI_13.zip | awk 'NR>3 && NF>3 {printf "  %-34s %s\n", $4, $1}' | grep -v '^\s*$'
echo
echo "Send to: africai.org@gmail.com   (deadline: 15 August 2026)"
echo "Suggested subject: AFRICAI 2026 camera-ready — submission 13 — Kruger"
