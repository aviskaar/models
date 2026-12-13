#!/bin/sh
# Builds the arXiv upload: main.tex plus the generated main.bbl (arXiv does not run BibTeX on refs.bib).
set -e
cd "$(dirname "$0")"
tectonic --keep-intermediates --outdir build main.tex
rm -rf arxiv && mkdir arxiv
# arXiv compiles with pdflatex; \pdfoutput=1 in the first lines selects PDF output there.
# (Kept out of main.tex because XeTeX, used by tectonic locally, rejects it.)
{ echo '\pdfoutput=1'; cat main.tex; } > arxiv/main.tex
cp build/main.bbl arxiv/
COPYFILE_DISABLE=1 tar -czf scamlens-arxiv.tar.gz -C arxiv .
# Check: the package compiles on its own, with no .bib present.
rm -rf build/check && mkdir -p build/check && tar -xzf scamlens-arxiv.tar.gz -C build/check
sed -i '' '1d' build/check/main.tex  # drop \pdfoutput for the local XeTeX check only
(cd build/check && tectonic main.tex >/dev/null 2>&1 && echo "standalone compile: OK" || echo "standalone compile: FAILED")
COPYFILE_DISABLE=1 tar -tzvf scamlens-arxiv.tar.gz
