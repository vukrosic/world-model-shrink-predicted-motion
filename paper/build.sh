#!/bin/sh
# Builds the paper and copies it to ../PAPER.pdf
cd "$(dirname "$0")" && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex > build.out 2>&1; tail -3 build.out; cp main.pdf ../PAPER.pdf
