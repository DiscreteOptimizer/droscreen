#!/bin/bash
# Installs Julia 1.11.5 (checksum checked), clones the authors' code (github.com/MathisAzema/PSCC-SUC) at the
# commit used in the paper, and instantiates its Julia environment (Gurobi.jl needs a Gurobi installation and
# license; see the README of the authors' repository). Run from the repository root.
set -eu
. external/azema/env.sh
mkdir -p "$AZ_OPT" "$(dirname "$AZ_REPO")"
if [ ! -x "$JULIA" ]; then
    (cd "$AZ_OPT"
     curl -sL -o julia.tgz https://julialang-s3.julialang.org/bin/linux/x64/1.11/julia-1.11.5-linux-x86_64.tar.gz
     echo "723e878c642220cc0251a0e13758c059a389cadc7f01376feaf1ea7388fe8f9c  julia.tgz" | sha256sum -c -
     tar xzf julia.tgz && rm julia.tgz)
fi
if [ ! -d "$AZ_REPO/.git" ]; then
    git clone -q https://github.com/MathisAzema/PSCC-SUC.git "$AZ_REPO"
fi
git -C "$AZ_REPO" checkout -q "$AZ_COMMIT"
git -C "$AZ_REPO" log --oneline -1
cd "$AZ_REPO"
"$JULIA" --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.precompile()'
"$JULIA" --project=. -e 'using JuMP, Gurobi; m = Model(Gurobi.Optimizer); @variable(m, 0 <= x <= 1, Bin); @objective(m, Max, x); optimize!(m); println("Gurobi: ", termination_status(m))'
