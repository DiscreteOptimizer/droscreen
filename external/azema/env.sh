#!/bin/bash
# Paths of the unit commitment adapters; source it from the repository root. Override any variable before.
export AZ_HOME=${AZ_HOME:-$PWD/external/azema}
export AZ_OPT=${AZ_OPT:-$AZ_HOME/opt}                 # Julia installation
export AZ_REPO=${AZ_REPO:-$AZ_HOME/upstream}          # authors' repository at the commit below
export AZ_COMMIT=87d2f17
export JULIA=${JULIA:-$AZ_OPT/julia-1.11.5/bin/julia}
export JULIA_DEPOT_PATH=${JULIA_DEPOT_PATH:-$AZ_HOME/julia_depot}
export JULIA_NUM_THREADS=1
export GRB_LICENSE_FILE=${GRB_LICENSE_FILE:-$HOME/gurobi.lic}
