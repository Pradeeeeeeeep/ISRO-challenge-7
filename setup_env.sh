#!/usr/bin/env bash
# ============================================================
# setup_env.sh — Environment helper for the Exoplanet Pipeline
# ============================================================
# Usage (run once per terminal session):
#   source setup_env.sh
# ============================================================

MINICONDA_BIN="/opt/miniconda3/bin"

# Always prepend — this guarantees miniconda wins over /usr/bin
export PATH="$MINICONDA_BIN:$PATH"

ACTIVE_PY="$(which python3 2>/dev/null)"
ACTIVE_VER="$(python3 --version 2>/dev/null)"

if [[ "$ACTIVE_PY" == "$MINICONDA_BIN/python3" ]]; then
    echo "✅  Python   : $ACTIVE_PY  →  $ACTIVE_VER"
    echo "✅  pip      : $(which pip3)  →  $(pip3 --version 2>/dev/null | awk '{print $1,$2}')"
else
    echo "⚠️   WARNING: python3 resolved to $ACTIVE_PY ($ACTIVE_VER)"
    echo "    Expected: $MINICONDA_BIN/python3"
    echo "    Try running:  export PATH=\"$MINICONDA_BIN:\$PATH\""
fi

echo ""
echo "Quick commands:"
echo "  python3 train_model.py                           # train the classifier"
echo "  python3 prepare_training_data.py                 # rebuild from TIC catalog"
echo "  python3 run_pipeline.py --tic 307210830          # process one star"
echo "  python3 run_pipeline.py --batch --n 5            # batch run"
echo "  streamlit run app.py                             # dashboard → http://localhost:8501"
echo ""
echo "Correct pip install syntax:"
echo "  python3 -m pip install <package>"

