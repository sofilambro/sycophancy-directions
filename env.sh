# Source before running project scripts:  source env.sh
# Portable settings only. Machine-specific settings (cache locations, token path) belong in env.local.sh,
# which is not versioned; see env.local.example.sh.
MS_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$MS_ROOT/env.local.sh" ] && source "$MS_ROOT/env.local.sh"
[ -f "$MS_ROOT/.venv/bin/activate" ] && source "$MS_ROOT/.venv/bin/activate"
export TOKENIZERS_PARALLELISM=false
export USE_TF=0
export PYTHONPATH="$MS_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
