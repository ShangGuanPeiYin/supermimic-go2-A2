#!/usr/bin/env bash
# Run a bounded CPU regression in an already prepared Python environment.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
case "${1:-quick}" in
  delivery)
    # Fail if a clean checkout would miss local Python files or tracked edits.
    missing=$(git ls-files --others --exclude-standard -- tools supermimic | grep -E '\.py$' || test "$?" -eq 1)
    if [[ -n "$missing" ]]; then
      printf 'Untracked Python sources or tests:\n%s\n' "$missing" >&2
      exit 1
    fi
    git diff --exit-code --name-only -- tools supermimic .github/workflows
    git ls-files --error-unmatch -- tools/test_go2.py tools/test_go2_guarded.py tools/test_a2_learning.py tools/test_a2_perception.py tools/test_a2_geometry.py >/dev/null
    ;;
  quick|cpu) ;;
  *) echo "Usage: bash scripts/check.sh [quick|cpu|delivery]" >&2; exit 2 ;;
esac
if [[ ${CI:-} == true || ${CHECK_INDEX:-} == 1 ]]; then
  git ls-files --error-unmatch -- tools/test_a2_learning.py tools/test_a2_perception.py tools/test_a2_geometry.py >/dev/null
  git ls-files --error-unmatch -- supermimic/a2/ >/dev/null
fi
exec python -B -m unittest -v tools.test_go2 tools.test_go2_guarded tools.test_a2_learning tools.test_a2_perception tools.test_a2_geometry.GeometryTests
