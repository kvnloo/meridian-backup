#!/usr/bin/env bash
# Run in the PyPA manylinux_2_28_x86_64 image. The source archive is
# compiler-independent. All wheels get the same optional CUDA images.
set -euo pipefail
sdist=$(realpath "$1")
images=$(realpath "$(dirname "$0")/../src/meridian/_native")
mkdir -p "$2"
wheels=$(realpath "$2")
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export MERIDIAN_BUILD_HOST=1
for version in 310 311; do
    (
        export PATH="/opt/python/cp${version}-cp${version}/bin:$PATH"
        python -m pip install --quiet build twine auditwheel patchelf
        mkdir "$work/$version"
        cd "$work/$version"
        tar -xzf "$sdist" --strip-components=1
        for image in "$images"/sm_*.zip; do
            if [ -f "$image" ]; then cp "$image" src/meridian/_native/; fi
        done
        python -W error -m build --wheel
        python -m twine check --strict dist/*.whl
        if [ "$version" = 311 ]; then
            python -m pip install --quiet abi3audit
            abi3audit --strict -v dist/*.whl
        fi
        auditwheel repair --plat manylinux_2_28_x86_64 -w "$wheels" dist/*.whl
        cd "$work"
        python -m pip install --quiet "$wheels"/*-cp${version}-*.whl
        python - <<'PY'
import numpy as np
from meridian import MERIDIAN, _host

assert _host.available()
x = np.random.default_rng(1).normal(size=(300, 9)).astype('f')
for dimensions in (2, 3):
    embedder = MERIDIAN(n_components=dimensions, device='cpu', n_epochs=8).fit(x)
    assert embedder.embedding_.shape == (len(x), dimensions)
    assert np.isfinite(embedder.embedding_).all()
    assert np.isfinite(embedder.transform(x)).all()
PY
    )
done
