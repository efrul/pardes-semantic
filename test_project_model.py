"""project_model.py's directions: what a model's Dense is made of when its vectors go to fewer dimensions. The model
itself (the Dense in its folder, its vectors against the projection) is checked by the script on every run.

    python test_project_model.py      (or pytest)
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import project_model as p  # noqa: E402


def lines_in_a_subspace(count: int, width: int, inner: int, seed: int = 3) -> np.ndarray:
    """[count] vectors of [width] dimensions that all lie in one subspace of [inner] dimensions, far from the origin."""
    rng = np.random.default_rng(seed)
    basis = np.linalg.qr(rng.standard_normal((width, inner)))[0]
    return ((rng.standard_normal((count, inner)) + 2.0) @ basis.T).astype(np.float32)


def test_the_directions_are_orthonormal_and_ordered_by_the_variance_they_keep():
    vectors = np.random.default_rng(1).standard_normal((500, 24)).astype(np.float32) * np.linspace(3, 0.1, 24)
    projection, explained = p.directions(vectors, 8)
    assert projection.shape == (8, 24) and projection.dtype == np.float32
    assert np.allclose(projection @ projection.T, np.eye(8), atol=1e-5)
    assert 0 < explained < 1
    assert p.directions(vectors, 16)[1] > explained


def test_vectors_of_a_subspace_keep_their_cosines_without_centring():
    vectors = lines_in_a_subspace(400, 32, 6)
    projection, explained = p.directions(vectors, 6)
    assert abs(explained - 1) < 1e-6
    unit, projected = p.unit(vectors), p.unit(p.unit(vectors) @ projection.T)
    assert np.allclose(projected @ projected.T, unit @ unit.T, atol=1e-4)


def test_the_length_of_a_vector_does_not_matter():
    vectors = lines_in_a_subspace(200, 16, 8)
    projection, _ = p.directions(vectors, 4)
    scaled = vectors * np.linspace(0.5, 40, len(vectors), dtype=np.float32)[:, None]
    assert np.allclose(p.directions(scaled, 4)[0], projection, atol=1e-5)
    assert np.allclose(p.unit(scaled @ projection.T), p.unit(p.unit(vectors) @ projection.T), atol=1e-5)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"ok {name}")
