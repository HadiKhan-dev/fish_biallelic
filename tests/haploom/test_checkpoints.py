"""Public recovery contract for conditional chromosome painting."""

import numpy as np
import pytest

from haploom.ancestry import Ancestry, paint
from haploom.checkpoints import paint_to_directory, painting_status, read_painting


def _save(chromosomes, directory, **limits):
    # Inline single-row delivery makes the first publication precede the next failure.
    options = dict(cpus=1, batch_size=1, workspace_bytes=4096, available_bytes=lambda: 4096, timeout_s=5)
    return paint_to_directory(chromosomes, directory, **(options | limits))


def _plateau():
    logs = np.zeros((3, 2, 3))
    logs[0, 0] = [0, -np.inf, -np.inf]
    logs[1, 1] = [-np.inf, -np.inf, 0]
    logs[2, 1] = [-np.inf, 0, -np.inf]
    return dict(panel=[[0, 0], [1, 1]], weights=[1, 2], intervals_morgans=[0],
                rate_per_morgan=2, log_likelihoods=logs, sites=[1])


def _check_read(directory, name, expected, *, partial=False):
    end = 0
    for first, batch in read_painting(directory, name, partial=partial):
        assert first == end
        assert isinstance(batch, Ancestry)
        assert len(batch.log_likelihood) > 0
        end += len(batch.log_likelihood)
        for field, values in vars(expected).items():
            want = values[first:end]
            actual = getattr(batch, field)
            assert actual.shape == want.shape
            # Allow rounding well below a meaningful change in the posterior.
            np.testing.assert_allclose(actual, want, rtol=1e-9, atol=1e-10)
            if field != "log_likelihood":
                np.testing.assert_array_equal(actual > 0, want > 0)
                np.testing.assert_array_equal(actual >= .99, want >= .99)
    assert end == len(expected.log_likelihood)


def _products(directory):
    # The tiny fixture owns the whole directory. Keep the on-disk naming private.
    return {path: (path.stat().st_mtime_ns, path.read_bytes())
            for path in directory.rglob("*") if path.is_file() and path.stat().st_size}


def test_new_chromosome_and_subset_restart_leave_completed_products_untouched(tmp_path):
    directory = tmp_path / "paint"
    name, other = "LG:1/a", "LG:1_a"
    data = _plateau()
    assert _save({name: data}, directory, batch_size=2) == {name: 3}
    saved = _products(directory)
    assert saved
    with pytest.raises(FileNotFoundError):
        painting_status(directory, other)
    with pytest.raises(FileNotFoundError):
        list(read_painting(directory, other))

    # One marker and no pair queries give two different empty payload axes.
    single = dict(panel=[[0], [1]], intervals_morgans=[], weights=[1e-300, 1e300],
                  rate_per_morgan=1, log_likelihoods=[[[0, -np.inf, -np.inf]]])
    assert _save({other: single, name: data}, directory) == {other: 1, name: 0}
    assert saved.items() <= _products(directory).items()
    both = _products(directory)
    equivalent = data | dict(panel=np.array(data["panel"], dtype=np.int8),
                             log_likelihoods=np.asfortranarray(data["log_likelihoods"]))
    assert _save({name: equivalent}, directory, workspace_bytes=1) == {name: 0}
    # Both tiny prior probabilities underflow, but the log evidence differs.
    with pytest.raises(ValueError):
        _save({other: single | dict(weights=[2e-300, 1e300])}, directory)
    assert _products(directory) == both
    _check_read(directory, name, paint(**data))
    _check_read(directory, other, paint(**single))


@pytest.mark.parametrize("name", ["", 1])
def test_name_must_be_a_nonempty_string(tmp_path, name):
    with pytest.raises(ValueError):
        _save({name: _plateau()}, tmp_path)


def test_each_consumed_input_binds_reuse_even_at_unchanged_shape(tmp_path):
    logs = np.array([[[0, -np.inf, -np.inf], [0, 0, 0], [-5, -2, 0]],
                     [[-1000, -6, 0], [-4, -2, 0], [0, -2, -4]]])
    data = dict(panel=[[0, 0, 0], [1, 1, 1]], weights=[1, 2], intervals_morgans=[0, .5],
                rate_per_morgan=2, log_likelihoods=logs, sites=[0, 2])
    assert _save({"c": data}, tmp_path) == {"c": 2}
    saved = _products(tmp_path)
    offset = logs.copy()
    offset[1, 2] += 3  # Changes only the log evidence.
    for change in (
        dict(log_likelihoods=offset), dict(log_likelihoods=logs[::-1]),
        dict(panel=[[0, 1, 0], [1, 0, 1]]), dict(weights=[2, 1]),
        dict(intervals_morgans=[.5, 0]),  # Same positive edge, moved plateau.
        dict(rate_per_morgan=1), dict(sites=[0, 1]),
    ):
        candidate = data | change
        paint(**candidate)  # Each request is valid on its own.
        with pytest.raises(ValueError):
            _save({"c": candidate}, tmp_path)
        assert _products(tmp_path) == saved
    _check_read(tmp_path, "c", paint(**data))


def test_impossible_middle_sample_keeps_only_the_published_prefix(tmp_path):
    data = _plateau()
    logs = data["log_likelihoods"]
    logs[1, 0] = [0, -np.inf, -np.inf]  # Requires both 0 and 2 ALT copies on one tract.
    original = logs.copy()
    prefix = paint(**(data | dict(log_likelihoods=logs[:1])))
    for _ in range(2):  # Retry exactly the same evidence after the first failure.
        with pytest.raises(ValueError, match="impossible"):
            _save({"c": data}, tmp_path)
        np.testing.assert_array_equal(logs, original)  # Unchanged copy of the input.
        np.testing.assert_array_equal(painting_status(tmp_path, "c"), [True, False, False])
        with pytest.raises(ValueError):
            list(read_painting(tmp_path, "c"))
        _check_read(tmp_path, "c", prefix, partial=True)

    # Correcting even an unpublished row changes the chromosome's evidence.
    with pytest.raises(ValueError):
        _save({"c": _plateau()}, tmp_path)
    np.testing.assert_array_equal(painting_status(tmp_path, "c"), [True, False, False])
    _check_read(tmp_path, "c", prefix, partial=True)


def test_transient_admission_failure_resumes_only_missing_rows(tmp_path):
    data = _plateau()
    probes = 0

    def available():
        nonlocal probes
        probes += 1
        if probes == 2:
            raise OSError("memory probe unavailable")
        return 4096

    with pytest.raises(OSError, match="memory probe unavailable"):
        _save({"c": data}, tmp_path, available_bytes=available)
    status = painting_status(tmp_path, "c")
    assert isinstance(status, np.ndarray) and status.dtype == np.bool_
    np.testing.assert_array_equal(status, [True, False, False])
    assert _save({"c": data}, tmp_path, batch_size=3, workspace_bytes=2048) == {"c": 2}
    complete = painting_status(tmp_path, "c")
    assert not np.shares_memory(status, complete)
    np.testing.assert_array_equal(complete, [True, True, True])
    _check_read(tmp_path, "c", paint(**data))
