"""Evaluation admits only the observations that the sidecar describes."""

from types import SimpleNamespace

import numpy as np
import pytest

from haplotype_reconstruction.core.digest import json_digest
from haplotype_reconstruction.core.errors import InputError
from haplotype_reconstruction.interface.observations import inference_configuration
from haplotype_reconstruction.outputs.observations import write_package
from haplotype_reconstruction.results.products import ObservationAxes
from haplotype_reconstruction.results.truth import TruthSidecar, observation_binding
from tests.platform.test_source_packages import observation_fixture  # noqa: F401


@pytest.mark.parametrize(
    "change,message",
    [
        ({}, None),
        ({"kind": "simulation"}, "VCF-route"),
        ({"reverse_input_order": True}, "sample order"),
        ({"contigs": ("unspecified",)}, "contigs are absent"),
        ({"identity": "different"}, "different observation payload"),
        ({"positions": np.array([10, 17], dtype=np.int64)}, "sites are absent"),
    ],
)
def test_truth_binding_retains_canonical_axes_and_refuses_different_inputs(
    observation_fixture, change, message, tmp_path,  # noqa: F811
):
    manifest, inputs, settings, _ = observation_fixture
    destination = tmp_path / "bound"
    inference, files = inference_configuration(settings, destination)
    write_package(destination, manifest, inputs.__getitem__, inference, generator={"seed": 19}, settings_files=files)
    truth = TruthSidecar(destination / "truth")
    order = tuple(sorted(manifest.sample_ids, reverse=True))
    reads = inputs["z"].reads
    digest = observation_binding(reads, 1000)[json_digest(order)]
    position = change.get("positions", reads.positions[:2])
    recording = ObservationAxes(order, position, change.get("identity", digest))
    input_order = manifest.sample_ids[::-1] if change.get("reverse_input_order") else manifest.sample_ids

    reader = SimpleNamespace(
        manifest={"source": {"kind": change.get("kind", "vcf"), "input_sample_ids": input_order}},
        contigs=change.get("contigs", ("z",)),
        observation_axes=lambda _: recording,
    )
    if message:
        with pytest.raises(InputError, match=message):
            truth.validate_run(reader)
    else:
        truth.validate_run(reader)
        assert truth.description()["generator"] == {"seed": 19}
        assert len(truth.description()["bcf_sha256"]) == 64
