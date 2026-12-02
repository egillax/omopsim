from __future__ import annotations

import json

import pytest
from hypothesis import given
from hypothesis import strategies as st

import omopsim as osim
from omopsim import _native
from omopsim._cli import main as cli_main
from omopsim.site import SitePresetName


def test_native_extension_loads_and_matches_version() -> None:
    assert osim.__version__ == "0.1.0"
    assert _native.native_version() == osim.__version__


def test_rng_thread_invariance_and_prefix_stability() -> None:
    one = _native.rng_smoke_sample(seed=42, n_persons=512, stream="bio", num_threads=1)
    two = _native.rng_smoke_sample(seed=42, n_persons=512, stream="bio", num_threads=2)
    four = _native.rng_smoke_sample(seed=42, n_persons=512, stream="bio", num_threads=4)
    assert one == two == four

    prefix = _native.rng_smoke_sample(seed=42, n_persons=128, stream="bio", num_threads=2)
    assert one[:128] == prefix


def test_biology_and_site_streams_are_decoupled() -> None:
    bio = _native.rng_smoke_sample(seed=7, n_persons=256, stream="bio", num_threads=1)
    site = _native.rng_smoke_sample(seed=7, n_persons=256, stream="site", num_threads=1)
    assert bio != site
    assert sum(a == b for a, b in zip(bio, site, strict=True)) == 0


@given(
    seed=st.integers(min_value=0, max_value=(1 << 63) - 1),
    n_small=st.integers(min_value=1, max_value=64),
    extra=st.integers(min_value=1, max_value=64),
)
def test_property_prefix_and_thread_invariance(seed: int, n_small: int, extra: int) -> None:
    n_large = n_small + extra
    a = _native.rng_smoke_sample(seed=seed, n_persons=n_large, stream="bio", num_threads=1)
    b = _native.rng_smoke_sample(seed=seed, n_persons=n_large, stream="bio", num_threads=3)
    c = _native.rng_smoke_sample(seed=seed, n_persons=n_small, stream="bio", num_threads=2)
    assert a == b
    assert a[:n_small] == c


@pytest.mark.parametrize("preset", ["gp", "claims", "ehr", "linked"])
def test_simulation_spec_roundtrips_through_rust(preset: SitePresetName) -> None:
    sim = osim.Simulation(
        population=osim.Population(n=5_000, calendar=("2016-01-01", "2024-12-31")),
        clinical=osim.ClinicalModel.general_population().with_override(
            "oa_nsaid_gibleed",
            prevalence_multiplier=1.5,
            true_log_hr=-0.35,
            confounding_strength=0.8,
        ),
        site=osim.SiteProfile.preset(preset),
        vocab=osim.Vocab.core(),
        seed=42,
    )
    spec_json = sim.to_spec_json()
    parsed = json.loads(spec_json)
    assert parsed["schema_version"] == 1
    assert parsed["site"]["name"] == preset
    assert parsed["vocab"]["tier"] == "core"
    assert len(sim.fingerprint()) == 64


def test_invalid_specifications_raise_specification_error() -> None:
    with pytest.raises(osim.SpecificationError):
        osim.Population(n=0)
    with pytest.raises(osim.SpecificationError):
        osim.Population(calendar=("2024-01-01", "2020-01-01"))
    with pytest.raises(osim.SpecificationError):
        osim.ClinicalModel.general_population().with_override("nonexistent_pathway")
    with pytest.raises(osim.SpecificationError):
        osim.Vocab.athena("")


def test_cli_version_and_inspect_spec(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli_main(["version"]) == 0
    assert "omopsim 0.1.0" in capsys.readouterr().out

    assert cli_main(["inspect-spec", "--profile", "claims", "--n", "100", "--seed", "9"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["site"]["name"] == "claims"
    assert payload["population"]["n"] == 100
    assert payload["seed"] == 9
