"""Export (and optionally generate) the 4-site federated network for the LEGEND & DGP audit.

Builds four canonical OHDSI healthcare-system archetypes on ``dgp_version=2`` with
realistic Layer-2 misclassification and unmodified Layer-1 general-population biology
(default ``unmeasured_confounding=0.5``, 25 exact-null negative controls, nonlinear
biomarker hazards, realistic drug-utilization switching/titration, plus one disjoint
confounded positive-control ``CustomTcoPathway``):

1. ``eu_gp``                — European primary-care general practice registration
2. ``us_commercial_claims`` — US short-enrollment commercial insurance claims (18-64)
3. ``us_medicare_claims``   — US older-adult high-morbidity insurance claims
4. ``hospital_ehr``         — Open-world inpatient/outpatient hospital EHR
                              (with ``InpatientConfig.realistic()`` enabled)

The same four generated site datasets are reused across all three audit pillars:
- Pillar 1: LEGEND-style multi-site ``CohortMethod`` + ``EmpiricalCalibration`` + meta-analysis
- Pillar 2: Multi-task ``PatientLevelPrediction`` + 4x4 external transportability matrix
- Pillar 3: Study-agnostic structural database fingerprinting & phenotype evaluation
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from benchmarks._common import PINNED_DGP_VERSION

import omopsim as osim

AUDIT_ARCHETYPES: tuple[osim.SiteArchetypeName, ...] = (
    "eu_gp",
    "us_commercial_claims",
    "us_medicare_claims",
    "hospital_ehr",
)

# Disjoint real Athena Standard RxNorm / SNOMED concepts for confounded positive control:
# Loratadine 10 MG (1107882 / ing 1107830) vs Cetirizine 10 MG (40228214 / ing 1149196)
# -> Hemiplegia (374022), true HR = 2.0 (true_log_hr = +0.6931).
PC_TCO_NAME: str = "pc_2x_confounded"
PC_TARGET_DRUG: int = 1_107_882
PC_TARGET_ING: int = 1_107_830
PC_COMPARATOR_DRUG: int = 40_228_214
PC_COMPARATOR_ING: int = 1_149_196
PC_OUTCOME_CID: int = 374_022
PC_TRUE_HR: float = 2.0

LEGEND_TCO_SPECS: tuple[dict[str, Any], ...] = (
    {
        "name": "native_oa_celecoxib_vs_nsaid",
        "source": "native",
        "pathway": "oa_nsaid_gibleed",
        "target_label": "Celecoxib",
        "comparator_label": "Non-selective NSAIDs",
        "outcome_label": "GI hemorrhage",
        "target_ingredients": [1_118_084],
        "comparator_ingredients": [1_124_300, 1_115_008, 1_177_480],
        "outcome_concept_id": 192_671,
        "true_log_hr": -0.35,
    },
    {
        "name": "native_afib_doac_vs_warfarin",
        "source": "native",
        "pathway": "afib_stroke",
        "target_label": "DOAC (Apixaban/Rivaroxaban)",
        "comparator_label": "Warfarin",
        "outcome_label": "Ischemic stroke",
        "target_ingredients": [43_013_024, 40_241_331],
        "comparator_ingredients": [1_310_149],
        "outcome_concept_id": 443_454,
        "true_log_hr": -0.10,
    },
    {
        "name": "native_t2dm_sglt2_vs_su",
        "source": "native",
        "pathway": "cardiometabolic_renal",
        "target_label": "Empagliflozin (SGLT2i)",
        "comparator_label": "Glipizide (SU)",
        "outcome_label": "Acute myocardial infarction",
        "target_ingredients": [45_774_751],
        "comparator_ingredients": [1_560_171],
        "outcome_concept_id": 312_327,
        "true_log_hr": 0.0,
    },
    {
        "name": "native_htn_acei_vs_ccb",
        "source": "native",
        "pathway": "cardiometabolic_renal",
        "target_label": "Lisinopril (ACEi)",
        "comparator_label": "Amlodipine (CCB)",
        "outcome_label": "Acute myocardial infarction",
        "target_ingredients": [1_308_216],
        "comparator_ingredients": [1_332_418],
        "outcome_concept_id": 312_327,
        "true_log_hr": 0.0,
    },
    {
        "name": "custom_pc_2x_confounded",
        "source": "custom_tco",
        "pathway": f"custom_tco:{PC_TCO_NAME}",
        "target_label": "Loratadine (custom T)",
        "comparator_label": "Cetirizine (custom C)",
        "outcome_label": "Hemiplegia (PC 2x)",
        "target_ingredients": [PC_TARGET_ING],
        "comparator_ingredients": [PC_COMPARATOR_ING],
        "outcome_concept_id": PC_OUTCOME_CID,
        "true_log_hr": math.log(PC_TRUE_HR),
    },
)


def build_legend_audit_network(
    *,
    n_per_site: int = 250_000,
    seed: int = 1,
    athena_dir: Path | None = None,
    background_cloud_size: int = 1_500,
    negative_control_count: int = 25,
    dgp_version: int = PINNED_DGP_VERSION,
) -> osim.NetworkSimulation:
    """Build the canonical 4-site federated ``NetworkSimulation`` for the audit."""
    vocab = osim.Vocab.athena(athena_dir) if athena_dir is not None else osim.Vocab.core()
    pc_tco = osim.CustomTcoPathway(
        name=PC_TCO_NAME,
        target_drug_concept_id=PC_TARGET_DRUG,
        target_ingredient_concept_id=PC_TARGET_ING,
        comparator_drug_concept_id=PC_COMPARATOR_DRUG,
        comparator_ingredient_concept_id=PC_COMPARATOR_ING,
        outcome_concept_id=PC_OUTCOME_CID,
        initiation_annual_rate=0.14,
        propensity_intercept=0.0,
        propensity_age_coef=0.40,
        propensity_u1_coef=0.55,
        propensity_u_unobs_coef=0.45,
        baseline_outcome_annual_rate=0.020,
        outcome_age_coef=0.45,
        outcome_u1_coef=0.50,
        outcome_u_unobs_coef=0.45,
        true_log_hr=math.log(PC_TRUE_HR),
        treatment_stop_annual_rate=0.35,
    )

    base_clinical = osim.ClinicalModel.general_population(
        baseline_hazard_multiplier=1.5,
        background_cloud_size=background_cloud_size,
        negative_control_count=negative_control_count,
        nonlinear_hazards=osim.NonlinearHazardConfig.default_coupled(),
        drug_utilization=osim.DrugUtilizationConfig.realistic(),
        custom_tcos=(pc_tco,),
    )

    sites: list[osim.NetworkSite] = []
    for archetype in AUDIT_ARCHETYPES:
        base_ns = osim.NetworkSite.archetype(
            archetype,
            n=n_per_site,
            calendar=("2016-01-01", "2024-12-31"),
            misclassification=True,
            background_cloud_size=background_cloud_size,
            negative_control_count=negative_control_count,
            dgp_version=dgp_version,
        )
        site_prof = base_ns.site
        if archetype == "hospital_ehr":
            site_prof = replace(site_prof, inpatient=osim.InpatientConfig.realistic())
        site_clinical = base_clinical
        if dgp_version >= 3:
            site_clinical = replace(
                base_clinical,
                unmeasured_confounding=base_ns.clinical.unmeasured_confounding,
                prescribing_shift=base_ns.clinical.prescribing_shift,
            )
        sites.append(
            osim.NetworkSite(
                site_id=base_ns.site_id,
                population=base_ns.population,
                clinical=site_clinical,
                site=site_prof,
                person_id_offset=base_ns.person_id_offset,
            )
        )

    return osim.NetworkSimulation(
        sites=tuple(sites),
        population_mode="independent",
        vocab=vocab,
        cdm_version="5.4",
        dgp_version=dgp_version,
        seed=seed,
    )


def export_audit_network(
    out_dir: Path,
    *,
    n_per_site: int = 250_000,
    seed: int = 1,
    athena_dir: Path | None = None,
    background_cloud_size: int = 1_500,
    negative_control_count: int = 25,
    dgp_version: int = PINNED_DGP_VERSION,
    generate_data_dir: Path | None = None,
    num_threads: int | None = None,
) -> dict[str, Any]:
    """Write network config, per-site JSON specs, manifest, and optionally generate Parquet."""
    out_dir.mkdir(parents=True, exist_ok=True)
    net = build_legend_audit_network(
        n_per_site=n_per_site,
        seed=seed,
        athena_dir=athena_dir,
        background_cloud_size=background_cloud_size,
        negative_control_count=negative_control_count,
        dgp_version=dgp_version,
    )
    toml_path = net.to_config(out_dir / "network.toml")
    sims = net.build_simulations()

    site_entries: dict[str, dict[str, Any]] = {}
    for site_id, sim in sims.items():
        cfg_path = out_dir / f"{site_id}.json"
        spec_json = sim.to_spec_json()
        cfg_path.write_text(spec_json + "\n", encoding="utf-8")
        site_entries[site_id] = {
            "site_id": site_id,
            "config_path": str(cfg_path),
            "n_persons": sim.population.n,
            "age_dist": sim.population.age_dist,
            "latent_shift": list(sim.population.latent_shift),
            "preset": sim.site.name,
            "median_obs_years": sim.site.median_obs_years,
            "lab_value_completeness": sim.site.lab_value_completeness,
            "inpatient_death_capture": sim.site.inpatient_death_capture,
            "outpatient_death_capture": sim.site.outpatient_death_capture,
            "inpatient_enabled": sim.site.inpatient.enabled,
            "misclassification_enabled": sim.site.misclassification.enabled,
            "capture_race_ethnicity": sim.site.capture_race_ethnicity,
            "unmeasured_confounding": sim.clinical.unmeasured_confounding,
            "prescribing_shift": (
                list(sim.clinical.prescribing_shift)
                if sim.clinical.prescribing_shift is not None
                else None
            ),
            "bio_spec_sha256": sim.bio_spec_sha256(),
            "spec_sha256": hashlib.sha256(spec_json.encode("utf-8")).hexdigest(),
            "seed": sim.seed,
        }

    generation_summary: dict[str, Any] | None = None
    if generate_data_dir is not None:
        generate_data_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        with net.generate(
            generate_data_dir,
            oracle=True,
            duckdb=False,
            overwrite=True,
            num_threads=num_threads,
        ) as net_run:
            elapsed = time.perf_counter() - t0
            per_site_gen: dict[str, dict[str, Any]] = {}
            for site_id, run in net_run.runs.items():
                pdir = run.parquet_dir
                parquet_bytes = sum(
                    p.stat().st_size for p in pdir.rglob("*.parquet") if not p.is_symlink()
                )
                site_entries[site_id]["parquet_dir"] = str(pdir)
                per_site_gen[site_id] = {
                    "parquet_dir": str(pdir),
                    "parquet_mb": round(parquet_bytes / 1e6, 2),
                }
            generation_summary = {
                "network_dir": str(generate_data_dir),
                "total_persons": n_per_site * len(sims),
                "elapsed_seconds": round(elapsed, 2),
                "persons_per_second": round((n_per_site * len(sims)) / max(elapsed, 1e-6), 1),
                "sites": per_site_gen,
            }

    manifest: dict[str, Any] = {
        "suite": "legend_multitask_dgp_audit",
        "dgp_version": dgp_version,
        "vocab_tier": "athena" if athena_dir is not None else "core",
        "athena_dir": str(athena_dir) if athena_dir is not None else None,
        "n_per_site": n_per_site,
        "total_persons": n_per_site * len(sims),
        "seed": seed,
        "network_toml": str(toml_path),
        "site_order": list(AUDIT_ARCHETYPES),
        "sites": site_entries,
        "tco_specs": list(LEGEND_TCO_SPECS),
        "generation": generation_summary,
    }
    manifest_path = out_dir / "audit_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point to export and optionally generate the 4-site audit network."""
    parser = argparse.ArgumentParser(
        description="Export (and optionally generate) the 4-site LEGEND & DGP audit network."
    )
    parser.add_argument(
        "--out-dir", type=Path, required=True, help="Output dir for configs/manifest."
    )
    parser.add_argument(
        "--athena-dir",
        type=Path,
        default=None,
        help="Optional compiled Tier-1 Athena Parquet directory (defaults to Tier-0 core vocab).",
    )
    parser.add_argument(
        "--n-per-site",
        type=int,
        default=250_000,
        help="Patients per site across 4 sites (default 250000 -> 1M total).",
    )
    parser.add_argument("--seed", type=int, default=1, help="Network master seed (default 1).")
    parser.add_argument(
        "--background-cloud",
        type=int,
        default=1_500,
        help="Background SNOMED concept cloud size (default 1500).",
    )
    parser.add_argument(
        "--negative-controls",
        type=int,
        default=25,
        help="Number of exact-null negative control outcomes (default 25).",
    )
    parser.add_argument(
        "--dgp-version",
        type=int,
        default=PINNED_DGP_VERSION,
        choices=(1, 2, 3),
        help=f"DGP version to generate (default {PINNED_DGP_VERSION}).",
    )
    parser.add_argument(
        "--generate-dir",
        type=Path,
        default=None,
        help="If set, generate all 4 site Parquet datasets into this directory immediately.",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Rust generation thread count (defaults to all cores).",
    )
    args = parser.parse_args(argv)
    manifest = export_audit_network(
        args.out_dir,
        n_per_site=args.n_per_site,
        seed=args.seed,
        athena_dir=args.athena_dir,
        background_cloud_size=args.background_cloud,
        negative_control_count=args.negative_controls,
        dgp_version=args.dgp_version,
        generate_data_dir=args.generate_dir,
        num_threads=args.threads,
    )
    gen = manifest["generation"]
    if gen is not None:
        print(
            f"Generated {gen['total_persons']:,} patients across 4 sites in "
            f"{gen['elapsed_seconds']:.2f}s ({gen['persons_per_second']:,.0f} persons/s)"
        )
    else:
        print(f"Exported 4 site configs -> {args.out_dir / 'audit_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
