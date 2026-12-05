"""Tier-1 Athena OMOP Standardized Vocabulary -> Parquet compiler.

Compiles a user's legitimately downloaded Athena bundle (``.zip`` archive or
extracted directory of tab-delimited ``CONCEPT.csv``, ``CONCEPT_ANCESTOR.csv``,
etc.) into exact-schema OMOP CDM v5.4 / v5.5 Zstd Parquet files plus compact
``_omopsim_leaf_index.parquet``, ``_omopsim_background_cloud.parquet``, and
``_omopsim_drug_leaf_index.parquet`` indices for granular SNOMED/ICD/RxNorm
scattering in Rust. Also provides ``export_athena_compile_sql`` to emit the
exact standalone DuckDB SQL script executed by ``compile_athena``.
"""

from __future__ import annotations

import tempfile
import textwrap
import zipfile
from dataclasses import dataclass
from pathlib import Path

import duckdb

from omopsim._errors import VocabularyError
from omopsim._spec import sql_path as _sql_path

# Required and optional standard Athena vocabulary CSVs (case-insensitive matching)
_REQUIRED_ATHENA_TABLES: tuple[str, ...] = (
    "concept",
    "vocabulary",
    "domain",
    "concept_class",
    "relationship",
    "concept_relationship",
    "concept_ancestor",
)
_OPTIONAL_ATHENA_TABLES: tuple[str, ...] = (
    "concept_synonym",
    "drug_strength",
    "pack_content",
    "concept_metadata",
    "concept_relationship_metadata",
)
_DEFAULT_TEMPLATE_OPTIONAL_TABLES: tuple[str, ...] = (
    "concept_synonym",
    "drug_strength",
)

# Core Layer-1 pathway anchor condition_concept_ids scattered into granular Athena leaf codes
PATHWAY_ANCHOR_CONDITIONS: tuple[int, ...] = (
    320128,  # Essential hypertension
    201826,  # Type 2 diabetes mellitus
    443731,  # Renal disorder due to type 2 diabetes mellitus
    4226121,  # Retinopathy due to type 2 diabetes mellitus
    37016354,  # Neuropathy due to type 2 diabetes mellitus
    432867,  # Hyperlipidemia
    46271022,  # Chronic kidney disease
    317576,  # Coronary arteriosclerosis
    312327,  # Acute myocardial infarction
    316139,  # Heart failure
    321052,  # Peripheral vascular disease
    313217,  # Atrial fibrillation
    443454,  # Cerebral infarction
    80180,  # Osteoarthritis
    4027663,  # Peptic ulcer
    192671,  # Gastrointestinal hemorrhage
    4152280,  # Major depressive disorder
    442077,  # Anxiety disorder
    436962,  # Insomnia
    31967,  # Nausea
    255573,  # COPD
    317009,  # Asthma
    4266367,  # Influenza
    37311061,  # COVID-19
    255848,  # Pneumonia
    132797,  # Sepsis
    4182210,  # Dementia
    443392,  # Malignant neoplasm
    4212540,  # Chronic liver disease
    80809,  # Rheumatoid arthritis
    4245975,  # Acute hepatic failure (SCCS default outcome)
    374022,  # Hemiplegia (CustomTcoPathway positive_control default outcome)
)

_NEGATIVE_CONTROL_IDS: tuple[int, ...] = (
    139099,  # Ingrowing nail
    40568467,  # Seborrheic keratosis
    374375,  # Impacted cerumen
    81151,  # Sprain of ankle
    373478,  # Presbyopia
    134438,  # Contact dermatitis
    257007,  # Allergic rhinitis
    4002650,  # Plantar fasciitis
    81878,  # Benign paroxysmal positional vertigo
    194133,  # Low back pain
    260139,  # Acute bronchitis
    380094,  # Carpal tunnel syndrome
    140673,  # Hypothyroidism
    436070,  # Vitamin D deficiency
    318800,  # Gastroesophageal reflux disease
    75860,  # Constipation
    376382,  # Tension-type headache
    318736,  # Migraine
    81902,  # Urinary tract infectious disease
    379019,  # Conjunctivitis
    372328,  # Otitis media
    133141,  # Tinea pedis
    139900,  # Urticaria
    440358,  # Lipoma
    195562,  # Hemorrhoids
)

# All 65 Layer-1 clinical RxNorm ingredient concept_ids
PATHWAY_DRUG_INGREDIENTS: tuple[int, ...] = (
    1118084,  # celecoxib
    1124300,  # diclofenac
    1115008,  # naproxen
    1177480,  # ibuprofen
    923645,  # omeprazole
    1503297,  # metformin
    1560171,  # glipizide
    45774751,  # empagliflozin
    1545958,  # atorvastatin
    1308216,  # lisinopril
    1332418,  # amlodipine
    1307046,  # metoprolol
    956874,  # furosemide
    1310149,  # warfarin
    43013024,  # apixaban
    40241331,  # rivaroxaban
    1112807,  # aspirin
    739138,  # sertraline
    755695,  # fluoxetine
    797617,  # citalopram
    743670,  # venlafaxine
    1154343,  # albuterol
    1106776,  # tiotropium
    1551099,  # prednisone
    1713332,  # amoxicillin
    1734104,  # azithromycin
    715997,  # donepezil
    701322,  # memantine
    1125315,  # acetaminophen
    1501700,  # levothyroxine
    797399,  # gabapentin
    974166,  # hydrochlorothiazide
    1367500,  # losartan
    948078,  # pantoprazole
    1107830,  # loratadine (CustomTcoPathway positive-control target)
    1149196,  # cetirizine (CustomTcoPathway positive-control comparator)
    1580747,  # sitagliptin (dgp_v3 LEGEND-T2DM DPP-4i)
    793143,  # semaglutide (dgp_v3 LEGEND-T2DM GLP-1RA)
    1167322,  # allopurinol
    715233,  # baclofen
    1136601,  # benzonatate
    733301,  # buspirone
    1786621,  # cephalexin
    19095164,  # cholecalciferol
    1797513,  # ciprofloxacin
    1000632,  # clotrimazole
    1101554,  # colchicine
    778711,  # cyclobenzaprine
    941258,  # docusate
    1738521,  # doxycycline
    1548195,  # estradiol
    953076,  # famotidine
    1396131,  # ferrous sulfate
    996416,  # finasteride
    975125,  # hydrocortisone
    1154161,  # montelukast
    920293,  # nitrofurantoin
    1000560,  # ondansetron
    918906,  # oxybutynin
    19049105,  # potassium chloride
    1140643,  # sumatriptan
    924566,  # tamsulosin
    742267,  # topiramate
    903963,  # triamcinolone
    744740,  # zolpidem
)

LEAF_INDEX_FILENAME: str = "_omopsim_leaf_index.parquet"
BACKGROUND_CLOUD_FILENAME: str = "_omopsim_background_cloud.parquet"
DRUG_LEAF_INDEX_FILENAME: str = "_omopsim_drug_leaf_index.parquet"
NC_INDEX_FILENAME: str = "_omopsim_nc_index.parquet"

# SNOMED obstetric/pregnancy, sex-specific genital/breast, and congenital subtree roots
_RESTRICTED_ROOTS_SQL: str = (
    "4088927, 435875, 444094, 4104157, 4095793, 200452, "
    "4180154, 196738, 4022933, 77030, 440508, 4079975"
)
_SEX_PREGNANCY_REGEX: str = (
    "'(pregnan|childbirth|obstetric|mother|maternal|puerper|postpartum|antenatal|"
    "perinatal|neonat|fetal|foetal|fetus|placenta|amniot|umbilic|breech|cephalic|"
    "malpresentation|uterus|uterine|ovary|ovarian|cervix|cervicitis|uterine cervix|"
    "endocervic|vagina|vaginal|vulva|vulvar|vulvovag|endometri|menstrua|menopaus|"
    "dysmenorr|amenorr|menorrhag|metrorrhag|dyspareun|lactat|galactorrhea|breast|"
    "mastit|mastodyn|fibroadenoma|leiomyoma|fibroid|fallopian|hymen|salping|oophor|"
    "prostat|testis|testic|scrot|penis|penile|epididym|sperm|azoosperm|oligosperm|"
    "asperm|seminal|ejaculat|orchit|hydrocele|varicocele|balanit|phimosis|erectile|"
    "cryptorchid|genital|gyneco|female|male|ectopic|miscarriage|abortion|gestational|"
    "cesarean|preeclamps|eclamps|trimester|gravida|multipara|nullipara|ovulat|"
    "infertilit|sterilit|congenital|childhood|infant|newborn|juvenile|"
    "(^|[^a-z])labou?r([^a-z]|$)|(^|[^a-z])delivery([^a-z]|$))'"
)
_BG_EXCLUDE_REGEX: str = (
    "'(transplant|graft|fistula|myotonic|chlamydial|syphilis|gonococc|leprosy|"
    "anthrax|cholera|plague|ebola|malaria|rabies|tetanus|chromosom|trisomy|"
    "hereditary|familial|postprocedural|postoperative|postsurgical|after .* surgery|"
    "complication of|poisoning|assault|homicide|suicide|self-harm|firearm|sequela|"
    "burn of|corrosion of|frostbite|foreign body|labyrinth)'"
)
_BG_FORBIDDEN_ICD10_REGEX: str = (
    "'^(T86|V|W|X|Y|Z3[3-9]|N4[0-9]|N5[0-3]|N6[0-9]|N7[0-9]|N8[0-9]|N9[0-8]|"
    "C5[0-9]|C6[0-3]|D0[5-7]|D2[4-9]|D39|D40)'"
)
# Exclude rare, severe-crisis, genetic, or post-procedural SNOMED descendants on sep > 0
# so everyday pathway conditions resolve primarily to canonical adult outpatient terms.
_LEAF_EXCLUDE_REGEX: str = (
    "'(transplant|graft|postprocedural|postoperative|"
    "following surgical|following procedure|"
    "malignant (essential |)hypertension|hypertensive crisis|"
    "hypertensive urgency|hypertensive emergency|"
    "chylomicron|familial|hereditary|genetic|"
    "drug[- ]induced|iatrogenic|accelerated essential|"
    "benign essential|ruptured)'"
)
# RxNorm adult dose-form preference tiers for single-ingredient product scattering.
_RX_ORAL_SOLID_REGEX: str = (
    "'(oral tablet|oral capsule|extended release oral|delayed release oral)'"
)
_RX_ORAL_SPECIALTY_REGEX: str = (
    "'(disintegrat|chewable|effervescent|sublingual|oral powder|oral solution|oral suspension)'"
)
_RX_PAR_TOP_REGEX: str = (
    "'(injectable|injection|prefilled syringe|auto-injector|pen injector|"
    "metered dose inhaler|dry powder inhaler|inhalation|"
    "nasal spray|topical cream|topical ointment|transdermal)'"
)
_RX_EXOTIC_FORM_REGEX: str = (
    "'(rectal|suppository|ophthalmic|otic|vaginal|enema|foam|paste|lozenge|gum|shampoo|mouthwash)'"
)

# Priority Tier 0: curated common adult outpatient ICD-10-CM diagnoses across all 9
# background organ clusters so high-prevalence cluster slots (pos 0..3) contain
# realistic everyday primary-care/outpatient conditions rather than rare low-ID SNOMED terms.
_BG_TIER0_COMMON_ICD10: tuple[str, ...] = (
    # L: Dermatology (4 clusters)
    "L20.9",
    "L21.9",
    "L40.9",
    "L03.90",
    "L02.91",
    "L70.0",
    "L71.9",
    "L72.0",
    "L57.0",
    "L84",
    "L85.3",
    "L29.9",
    "L60.1",
    "L60.3",
    "L63.9",
    "L65.9",
    "L81.4",
    "L90.5",
    "L28.0",
    "L43.9",
    # M/S: Musculoskeletal / Orthopedics (4 clusters)
    "M54.2",
    "M54.6",
    "M25.50",
    "M25.569",
    "M25.519",
    "M25.559",
    "M79.10",
    "M79.7",
    "M75.100",
    "M75.40",
    "M77.10",
    "M65.9",
    "M10.9",
    "M81.0",
    "M47.812",
    "M47.816",
    "M48.061",
    "M51.26",
    "M54.16",
    "M62.81",
    "M62.830",
    "S39.012A",
    # J: ENT / Upper Respiratory (3 clusters)
    "J06.9",
    "J01.90",
    "J32.9",
    "J02.9",
    "J03.90",
    "J04.0",
    "J00",
    "J31.0",
    "J30.0",
    "J34.2",
    "J33.9",
    "J35.01",
    "J35.1",
    "J98.01",
    "J31.2",
    "J34.89",
    # H: Ophthalmology / Ear (3 clusters)
    "H25.9",
    "H26.9",
    "H40.9",
    "H40.1190",
    "H04.129",
    "H01.009",
    "H00.019",
    "H00.19",
    "H52.10",
    "H52.00",
    "H52.209",
    "H35.30",
    "H53.9",
    "H60.90",
    "H91.90",
    "H91.10",
    "H92.09",
    "H69.80",
    # K: Benign GI / Dental (3 clusters)
    "K29.70",
    "K29.50",
    "K30",
    "K58.9",
    "K57.30",
    "K80.20",
    "K44.9",
    "K40.90",
    "K42.9",
    "K52.9",
    "K60.2",
    "K63.5",
    "K20.90",
    "K22.2",
    "K12.0",
    "K02.9",
    "K05.10",
    "K11.7",
    # N: Non-sex-specific Urology / Renal (3 clusters)
    "N20.0",
    "N20.1",
    "N30.00",
    "N30.90",
    "N39.41",
    "N39.46",
    "N32.81",
    "N39.498",
    "N28.1",
    "N13.30",
    "N23",
    "N34.2",
    "N32.0",
    "N31.9",
    "N21.0",
    "N35.9",
    # D/E: Endocrine / Anemia / Metabolic (2 clusters)
    "D50.9",
    "D64.9",
    "D51.9",
    "D52.9",
    "D22.9",
    "D12.6",
    "E66.9",
    "E66.01",
    "E66.3",
    "E04.1",
    "E04.2",
    "E04.9",
    "E79.0",
    "E53.8",
    "E83.52",
    "E83.42",
    "E86.0",
    "E87.6",
    # G/F: Benign Neuro / Sleep / Behavioral (2 clusters)
    "G47.33",
    "G47.30",
    "G25.0",
    "G25.81",
    "G62.9",
    "G57.00",
    "G56.20",
    "G89.29",
    "F17.210",
    "F10.10",
    "F43.20",
    "F90.9",
    "F45.9",
    "F42.9",
    "G47.10",
    "G47.20",
    # R/I/A/B: Common Symptoms / Vascular / Minor Infections (8 clusters)
    "R05",
    "R06.02",
    "R07.9",
    "R10.9",
    "R10.13",
    "R19.7",
    "R11.10",
    "R12",
    "R42",
    "R53.83",
    "R50.9",
    "R00.2",
    "R00.1",
    "R60.0",
    "R21",
    "R20.2",
    "R55",
    "R30.0",
    "R31.9",
    "R35.1",
    "R63.4",
    "R63.5",
    "R73.03",
    "R04.0",
    "R41.3",
    "R59.0",
    "I83.90",
    "I87.2",
    "I95.1",
    "I95.9",
    "I49.3",
    "I34.0",
    "I35.0",
    "B35.1",
    "B35.4",
    "B37.0",
    "B02.9",
    "B00.1",
    "B07.9",
    "A09",
)

# Priority Tier 1: moderate-prevalence adult acute/chronic conditions placed in the
# Zipf tail (pos 4..10) so they appear at realistic ~0.2-1.5% 9-year prevalences.
_BG_TIER1_MODERATE_ICD10: tuple[str, ...] = (
    "G45.9",
    "I82.409",
    "I26.99",
    "N17.9",
    "I61.9",
    "I60.9",
    "I20.9",
    "I20.0",
    "I44.1",
    "I44.2",
    "I71.4",
    "G40.909",
    "G20",
    "G35",
    "G51.0",
    "G50.0",
    "D69.6",
    "D70.9",
    "E05.90",
    "E87.1",
    "E87.5",
    "E87.2",
    "K85.90",
    "K81.0",
    "K57.32",
    "K35.80",
    "K56.609",
    "K50.90",
    "K51.90",
    "K90.0",
    "M32.9",
    "M35.00",
    "M45.9",
    "M35.3",
    "M31.6",
    "J84.10",
    "J90",
    "J93.9",
    "J96.00",
    "F31.9",
    "F20.9",
    "L97.909",
    "L98.499",
    "N04.9",
    "N11.9",
    "H34.8190",
)


@dataclass(frozen=True, slots=True)
class CompiledAthenaSummary:
    """Summary metadata produced by ``compile_athena``."""

    out_dir: Path
    concept_count: int
    ancestor_count: int
    relationship_count: int
    leaf_mappings_count: int
    background_concepts_count: int
    drug_leaf_mappings_count: int = 0


def _validate_compile_limits(
    *,
    max_leaves_per_anchor: int,
    max_background_concepts: int,
    max_drug_leaves_per_ingredient: int,
) -> None:
    if isinstance(max_leaves_per_anchor, bool) or max_leaves_per_anchor < 1:
        raise VocabularyError(f"max_leaves_per_anchor must be >= 1, got {max_leaves_per_anchor}")
    if isinstance(max_background_concepts, bool) or max_background_concepts < 1:
        raise VocabularyError(
            f"max_background_concepts must be >= 1, got {max_background_concepts}"
        )
    if isinstance(max_drug_leaves_per_ingredient, bool) or max_drug_leaves_per_ingredient < 1:
        raise VocabularyError(
            f"max_drug_leaves_per_ingredient must be >= 1, got {max_drug_leaves_per_ingredient}"
        )


def _find_athena_csvs(source_dir: Path) -> dict[str, Path]:
    """Locate Athena vocabulary CSV files case-insensitively inside ``source_dir``."""
    found: dict[str, Path] = {}
    all_names = set(_REQUIRED_ATHENA_TABLES) | set(_OPTIONAL_ATHENA_TABLES)
    for item in sorted(source_dir.rglob("*.csv")):
        stem = item.stem.lower()
        if stem in all_names:
            if stem in found:
                raise VocabularyError(
                    f"Duplicate Athena CSV for table '{stem}': {found[stem]} and {item}"
                )
            found[stem] = item
    missing = [t for t in _REQUIRED_ATHENA_TABLES if t not in found]
    if missing:
        raise VocabularyError(
            f"Athena source {source_dir} is missing required CSV file(s): "
            + ", ".join(f"{m.upper()}.csv" for m in missing)
        )
    return found


def _read_athena_csv_sql(csv_path: Path, columns_spec: str) -> str:
    """Return a DuckDB ``read_csv`` clause tailored to standard Athena TSV files."""
    return (
        f"read_csv({_sql_path(csv_path)}, "
        "delim='\\t', header=true, quote='', escape='', "
        "nullstr='', strict_mode=false, ignore_errors=false, "
        f"columns={columns_spec})"
    )


def _parse_date_expr(col: str) -> str:
    """Parse either Athena compact ``YYYYMMDD`` or ISO ``YYYY-MM-DD`` dates safely."""
    return (
        f"COALESCE(TRY_STRPTIME(CAST({col} AS VARCHAR), '%Y%m%d')::DATE, TRY_CAST({col} AS DATE))"
    )


def _icd10_source_ctes_sql(c_out: Path, cr_out: Path) -> str:
    """Return active 1:1 non-obstetric/non-perinatal/non-congenital ICD-10-CM ranking CTEs."""
    return textwrap.dedent(
        f"""\
        icd10_scored AS (
            SELECT
                cr.concept_id_2 AS target_id,
                src.concept_id AS icd_id,
                src.concept_code AS icd_code,
                COUNT(*) OVER (PARTITION BY cr.concept_id_1) AS target_cnt,
                CASE
                    WHEN lower(src.concept_name) LIKE '%without complication%'
                      OR lower(src.concept_name) LIKE '%unspecified%'
                    THEN 0 ELSE 1
                END AS pref_rank,
                length(src.concept_code) AS code_len
            FROM read_parquet({_sql_path(cr_out)}) cr
            JOIN read_parquet({_sql_path(c_out)}) src
              ON src.concept_id = cr.concept_id_1
            WHERE cr.relationship_id = 'Maps to'
              AND cr.invalid_reason IS NULL
              AND src.vocabulary_id = 'ICD10CM'
              AND src.invalid_reason IS NULL
              AND NOT (
                  src.concept_code LIKE 'O%'
                  OR src.concept_code LIKE 'P%'
                  OR src.concept_code LIKE 'Q%'
              )
              AND NOT regexp_matches(lower(src.concept_name), {_SEX_PREGNANCY_REGEX})
        ),
        src_icd10 AS (
            SELECT
                target_id,
                FIRST(icd_id ORDER BY target_cnt, pref_rank, code_len, icd_id) AS icd10_id,
                FIRST(icd_code ORDER BY target_cnt, pref_rank, code_len, icd_id)
                    AS icd10_code
            FROM icd10_scored
            GROUP BY target_id
        )"""
    )


def _icd9_source_ctes_sql(c_out: Path, cr_out: Path) -> str:
    """Return active 1:1 non-obstetric/non-perinatal/non-congenital ICD-9-CM ranking CTEs."""
    return textwrap.dedent(
        f"""\
        icd9_scored AS (
            SELECT
                cr.concept_id_2 AS target_id,
                src.concept_id AS icd_id,
                src.concept_code AS icd_code,
                COUNT(*) OVER (PARTITION BY cr.concept_id_1) AS target_cnt,
                CASE
                    WHEN lower(src.concept_name) LIKE '%without mention%'
                      OR lower(src.concept_name) LIKE '%unspecified%'
                    THEN 0 ELSE 1
                END AS pref_rank,
                length(src.concept_code) AS code_len
            FROM read_parquet({_sql_path(cr_out)}) cr
            JOIN read_parquet({_sql_path(c_out)}) src
              ON src.concept_id = cr.concept_id_1
            WHERE cr.relationship_id = 'Maps to'
              AND cr.invalid_reason IS NULL
              AND src.vocabulary_id = 'ICD9CM'
              AND src.invalid_reason IS NULL
              AND NOT regexp_matches(
                  src.concept_code, '^(6[3-7][0-9]|7[4-7][0-9]|V2[2-478])'
              )
              AND NOT regexp_matches(lower(src.concept_name), {_SEX_PREGNANCY_REGEX})
        ),
        src_icd9 AS (
            SELECT
                target_id,
                FIRST(icd_id ORDER BY target_cnt, pref_rank, code_len, icd_id) AS icd9_id,
                FIRST(icd_code ORDER BY target_cnt, pref_rank, code_len, icd_id)
                    AS icd9_code
            FROM icd9_scored
            GROUP BY target_id
        )"""
    )


def _build_athena_compile_statements(
    csv_map: dict[str, Path],
    dst_dir: Path,
    *,
    max_leaves_per_anchor: int,
    max_background_concepts: int,
    max_drug_leaves_per_ingredient: int,
) -> list[str]:
    """Build the exact ordered DuckDB SQL statements that compile Athena CSVs to Parquet."""
    stmts: list[str] = []

    # 1. concept
    c_csv = _read_athena_csv_sql(
        csv_map["concept"],
        "{'concept_id': 'INTEGER', 'concept_name': 'VARCHAR', 'domain_id': 'VARCHAR', "
        "'vocabulary_id': 'VARCHAR', 'concept_class_id': 'VARCHAR', "
        "'standard_concept': 'VARCHAR', 'concept_code': 'VARCHAR', "
        "'valid_start_date': 'VARCHAR', 'valid_end_date': 'VARCHAR', "
        "'invalid_reason': 'VARCHAR'}",
    )
    c_out = dst_dir / "concept.parquet"
    stmts.append(
        textwrap.dedent(
            f"""\
            COPY (
                SELECT
                    concept_id::INTEGER AS concept_id,
                    concept_name::VARCHAR AS concept_name,
                    domain_id::VARCHAR AS domain_id,
                    vocabulary_id::VARCHAR AS vocabulary_id,
                    concept_class_id::VARCHAR AS concept_class_id,
                    NULLIF(standard_concept, '')::VARCHAR AS standard_concept,
                    concept_code::VARCHAR AS concept_code,
                    {_parse_date_expr("valid_start_date")} AS valid_start_date,
                    {_parse_date_expr("valid_end_date")} AS valid_end_date,
                    NULLIF(invalid_reason, '')::VARCHAR AS invalid_reason
                FROM {c_csv}
            ) TO {_sql_path(c_out)} (FORMAT PARQUET, COMPRESSION ZSTD)"""
        )
    )

    # 2. vocabulary
    v_csv = _read_athena_csv_sql(
        csv_map["vocabulary"],
        "{'vocabulary_id': 'VARCHAR', 'vocabulary_name': 'VARCHAR', "
        "'vocabulary_reference': 'VARCHAR', 'vocabulary_version': 'VARCHAR', "
        "'vocabulary_concept_id': 'INTEGER'}",
    )
    stmts.append(
        f"COPY (SELECT * FROM {v_csv}) TO {_sql_path(dst_dir / 'vocabulary.parquet')} "
        "(FORMAT PARQUET, COMPRESSION ZSTD)"
    )

    # 3. domain
    d_csv = _read_athena_csv_sql(
        csv_map["domain"],
        "{'domain_id': 'VARCHAR', 'domain_name': 'VARCHAR', 'domain_concept_id': 'INTEGER'}",
    )
    stmts.append(
        f"COPY (SELECT * FROM {d_csv}) TO {_sql_path(dst_dir / 'domain.parquet')} "
        "(FORMAT PARQUET, COMPRESSION ZSTD)"
    )

    # 4. concept_class
    cc_csv = _read_athena_csv_sql(
        csv_map["concept_class"],
        "{'concept_class_id': 'VARCHAR', 'concept_class_name': 'VARCHAR', "
        "'concept_class_concept_id': 'INTEGER'}",
    )
    stmts.append(
        f"COPY (SELECT * FROM {cc_csv}) TO {_sql_path(dst_dir / 'concept_class.parquet')} "
        "(FORMAT PARQUET, COMPRESSION ZSTD)"
    )

    # 5. relationship
    r_csv = _read_athena_csv_sql(
        csv_map["relationship"],
        "{'relationship_id': 'VARCHAR', 'relationship_name': 'VARCHAR', "
        "'is_hierarchical': 'VARCHAR', 'defines_ancestry': 'VARCHAR', "
        "'reverse_relationship_id': 'VARCHAR', 'relationship_concept_id': 'INTEGER'}",
    )
    stmts.append(
        f"COPY (SELECT * FROM {r_csv}) TO {_sql_path(dst_dir / 'relationship.parquet')} "
        "(FORMAT PARQUET, COMPRESSION ZSTD)"
    )

    # 6. concept_relationship
    cr_csv = _read_athena_csv_sql(
        csv_map["concept_relationship"],
        "{'concept_id_1': 'INTEGER', 'concept_id_2': 'INTEGER', "
        "'relationship_id': 'VARCHAR', 'valid_start_date': 'VARCHAR', "
        "'valid_end_date': 'VARCHAR', 'invalid_reason': 'VARCHAR'}",
    )
    cr_out = dst_dir / "concept_relationship.parquet"
    stmts.append(
        textwrap.dedent(
            f"""\
            COPY (
                SELECT
                    concept_id_1::INTEGER AS concept_id_1,
                    concept_id_2::INTEGER AS concept_id_2,
                    relationship_id::VARCHAR AS relationship_id,
                    {_parse_date_expr("valid_start_date")} AS valid_start_date,
                    {_parse_date_expr("valid_end_date")} AS valid_end_date,
                    NULLIF(invalid_reason, '')::VARCHAR AS invalid_reason
                FROM {cr_csv}
            ) TO {_sql_path(cr_out)} (FORMAT PARQUET, COMPRESSION ZSTD)"""
        )
    )

    # 7. concept_ancestor
    ca_csv = _read_athena_csv_sql(
        csv_map["concept_ancestor"],
        "{'ancestor_concept_id': 'INTEGER', 'descendant_concept_id': 'INTEGER', "
        "'min_levels_of_separation': 'INTEGER', 'max_levels_of_separation': 'INTEGER'}",
    )
    ca_out = dst_dir / "concept_ancestor.parquet"
    stmts.append(
        f"COPY (SELECT * FROM {ca_csv}) TO {_sql_path(ca_out)} (FORMAT PARQUET, COMPRESSION ZSTD)"
    )

    # 8. concept_synonym (optional -> empty schema-valid table if omitted)
    cs_out = dst_dir / "concept_synonym.parquet"
    if "concept_synonym" in csv_map:
        cs_csv = _read_athena_csv_sql(
            csv_map["concept_synonym"],
            "{'concept_id': 'INTEGER', 'concept_synonym_name': 'VARCHAR', "
            "'language_concept_id': 'INTEGER'}",
        )
        stmts.append(
            f"COPY (SELECT * FROM {cs_csv}) TO {_sql_path(cs_out)} "
            "(FORMAT PARQUET, COMPRESSION ZSTD)"
        )
    else:
        stmts.append(
            textwrap.dedent(
                f"""\
                COPY (
                    SELECT
                        CAST(NULL AS INTEGER) AS concept_id,
                        CAST(NULL AS VARCHAR) AS concept_synonym_name,
                        CAST(NULL AS INTEGER) AS language_concept_id
                    WHERE 1 = 0
                ) TO {_sql_path(cs_out)} (FORMAT PARQUET, COMPRESSION ZSTD)"""
            )
        )

    # 9. drug_strength (optional -> empty schema-valid table if omitted)
    ds_out = dst_dir / "drug_strength.parquet"
    if "drug_strength" in csv_map:
        ds_csv = _read_athena_csv_sql(
            csv_map["drug_strength"],
            "{'drug_concept_id': 'INTEGER', 'ingredient_concept_id': 'INTEGER', "
            "'amount_value': 'DOUBLE', 'amount_unit_concept_id': 'INTEGER', "
            "'numerator_value': 'DOUBLE', 'numerator_unit_concept_id': 'INTEGER', "
            "'denominator_value': 'DOUBLE', 'denominator_unit_concept_id': 'INTEGER', "
            "'box_size': 'INTEGER', 'valid_start_date': 'VARCHAR', "
            "'valid_end_date': 'VARCHAR', 'invalid_reason': 'VARCHAR'}",
        )
        stmts.append(
            textwrap.dedent(
                f"""\
                COPY (
                    SELECT
                        drug_concept_id::INTEGER AS drug_concept_id,
                        ingredient_concept_id::INTEGER AS ingredient_concept_id,
                        amount_value::DOUBLE AS amount_value,
                        amount_unit_concept_id::INTEGER AS amount_unit_concept_id,
                        numerator_value::DOUBLE AS numerator_value,
                        numerator_unit_concept_id::INTEGER AS numerator_unit_concept_id,
                        denominator_value::DOUBLE AS denominator_value,
                        denominator_unit_concept_id::INTEGER AS denominator_unit_concept_id,
                        box_size::INTEGER AS box_size,
                        {_parse_date_expr("valid_start_date")} AS valid_start_date,
                        {_parse_date_expr("valid_end_date")} AS valid_end_date,
                        NULLIF(invalid_reason, '')::VARCHAR AS invalid_reason
                    FROM {ds_csv}
                ) TO {_sql_path(ds_out)} (FORMAT PARQUET, COMPRESSION ZSTD)"""
            )
        )
    else:
        stmts.append(
            textwrap.dedent(
                f"""\
                COPY (
                    SELECT
                        CAST(NULL AS INTEGER) AS drug_concept_id,
                        CAST(NULL AS INTEGER) AS ingredient_concept_id,
                        CAST(NULL AS DOUBLE) AS amount_value,
                        CAST(NULL AS INTEGER) AS amount_unit_concept_id,
                        CAST(NULL AS DOUBLE) AS numerator_value,
                        CAST(NULL AS INTEGER) AS numerator_unit_concept_id,
                        CAST(NULL AS DOUBLE) AS denominator_value,
                        CAST(NULL AS INTEGER) AS denominator_unit_concept_id,
                        CAST(NULL AS INTEGER) AS box_size,
                        CAST(NULL AS DATE) AS valid_start_date,
                        CAST(NULL AS DATE) AS valid_end_date,
                        CAST(NULL AS VARCHAR) AS invalid_reason
                    WHERE 1 = 0
                ) TO {_sql_path(ds_out)} (FORMAT PARQUET, COMPRESSION ZSTD)"""
            )
        )

    # 10. pack_content (OMOP CDM v5.5 optional -> empty schema-valid table if omitted)
    pc_out = dst_dir / "pack_content.parquet"
    if "pack_content" in csv_map:
        pc_csv = _read_athena_csv_sql(
            csv_map["pack_content"],
            "{'pack_concept_id': 'INTEGER', 'drug_concept_id': 'INTEGER', "
            "'amount': 'INTEGER', 'box_size': 'INTEGER'}",
        )
        stmts.append(
            f"COPY (SELECT * FROM {pc_csv}) TO {_sql_path(pc_out)} "
            "(FORMAT PARQUET, COMPRESSION ZSTD)"
        )
    else:
        stmts.append(
            textwrap.dedent(
                f"""\
                COPY (
                    SELECT
                        CAST(NULL AS INTEGER) AS pack_concept_id,
                        CAST(NULL AS INTEGER) AS drug_concept_id,
                        CAST(NULL AS INTEGER) AS amount,
                        CAST(NULL AS INTEGER) AS box_size
                    WHERE 1 = 0
                ) TO {_sql_path(pc_out)} (FORMAT PARQUET, COMPRESSION ZSTD)"""
            )
        )

    # 11. concept_metadata (OMOP CDM v5.5 optional -> empty schema-valid table if omitted)
    cm_out = dst_dir / "concept_metadata.parquet"
    if "concept_metadata" in csv_map:
        cm_csv = _read_athena_csv_sql(
            csv_map["concept_metadata"],
            "{'concept_id': 'INTEGER', 'concept_category': 'VARCHAR', 'reuse_status': 'VARCHAR'}",
        )
        stmts.append(
            f"COPY (SELECT * FROM {cm_csv}) TO {_sql_path(cm_out)} "
            "(FORMAT PARQUET, COMPRESSION ZSTD)"
        )
    else:
        stmts.append(
            textwrap.dedent(
                f"""\
                COPY (
                    SELECT
                        CAST(NULL AS INTEGER) AS concept_id,
                        CAST(NULL AS VARCHAR) AS concept_category,
                        CAST(NULL AS VARCHAR) AS reuse_status
                    WHERE 1 = 0
                ) TO {_sql_path(cm_out)} (FORMAT PARQUET, COMPRESSION ZSTD)"""
            )
        )

    # 12. concept_relationship_metadata (OMOP CDM v5.5 optional)
    crm_out = dst_dir / "concept_relationship_metadata.parquet"
    if "concept_relationship_metadata" in csv_map:
        crm_csv = _read_athena_csv_sql(
            csv_map["concept_relationship_metadata"],
            "{'concept_id_1': 'INTEGER', 'concept_id_2': 'INTEGER', "
            "'relationship_id': 'VARCHAR', 'relationship_predicate_id': 'VARCHAR', "
            "'relationship_group': 'INTEGER', 'mapping_source': 'VARCHAR', "
            "'confidence': 'DOUBLE', 'mapping_tool': 'VARCHAR', "
            "'mapper': 'VARCHAR', 'reviewer': 'VARCHAR'}",
        )
        stmts.append(
            f"COPY (SELECT * FROM {crm_csv}) TO {_sql_path(crm_out)} "
            "(FORMAT PARQUET, COMPRESSION ZSTD)"
        )
    else:
        stmts.append(
            textwrap.dedent(
                f"""\
                COPY (
                    SELECT
                        CAST(NULL AS INTEGER) AS concept_id_1,
                        CAST(NULL AS INTEGER) AS concept_id_2,
                        CAST(NULL AS VARCHAR) AS relationship_id,
                        CAST(NULL AS VARCHAR) AS relationship_predicate_id,
                        CAST(NULL AS INTEGER) AS relationship_group,
                        CAST(NULL AS VARCHAR) AS mapping_source,
                        CAST(NULL AS DOUBLE) AS confidence,
                        CAST(NULL AS VARCHAR) AS mapping_tool,
                        CAST(NULL AS VARCHAR) AS mapper,
                        CAST(NULL AS VARCHAR) AS reviewer
                    WHERE 1 = 0
                ) TO {_sql_path(crm_out)} (FORMAT PARQUET, COMPRESSION ZSTD)"""
            )
        )

    # Build compact Rust scattering indices directly from the compiled Parquet tables
    anchors_sql = ", ".join(str(c) for c in PATHWAY_ANCHOR_CONDITIONS)
    nc_ids_sql = ", ".join(str(c) for c in _NEGATIVE_CONTROL_IDS)
    excluded_roots_sql = ", ".join(
        str(c) for c in (*PATHWAY_ANCHOR_CONDITIONS, *_NEGATIVE_CONTROL_IDS)
    )
    drug_ings_sql = ", ".join(str(c) for c in PATHWAY_DRUG_INGREDIENTS)
    icd10_ctes = textwrap.indent(_icd10_source_ctes_sql(c_out, cr_out), "    ")
    icd9_ctes = textwrap.indent(_icd9_source_ctes_sql(c_out, cr_out), "    ")

    # 13. Condition leaf scattering index (includes `sep` = min_levels_of_separation)
    # Prevent cross-contamination & implausible coding in leaf scattering:
    # 1. Exclude ALL descendants of any Negative Control anchor.
    # 2. For each anchor `a`, exclude descendants of any *other* pathway anchor `a2`.
    # 3. Exclude obstetric/sex-specific/congenital subtrees + lexical matches (`sep > 0`).
    # 4. Prefer active, single-target (1:1), unspecified/general ICD source codes over
    #    arbitrary MIN(concept_id) (which could pick severe complication codes like E11.1).
    leaf_out = dst_dir / LEAF_INDEX_FILENAME
    stmts.append(
        "\n".join(
            [
                "COPY (",
                "    WITH",
                f"{icd10_ctes},",
                f"{icd9_ctes},",
                textwrap.dedent(
                    f"""\
                        nc_descendants AS (
                            SELECT DISTINCT descendant_concept_id AS cid
                            FROM read_parquet({_sql_path(ca_out)})
                            WHERE ancestor_concept_id IN ({nc_ids_sql})
                            UNION
                            SELECT UNNEST([{nc_ids_sql}])::INTEGER AS cid
                        ),
                        restricted_descendants AS (
                            SELECT DISTINCT descendant_concept_id AS cid
                            FROM read_parquet({_sql_path(ca_out)})
                            WHERE ancestor_concept_id IN ({_RESTRICTED_ROOTS_SQL})
                            UNION
                            SELECT UNNEST([{_RESTRICTED_ROOTS_SQL}])::INTEGER AS cid
                        ),
                        anchor_descendants AS (
                            SELECT DISTINCT
                                ancestor_concept_id AS other_anchor,
                                descendant_concept_id AS cid
                            FROM read_parquet({_sql_path(ca_out)})
                            WHERE ancestor_concept_id IN ({anchors_sql})
                        ),
                        ranked AS (
                            SELECT
                                ca.ancestor_concept_id AS anchor_concept_id,
                                ca.descendant_concept_id AS leaf_concept_id,
                                ca.min_levels_of_separation AS sep,
                                COALESCE(i10.icd10_id, 0)::INTEGER AS icd10_concept_id,
                                COALESCE(i10.icd10_code, '')::VARCHAR AS icd10_code,
                                COALESCE(i9.icd9_id, 0)::INTEGER AS icd9_concept_id,
                                COALESCE(i9.icd9_code, '')::VARCHAR AS icd9_code,
                                ROW_NUMBER() OVER (
                                    PARTITION BY ca.ancestor_concept_id
                                    ORDER BY
                                        ca.min_levels_of_separation ASC,
                                        CASE
                                            WHEN i10.icd10_code = 'I10'
                                                 OR i10.icd10_code LIKE '%.9%'
                                            THEN 0
                                            WHEN i10.icd10_code IS NOT NULL THEN 1
                                            ELSE 2
                                        END ASC,
                                        length(leaf.concept_name) ASC,
                                        ca.descendant_concept_id ASC
                                ) AS rn
                            FROM read_parquet({_sql_path(ca_out)}) ca
                            JOIN read_parquet({_sql_path(c_out)}) leaf
                              ON leaf.concept_id = ca.descendant_concept_id
                            LEFT JOIN src_icd10 i10 ON i10.target_id = ca.descendant_concept_id
                            LEFT JOIN src_icd9 i9 ON i9.target_id = ca.descendant_concept_id
                            LEFT JOIN nc_descendants ncd ON ncd.cid = ca.descendant_concept_id
                            LEFT JOIN restricted_descendants rsd
                              ON rsd.cid = ca.descendant_concept_id
                            WHERE ca.ancestor_concept_id IN ({anchors_sql})
                              AND ca.min_levels_of_separation <= 3
                              AND leaf.standard_concept = 'S'
                              AND leaf.domain_id = 'Condition'
                              AND leaf.invalid_reason IS NULL
                              AND ncd.cid IS NULL
                              AND (
                                  ca.min_levels_of_separation = 0
                                  OR (
                                      rsd.cid IS NULL
                                      AND NOT EXISTS (
                                          SELECT 1
                                          FROM anchor_descendants ad
                                          WHERE ad.cid = ca.descendant_concept_id
                                            AND ad.other_anchor != ca.ancestor_concept_id
                                      )
                                      AND NOT regexp_matches(
                                          lower(leaf.concept_name), {_SEX_PREGNANCY_REGEX}
                                      )
                                      AND NOT regexp_matches(
                                          lower(leaf.concept_name), {_LEAF_EXCLUDE_REGEX}
                                      )
                                  )
                              )
                        )
                        SELECT
                            anchor_concept_id::INTEGER AS anchor_concept_id,
                            leaf_concept_id::INTEGER AS leaf_concept_id,
                            icd10_concept_id,
                            icd10_code,
                            icd9_concept_id,
                            icd9_code,
                            CASE
                                WHEN sep = 0 THEN 6.0
                                WHEN icd10_code != '' THEN (1.0 / (1.0 + sep::DOUBLE))
                                ELSE (0.05 / (1.0 + sep::DOUBLE))
                            END::DOUBLE AS weight,
                            sep::INTEGER AS sep
                        FROM ranked
                        WHERE rn <= {int(max_leaves_per_anchor)}
                        ORDER BY anchor_concept_id, rn"""
                ),
                f") TO {_sql_path(leaf_out)} (FORMAT PARQUET, COMPRESSION ZSTD)",
            ]
        )
    )

    # 14. Background condition cloud (with active 1:1 non-obstetric ICD-10-CM & ICD-9-CM codes)
    # Exclude ALL descendants AND ancestors of pathway anchors & negative controls plus
    # obstetric/sex-specific/congenital/transplant/external-cause subtrees, ICD-10 chapters,
    # and lexical terms so random background codes never contaminate target outcomes, risk
    # scores, negative controls, sex-concordance checks, or DQD checks. Order clinically:
    # Tier 0 (common adult outpatient diagnoses -> core cluster slots pos 0..3),
    # Tier 1 (moderate-prevalence adult conditions -> Zipf tail pos 4..10),
    # Tier 2 (remaining clean adult ICD-10-mapped SNOMED conditions).
    bg_out = dst_dir / BACKGROUND_CLOUD_FILENAME
    bg_tier0_sql = ", ".join(f"'{code}'" for code in _BG_TIER0_COMMON_ICD10)
    bg_tier1_sql = ", ".join(f"'{code}'" for code in _BG_TIER1_MODERATE_ICD10)
    stmts.append(
        "\n".join(
            [
                "COPY (",
                "    WITH",
                f"{icd10_ctes},",
                f"{icd9_ctes},",
                textwrap.dedent(
                    f"""\
                        excluded_concepts AS (
                            SELECT DISTINCT descendant_concept_id AS cid
                            FROM read_parquet({_sql_path(ca_out)})
                            WHERE ancestor_concept_id IN (
                                {excluded_roots_sql}, {_RESTRICTED_ROOTS_SQL}
                            )
                            UNION
                            SELECT DISTINCT ancestor_concept_id AS cid
                            FROM read_parquet({_sql_path(ca_out)})
                            WHERE descendant_concept_id IN ({excluded_roots_sql})
                            UNION
                            SELECT UNNEST(
                                [{excluded_roots_sql}, {_RESTRICTED_ROOTS_SQL}, 441840]
                            )::INTEGER AS cid
                        ),
                        bg_forbidden_icd10 AS (
                            SELECT DISTINCT cr.concept_id_2 AS cid
                            FROM read_parquet({_sql_path(cr_out)}) cr
                            JOIN read_parquet({_sql_path(c_out)}) src
                              ON src.concept_id = cr.concept_id_1
                            WHERE cr.relationship_id = 'Maps to'
                              AND cr.invalid_reason IS NULL
                              AND src.vocabulary_id = 'ICD10CM'
                              AND src.invalid_reason IS NULL
                              AND regexp_matches(src.concept_code, {_BG_FORBIDDEN_ICD10_REGEX})
                        ),
                        bg_priority AS (
                            SELECT
                                cr.concept_id_2 AS cid,
                                MIN(
                                    CASE
                                        WHEN src.concept_code IN ({bg_tier0_sql}) THEN 0
                                        WHEN src.concept_code IN ({bg_tier1_sql}) THEN 1
                                        ELSE 2
                                    END
                                ) AS tier
                            FROM read_parquet({_sql_path(cr_out)}) cr
                            JOIN read_parquet({_sql_path(c_out)}) src
                              ON src.concept_id = cr.concept_id_1
                            WHERE cr.relationship_id = 'Maps to'
                              AND cr.invalid_reason IS NULL
                              AND src.vocabulary_id = 'ICD10CM'
                              AND src.invalid_reason IS NULL
                              AND src.concept_code IN ({bg_tier0_sql}, {bg_tier1_sql})
                            GROUP BY cr.concept_id_2
                        )
                        SELECT
                            c.concept_id::INTEGER AS concept_id,
                            COALESCE(i10.icd10_id, 0)::INTEGER AS icd10_concept_id,
                            COALESCE(i10.icd10_code, '')::VARCHAR AS icd10_code,
                            COALESCE(i9.icd9_id, 0)::INTEGER AS icd9_concept_id,
                            COALESCE(i9.icd9_code, '')::VARCHAR AS icd9_code
                        FROM read_parquet({_sql_path(c_out)}) c
                        LEFT JOIN src_icd10 i10 ON i10.target_id = c.concept_id
                        LEFT JOIN src_icd9 i9 ON i9.target_id = c.concept_id
                        LEFT JOIN excluded_concepts ex ON ex.cid = c.concept_id
                        LEFT JOIN bg_forbidden_icd10 fb ON fb.cid = c.concept_id
                        LEFT JOIN bg_priority bp ON bp.cid = c.concept_id
                        WHERE c.standard_concept = 'S'
                          AND c.domain_id = 'Condition'
                          AND c.vocabulary_id = 'SNOMED'
                          AND c.invalid_reason IS NULL
                          AND ex.cid IS NULL
                          AND fb.cid IS NULL
                          AND NOT regexp_matches(lower(c.concept_name), {_SEX_PREGNANCY_REGEX})
                          AND NOT regexp_matches(lower(c.concept_name), {_BG_EXCLUDE_REGEX})
                        ORDER BY
                            COALESCE(bp.tier, 2) ASC,
                            CASE
                                WHEN i10.icd10_code IS NOT NULL AND i10.icd10_code != ''
                                THEN 0 ELSE 1
                            END ASC,
                            CASE
                                WHEN COALESCE(bp.tier, 2) < 2
                                THEN length(c.concept_name) ELSE 0
                            END ASC,
                            c.concept_id ASC
                        LIMIT {int(max_background_concepts)}"""
                ),
                f") TO {_sql_path(bg_out)} (FORMAT PARQUET, COMPRESSION ZSTD)",
            ]
        )
    )

    # 15. Drug product scattering index (strictly single-ingredient active RxNorm Clinical Drugs)
    # When drug_strength.parquet is populated, restrict to drugs with
    # COUNT(DISTINCT ingredient_concept_id) = 1 matching the ancestor ingredient so single-agent
    # pathway prescriptions never scatter into fixed-dose combination products.
    drug_leaf_out = dst_dir / DRUG_LEAF_INDEX_FILENAME
    stmts.append(
        textwrap.dedent(
            f"""\
            COPY (
                WITH ds_meta AS (
                    SELECT COUNT(*) AS ds_rows
                    FROM read_parquet({_sql_path(ds_out)})
                    WHERE invalid_reason IS NULL
                ),
                single_ingredient_drugs AS (
                    SELECT
                        drug_concept_id,
                        MIN(ingredient_concept_id) AS only_ingredient_id
                    FROM read_parquet({_sql_path(ds_out)})
                    WHERE invalid_reason IS NULL
                    GROUP BY drug_concept_id
                    HAVING COUNT(DISTINCT ingredient_concept_id) = 1
                ),
                candidates AS (
                    SELECT
                        ca.ancestor_concept_id AS ingredient_concept_id,
                        drug.concept_id AS drug_concept_id,
                        drug.concept_class_id AS concept_class_id,
                        drug.concept_name AS concept_name,
                        CASE
                            WHEN regexp_matches(lower(drug.concept_name), {_RX_ORAL_SOLID_REGEX})
                                 AND NOT regexp_matches(
                                     lower(drug.concept_name), {_RX_ORAL_SPECIALTY_REGEX}
                                 )
                            THEN 0
                            WHEN regexp_matches(lower(drug.concept_name), {_RX_PAR_TOP_REGEX})
                            THEN 1
                            WHEN regexp_matches(
                                lower(drug.concept_name), {_RX_ORAL_SPECIALTY_REGEX}
                            )
                            THEN 2
                            WHEN regexp_matches(lower(drug.concept_name), {_RX_EXOTIC_FORM_REGEX})
                            THEN 4
                            ELSE 3
                        END AS form_tier
                    FROM read_parquet({_sql_path(ca_out)}) ca
                    JOIN read_parquet({_sql_path(c_out)}) drug
                      ON drug.concept_id = ca.descendant_concept_id
                    LEFT JOIN single_ingredient_drugs sid
                      ON sid.drug_concept_id = drug.concept_id
                    WHERE ca.ancestor_concept_id IN ({drug_ings_sql})
                      AND ca.descendant_concept_id != ca.ancestor_concept_id
                      AND drug.standard_concept = 'S'
                      AND drug.domain_id = 'Drug'
                      AND drug.vocabulary_id = 'RxNorm'
                      AND drug.concept_class_id IN (
                          'Clinical Drug',
                          'Clinical Drug Comp',
                          'Quant Clinical Drug'
                      )
                      AND drug.invalid_reason IS NULL
                      AND (
                          (SELECT ds_rows FROM ds_meta) = 0
                          OR (
                              sid.drug_concept_id IS NOT NULL
                              AND sid.only_ingredient_id = ca.ancestor_concept_id
                          )
                      )
                ),
                tiered AS (
                    SELECT
                        *,
                        MIN(form_tier) OVER (PARTITION BY ingredient_concept_id) AS best_tier
                    FROM candidates
                ),
                ranked AS (
                    SELECT
                        ingredient_concept_id,
                        drug_concept_id,
                        form_tier,
                        best_tier,
                        ROW_NUMBER() OVER (
                            PARTITION BY ingredient_concept_id
                            ORDER BY
                                form_tier ASC,
                                CASE concept_class_id
                                    WHEN 'Clinical Drug' THEN 0
                                    WHEN 'Quant Clinical Drug' THEN 1
                                    ELSE 2
                                END ASC,
                                length(concept_name) ASC,
                                drug_concept_id ASC
                        ) AS rn
                    FROM tiered
                    WHERE form_tier <= LEAST(best_tier + 1, 2)
                       OR form_tier = best_tier
                )
                SELECT
                    ingredient_concept_id::INTEGER AS ingredient_concept_id,
                    drug_concept_id::INTEGER AS drug_concept_id,
                    CASE
                        WHEN form_tier = best_tier THEN 4.0 / (1.0 + rn::DOUBLE)
                        ELSE 1.0 / (1.0 + rn::DOUBLE)
                    END::DOUBLE AS weight
                FROM ranked
                WHERE rn <= {int(max_drug_leaves_per_ingredient)}
                ORDER BY ingredient_concept_id, rn
            ) TO {_sql_path(drug_leaf_out)} (FORMAT PARQUET, COMPRESSION ZSTD)"""
        )
    )

    # 16. Core 25 negative-control source mapping index (active 1:1 ICD-10-CM & ICD-9-CM codes)
    # Core negative controls are excluded from `_omopsim_background_cloud.parquet`, so indexing
    # their source mappings explicitly ensures Tier-1 Athena never leaves them UNMAPPED.
    nc_index_out = dst_dir / NC_INDEX_FILENAME
    stmts.append(
        "\n".join(
            [
                "COPY (",
                "    WITH",
                f"{icd10_ctes},",
                f"{icd9_ctes}",
                textwrap.dedent(
                    f"""\
                        SELECT
                            c.concept_id::INTEGER AS concept_id,
                            COALESCE(i10.icd10_id, 0)::INTEGER AS icd10_concept_id,
                            COALESCE(i10.icd10_code, '')::VARCHAR AS icd10_code,
                            COALESCE(i9.icd9_id, 0)::INTEGER AS icd9_concept_id,
                            COALESCE(i9.icd9_code, '')::VARCHAR AS icd9_code
                        FROM read_parquet({_sql_path(c_out)}) c
                        LEFT JOIN src_icd10 i10 ON i10.target_id = c.concept_id
                        LEFT JOIN src_icd9 i9 ON i9.target_id = c.concept_id
                        WHERE c.concept_id IN ({nc_ids_sql})
                          AND c.standard_concept = 'S'
                          AND c.domain_id = 'Condition'
                          AND c.invalid_reason IS NULL
                        ORDER BY c.concept_id"""
                ),
                f") TO {_sql_path(nc_index_out)} (FORMAT PARQUET, COMPRESSION ZSTD)",
            ]
        )
    )

    return stmts


def export_athena_compile_sql(
    source_dir: str | Path,
    out_dir: str | Path,
    *,
    max_leaves_per_anchor: int = 24,
    max_background_concepts: int = 25_000,
    max_drug_leaves_per_ingredient: int = 12,
) -> str:
    """Return the exact standalone DuckDB SQL script executed by ``compile_athena``.

    When ``source_dir`` exists on disk as a directory, discovers the exact Athena
    CSV files present (case-insensitively, including optional v5.4/v5.5 tables).
    When ``source_dir`` does not exist yet, emits a canonical template SQL script
    referencing ``CONCEPT.csv``, ``CONCEPT_ANCESTOR.csv``, ``DRUG_STRENGTH.csv``,
    etc. under ``source_dir`` for standalone DuckDB CLI or R execution.

    Args:
        source_dir: Directory containing extracted Athena TSV ``.csv`` files (or
            a target template directory path).
        out_dir: Destination directory for the compiled OMOP Parquet tables and
            Rust scattering indices.
        max_leaves_per_anchor: Maximum standard SNOMED leaf descendants kept per
            clinical pathway anchor in ``_omopsim_leaf_index.parquet``.
        max_background_concepts: Maximum standard non-pathway SNOMED conditions
            indexed in ``_omopsim_background_cloud.parquet``.
        max_drug_leaves_per_ingredient: Maximum single-ingredient active RxNorm
            clinical drug products kept per ingredient in
            ``_omopsim_drug_leaf_index.parquet``.

    Returns:
        Multi-statement DuckDB SQL script terminated with semicolons.
    """
    _validate_compile_limits(
        max_leaves_per_anchor=max_leaves_per_anchor,
        max_background_concepts=max_background_concepts,
        max_drug_leaves_per_ingredient=max_drug_leaves_per_ingredient,
    )
    src_path = Path(source_dir)
    dst_dir = Path(out_dir)

    if src_path.is_file():
        raise VocabularyError(
            "export_athena_compile_sql requires an extracted Athena CSV directory, "
            f"not a file: {src_path}"
        )
    if src_path.is_dir():
        csv_map = _find_athena_csvs(src_path)
    else:
        csv_map = {
            tbl: src_path / f"{tbl.upper()}.csv"
            for tbl in (*_REQUIRED_ATHENA_TABLES, *_DEFAULT_TEMPLATE_OPTIONAL_TABLES)
        }

    stmts = _build_athena_compile_statements(
        csv_map,
        dst_dir,
        max_leaves_per_anchor=max_leaves_per_anchor,
        max_background_concepts=max_background_concepts,
        max_drug_leaves_per_ingredient=max_drug_leaves_per_ingredient,
    )
    header = (
        "-- omopsim Tier-1 Athena -> OMOP CDM Parquet & scattering index compiler (DuckDB SQL)\n"
    )
    return header + ";\n\n".join(stmts) + ";\n"


def compile_athena(
    source: str | Path,
    out_dir: str | Path,
    *,
    max_leaves_per_anchor: int = 24,
    max_background_concepts: int = 25_000,
    max_drug_leaves_per_ingredient: int = 12,
) -> CompiledAthenaSummary:
    """Compile an Athena ``.zip`` or CSV directory into typed OMOP v5.4 Parquet + Rust indices.

    Args:
        source: Path to an Athena ``.zip`` archive or extracted directory containing
            ``CONCEPT.csv``, ``CONCEPT_ANCESTOR.csv``, ``CONCEPT_RELATIONSHIP.csv``, etc.
        out_dir: Destination directory for the compiled Parquet vocabulary cache.
        max_leaves_per_anchor: Maximum standard SNOMED leaf descendants kept per clinical
            pathway anchor in ``_omopsim_leaf_index.parquet``.
        max_background_concepts: Maximum standard non-pathway SNOMED conditions indexed for
            the Zipf background code cloud in ``_omopsim_background_cloud.parquet``.
        max_drug_leaves_per_ingredient: Maximum single-ingredient active RxNorm clinical
            drug products kept per Layer-1 ingredient in ``_omopsim_drug_leaf_index.parquet``.

    Returns:
        ``CompiledAthenaSummary`` with row counts and output path.
    """
    _validate_compile_limits(
        max_leaves_per_anchor=max_leaves_per_anchor,
        max_background_concepts=max_background_concepts,
        max_drug_leaves_per_ingredient=max_drug_leaves_per_ingredient,
    )
    src_path = Path(source)
    dst_dir = Path(out_dir)
    if not src_path.exists():
        raise VocabularyError(f"Athena vocabulary source does not exist: {src_path}")

    dst_dir.mkdir(parents=True, exist_ok=True)

    # Extract multi-GB Athena archives under dst_dir rather than RAM-backed /tmp
    with tempfile.TemporaryDirectory(prefix=".omopsim_athena_", dir=dst_dir) as tmp:
        if src_path.is_file():
            if not zipfile.is_zipfile(src_path):
                raise VocabularyError(
                    f"Athena file source must be a .zip archive or directory, got: {src_path}"
                )
            extract_dir = Path(tmp) / "extracted"
            extract_dir.mkdir(parents=True, exist_ok=True)
            needed = {f"{t}.csv" for t in (_REQUIRED_ATHENA_TABLES + _OPTIONAL_ATHENA_TABLES)}
            seen_bases: set[str] = set()
            with zipfile.ZipFile(src_path) as zf:
                for member in zf.infolist():
                    if member.is_dir():
                        continue
                    base = Path(member.filename).name.lower()
                    if base in needed:
                        if base in seen_bases:
                            raise VocabularyError(
                                f"Duplicate Athena CSV '{base}' inside archive {src_path}"
                            )
                        seen_bases.add(base)
                        target_file = extract_dir / base
                        with zf.open(member) as src_f, target_file.open("wb") as dst_f:
                            while chunk := src_f.read(1 << 20):
                                dst_f.write(chunk)
            csv_map = _find_athena_csvs(extract_dir)
        elif src_path.is_dir():
            csv_map = _find_athena_csvs(src_path)
        else:
            raise VocabularyError(f"Unsupported Athena source path: {src_path}")

        return _compile_csvs_with_duckdb(
            csv_map,
            dst_dir,
            max_leaves_per_anchor=max_leaves_per_anchor,
            max_background_concepts=max_background_concepts,
            max_drug_leaves_per_ingredient=max_drug_leaves_per_ingredient,
        )


def _compile_csvs_with_duckdb(
    csv_map: dict[str, Path],
    dst_dir: Path,
    *,
    max_leaves_per_anchor: int,
    max_background_concepts: int,
    max_drug_leaves_per_ingredient: int,
) -> CompiledAthenaSummary:
    stmts = _build_athena_compile_statements(
        csv_map,
        dst_dir,
        max_leaves_per_anchor=max_leaves_per_anchor,
        max_background_concepts=max_background_concepts,
        max_drug_leaves_per_ingredient=max_drug_leaves_per_ingredient,
    )
    con = duckdb.connect(":memory:")
    try:
        for stmt in stmts:
            con.execute(stmt)

        def _cnt(p: Path) -> int:
            row = con.execute(f"SELECT COUNT(*) FROM read_parquet({_sql_path(p)})").fetchone()
            return 0 if row is None else int(row[0])

        return CompiledAthenaSummary(
            out_dir=dst_dir,
            concept_count=_cnt(dst_dir / "concept.parquet"),
            ancestor_count=_cnt(dst_dir / "concept_ancestor.parquet"),
            relationship_count=_cnt(dst_dir / "concept_relationship.parquet"),
            leaf_mappings_count=_cnt(dst_dir / LEAF_INDEX_FILENAME),
            background_concepts_count=_cnt(dst_dir / BACKGROUND_CLOUD_FILENAME),
            drug_leaf_mappings_count=_cnt(dst_dir / DRUG_LEAF_INDEX_FILENAME),
        )
    finally:
        con.close()
