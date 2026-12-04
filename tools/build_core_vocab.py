"""Deterministic builder for the bundled Tier-0 clean-room OMOP v5.4 / v5.5 vocabulary.

Every standard ``concept_id``, RxNorm RxCUI/strength, LOINC code, UCUM unit,
ICD-10-CM/ICD-9-CM source code, and structural metadata concept ID in this module
was verified programmatically against OHDSI Athena (Hecate / ``CONCEPT_ANCESTOR``)
and NLM public-domain terminologies.

Licensing invariant (see ``design/vocab_manifest.md`` and ``NOTICE``):
- OMOP structural vocabularies: OHDSI Apache-2.0.
- RxNorm Current Prescribable Content (Ingredients, Clinical Drugs, ``drug_strength``),
  ICD-10-CM, and ICD-9-CM: US Public Domain (NLM / NCHS / CMS).
- LOINC & UCUM: Regenstrief open license (attributed in ``NOTICE``).
- SNOMED rows: emit real OHDSI Apache-2.0 surrogate ``concept_id`` integers with
  clean-room English display names, non-proprietary ``CORE_*`` placeholder codes, and
  a self-authored grouping hierarchy covering ``RiskScore`` and
  ``Concepts(ancestors=True)``. No copyrighted SNOMED CT FSNs/codes, WHO ATC codes or
  names, CPT-4, or MedDRA source files are redistributed.
- Local Tier-0 Zipf background conditions (``2_000_001_000+``) use the dedicated
  custom vocabulary ``omopsim_bg`` (never mislabeled as ``SNOMED``).
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import NamedTuple

import pyarrow as pa
import pyarrow.parquet as pq

_VALID_START = date(1970, 1, 1)
_VALID_END = date(2099, 12, 31)

# ---------------------------------------------------------------------------
# Arrow schemas matching OMOP CDM v5.4 / v5.5 DDL NOT NULL constraints exactly
# ---------------------------------------------------------------------------

CONCEPT_SCHEMA = pa.schema(
    [
        pa.field("concept_id", pa.int32(), nullable=False),
        pa.field("concept_name", pa.string(), nullable=False),
        pa.field("domain_id", pa.string(), nullable=False),
        pa.field("vocabulary_id", pa.string(), nullable=False),
        pa.field("concept_class_id", pa.string(), nullable=False),
        pa.field("standard_concept", pa.string(), nullable=True),
        pa.field("concept_code", pa.string(), nullable=False),
        pa.field("valid_start_date", pa.date32(), nullable=False),
        pa.field("valid_end_date", pa.date32(), nullable=False),
        pa.field("invalid_reason", pa.string(), nullable=True),
    ]
)

VOCABULARY_SCHEMA = pa.schema(
    [
        pa.field("vocabulary_id", pa.string(), nullable=False),
        pa.field("vocabulary_name", pa.string(), nullable=False),
        pa.field("vocabulary_reference", pa.string(), nullable=True),
        pa.field("vocabulary_version", pa.string(), nullable=True),
        pa.field("vocabulary_concept_id", pa.int32(), nullable=False),
    ]
)

DOMAIN_SCHEMA = pa.schema(
    [
        pa.field("domain_id", pa.string(), nullable=False),
        pa.field("domain_name", pa.string(), nullable=False),
        pa.field("domain_concept_id", pa.int32(), nullable=False),
    ]
)

CONCEPT_CLASS_SCHEMA = pa.schema(
    [
        pa.field("concept_class_id", pa.string(), nullable=False),
        pa.field("concept_class_name", pa.string(), nullable=False),
        pa.field("concept_class_concept_id", pa.int32(), nullable=False),
    ]
)

RELATIONSHIP_SCHEMA = pa.schema(
    [
        pa.field("relationship_id", pa.string(), nullable=False),
        pa.field("relationship_name", pa.string(), nullable=False),
        pa.field("is_hierarchical", pa.string(), nullable=False),
        pa.field("defines_ancestry", pa.string(), nullable=False),
        pa.field("reverse_relationship_id", pa.string(), nullable=False),
        pa.field("relationship_concept_id", pa.int32(), nullable=False),
    ]
)

CONCEPT_RELATIONSHIP_SCHEMA = pa.schema(
    [
        pa.field("concept_id_1", pa.int32(), nullable=False),
        pa.field("concept_id_2", pa.int32(), nullable=False),
        pa.field("relationship_id", pa.string(), nullable=False),
        pa.field("valid_start_date", pa.date32(), nullable=False),
        pa.field("valid_end_date", pa.date32(), nullable=False),
        pa.field("invalid_reason", pa.string(), nullable=True),
    ]
)

CONCEPT_ANCESTOR_SCHEMA = pa.schema(
    [
        pa.field("ancestor_concept_id", pa.int32(), nullable=False),
        pa.field("descendant_concept_id", pa.int32(), nullable=False),
        pa.field("min_levels_of_separation", pa.int32(), nullable=False),
        pa.field("max_levels_of_separation", pa.int32(), nullable=False),
    ]
)

CONCEPT_SYNONYM_SCHEMA = pa.schema(
    [
        pa.field("concept_id", pa.int32(), nullable=False),
        pa.field("concept_synonym_name", pa.string(), nullable=False),
        pa.field("language_concept_id", pa.int32(), nullable=False),
    ]
)

DRUG_STRENGTH_SCHEMA = pa.schema(
    [
        pa.field("drug_concept_id", pa.int32(), nullable=False),
        pa.field("ingredient_concept_id", pa.int32(), nullable=False),
        pa.field("amount_value", pa.float64(), nullable=True),
        pa.field("amount_unit_concept_id", pa.int32(), nullable=True),
        pa.field("numerator_value", pa.float64(), nullable=True),
        pa.field("numerator_unit_concept_id", pa.int32(), nullable=True),
        pa.field("denominator_value", pa.float64(), nullable=True),
        pa.field("denominator_unit_concept_id", pa.int32(), nullable=True),
        pa.field("box_size", pa.int32(), nullable=True),
        pa.field("valid_start_date", pa.date32(), nullable=False),
        pa.field("valid_end_date", pa.date32(), nullable=False),
        pa.field("invalid_reason", pa.string(), nullable=True),
    ]
)

# OMOP CDM v5.5 additional vocabulary tables
PACK_CONTENT_SCHEMA = pa.schema(
    [
        pa.field("pack_concept_id", pa.int32(), nullable=False),
        pa.field("drug_concept_id", pa.int32(), nullable=False),
        pa.field("amount", pa.int32(), nullable=True),
        pa.field("box_size", pa.int32(), nullable=True),
    ]
)

CONCEPT_METADATA_SCHEMA = pa.schema(
    [
        pa.field("concept_id", pa.int32(), nullable=False),
        pa.field("concept_category", pa.string(), nullable=True),
        pa.field("reuse_status", pa.string(), nullable=True),
    ]
)

CONCEPT_RELATIONSHIP_METADATA_SCHEMA = pa.schema(
    [
        pa.field("concept_id_1", pa.int32(), nullable=False),
        pa.field("concept_id_2", pa.int32(), nullable=False),
        pa.field("relationship_id", pa.string(), nullable=False),
        pa.field("relationship_predicate_id", pa.string(), nullable=True),
        pa.field("relationship_group", pa.int32(), nullable=True),
        pa.field("mapping_source", pa.string(), nullable=True),
        pa.field("confidence", pa.float64(), nullable=True),
        pa.field("mapping_tool", pa.string(), nullable=True),
        pa.field("mapper", pa.string(), nullable=True),
        pa.field("reviewer", pa.string(), nullable=True),
    ]
)


class _ConceptRow(NamedTuple):
    concept_id: int
    concept_name: str
    domain_id: str
    vocabulary_id: str
    concept_class_id: str
    standard_concept: str | None
    concept_code: str


class _IcdRow(NamedTuple):
    concept_id: int
    code: str
    concept_class_id: str
    name: str


class _ConditionEntry(NamedTuple):
    concept_id: int
    name: str
    icd10: _IcdRow | None
    icd9: _IcdRow | None
    concept_class_id: str = "Disorder"


class _ExtraIcdMap(NamedTuple):
    vocabulary_id: str
    icd: _IcdRow
    target_ids: tuple[int, ...]


class _DrugEntry(NamedTuple):
    ingredient_id: int
    ingredient_rxcui: str
    ingredient_name: str
    drug_id: int
    drug_rxcui: str
    drug_name: str
    amount_mg: float


class _LabEntry(NamedTuple):
    concept_id: int
    loinc_code: str
    name: str
    concept_class_id: str
    unit_concept_id: int
    range_low: float
    range_high: float


# ---------------------------------------------------------------------------
# Verified Parent Condition Grouping Concepts (real Athena concept_ids,
# clean-room synthetic display labels; ZERO verbatim SNOMED CT labels or WHO ATC)
# Tuple format: (concept_id, clean_room_label, concept_class_id, standard_concept)
# ---------------------------------------------------------------------------

_CONDITION_PARENTS: tuple[tuple[int, str, str, str | None], ...] = (
    (316866, "Synthetic group: hypertensive condition", "Disorder", "S"),
    (201820, "Synthetic group: diabetes mellitus", "Disorder", "S"),
    (442793, "Synthetic group: diabetic complication", "Disorder", "S"),
    (443767, "Synthetic group: diabetic ocular complication", "Disorder", "S"),
    (443733, "Synthetic group: type 2 diabetic ocular complication", "Disorder", "S"),
    (192279, "Synthetic group: diabetic renal complication", "Disorder", "S"),
    (443730, "Synthetic group: diabetic neurologic complication", "Disorder", "S"),
    (376065, "Synthetic group: type 2 diabetic neurologic complication", "Disorder", "S"),
    (4329847, "Synthetic group: myocardial infarction", "Disorder", "S"),
    (381591, "Synthetic group: cerebrovascular condition", "Disorder", "S"),
    (434056, "Synthetic group: cerebrovascular sequela", "Disorder", "S"),
    (4043731, "Synthetic group: precerebral infarction", "Disorder", "S"),
    (440383, "Synthetic group: depressive condition", "Disorder", "S"),
    (4282096, "Synthetic group: single-episode major depression", "Disorder", "S"),
    (201613, "Synthetic group: chronic nonalcoholic liver condition", "Disorder", "S"),
    (4063381, "Synthetic group: chronic respiratory condition", "Disorder", "S"),
    # Non-standard in Athena 2026-10b (referenced as Charlson metastasis lookup ID)
    (432851, "Synthetic group: metastatic neoplasm", "Disorder", None),
    (439727, "Synthetic group: HIV infection", "Disorder", "S"),
    (374022, "Synthetic group: hemiplegia", "Disorder", "S"),
    (253549, "Synthetic group: connective tissue condition", "Disorder", "S"),
    (4245975, "Synthetic group: hepatic failure", "Disorder", "S"),
    # Excluded ancestor placeholders referenced by CHA2DS2-VASc SQL (verified real Athena IDs)
    (197930, "Synthetic group: pregnancy hypertension", "Disorder", "S"),
    (4024659, "Synthetic group: gestational diabetes", "Disorder", "S"),
)

# ---------------------------------------------------------------------------
# Verified 30 Pathway Conditions + 25 Disjoint Benign Negative Controls
# Every standard concept_id, concept_class_id, ICD-10-CM, and ICD-9-CM active
# Maps-to edge is verified 100% against OHDSI Athena 2026-10b.
# All SNOMED rows carry original clean-room synthetic labels ("Synthetic condition: ...").
# ---------------------------------------------------------------------------

_CONDITIONS: tuple[_ConditionEntry, ...] = (
    # Cardiometabolic & Renal
    _ConditionEntry(
        320128,
        "Synthetic condition: essential hypertension",
        _IcdRow(35207668, "I10", "3-char billing code", "Essential (primary) hypertension"),
        _IcdRow(44821949, "401.9", "4-dig billing code", "Unspecified essential hypertension"),
    ),
    _ConditionEntry(
        201826,
        "Synthetic condition: type 2 diabetes",
        _IcdRow(
            35206882,
            "E11.9",
            "4-char billing code",
            "Type 2 diabetes mellitus without complications",
        ),
        _IcdRow(
            44836914,
            "250.00",
            "5-dig billing code",
            "Diabetes mellitus without mention of complication, type II",
        ),
    ),
    _ConditionEntry(
        443731,
        "Synthetic condition: type 2 diabetic nephropathy",
        _IcdRow(
            45591027,
            "E11.21",
            "5-char billing code",
            "Type 2 diabetes mellitus with diabetic nephropathy",
        ),
        None,
    ),
    _ConditionEntry(
        4226121,
        "Synthetic condition: type 2 diabetic retinopathy",
        None,
        None,
    ),
    _ConditionEntry(
        37016354,
        "Synthetic condition: type 2 diabetic neuropathy",
        None,
        None,
    ),
    _ConditionEntry(
        432867,
        "Synthetic condition: hyperlipidemia",
        _IcdRow(35207065, "E78.5", "4-char billing code", "Hyperlipidemia, unspecified"),
        _IcdRow(44827629, "272.4", "4-dig billing code", "Other and unspecified hyperlipidemia"),
    ),
    _ConditionEntry(
        46271022,
        "Synthetic condition: chronic kidney disease",
        _IcdRow(
            35209279,
            "N18.9",
            "4-char billing code",
            "Chronic kidney disease, unspecified",
        ),
        _IcdRow(
            44836035,
            "585.9",
            "4-dig billing code",
            "Chronic kidney disease, unspecified",
        ),
    ),
    _ConditionEntry(
        317576,
        "Synthetic condition: coronary arteriosclerosis",
        None,
        _IcdRow(
            44830080,
            "414.01",
            "5-dig billing code",
            "Coronary atherosclerosis of native coronary artery",
        ),
    ),
    _ConditionEntry(
        312327,
        "Synthetic condition: acute myocardial infarction",
        _IcdRow(
            1326588,
            "I21.9",
            "4-char billing code",
            "Acute myocardial infarction, unspecified",
        ),
        _IcdRow(
            44835928,
            "410.90",
            "5-dig billing code",
            "Acute myocardial infarction of unspecified site, episode of care unspecified",
        ),
    ),
    _ConditionEntry(
        316139,
        "Synthetic condition: heart failure",
        _IcdRow(35207793, "I50.9", "4-char billing code", "Heart failure, unspecified"),
        _IcdRow(44827796, "428.9", "4-dig billing code", "Heart failure, unspecified"),
    ),
    _ConditionEntry(
        321052,
        "Synthetic condition: peripheral vascular disease",
        _IcdRow(
            35207860, "I73.9", "4-char billing code", "Peripheral vascular disease, unspecified"
        ),
        _IcdRow(
            44835959, "443.9", "4-dig billing code", "Peripheral vascular disease, unspecified"
        ),
    ),
    # Atrial fibrillation & Stroke
    _ConditionEntry(
        313217,
        "Synthetic condition: atrial fibrillation",
        _IcdRow(45576876, "I48.91", "5-char billing code", "Unspecified atrial fibrillation"),
        _IcdRow(44821957, "427.31", "5-dig billing code", "Atrial fibrillation"),
    ),
    _ConditionEntry(
        443454,
        "Synthetic condition: cerebral infarction",
        _IcdRow(35207821, "I63.9", "4-char billing code", "Cerebral infarction, unspecified"),
        None,
    ),
    # OA / NSAID / GI Bleed
    _ConditionEntry(
        80180,
        "Synthetic condition: osteoarthritis",
        _IcdRow(
            45586894,
            "M19.90",
            "5-char billing code",
            "Unspecified osteoarthritis, unspecified site",
        ),
        _IcdRow(
            44831489,
            "715.90",
            "5-dig billing code",
            "Osteoarthrosis, unspecified whether generalized or localized, site unspecified",
        ),
    ),
    _ConditionEntry(
        4027663,
        "Synthetic condition: peptic ulcer",
        _IcdRow(
            35208227,
            "K27.9",
            "4-char billing code",
            "Peptic ulcer, site unspecified, without hemorrhage or perforation",
        ),
        _IcdRow(
            44825505,
            "533",
            "3-dig nonbill code",
            "Peptic ulcer, site unspecified",
        ),
    ),
    _ConditionEntry(
        192671,
        "Synthetic condition: gastrointestinal hemorrhage",
        _IcdRow(
            35208414,
            "K92.2",
            "4-char billing code",
            "Gastrointestinal hemorrhage, unspecified",
        ),
        _IcdRow(
            44819812,
            "578.9",
            "4-dig billing code",
            "Hemorrhage of gastrointestinal tract, unspecified",
        ),
    ),
    # Mental Health
    _ConditionEntry(
        4152280,
        "Synthetic condition: major depressive disorder",
        None,
        None,
    ),
    _ConditionEntry(
        442077,
        "Synthetic condition: anxiety disorder",
        _IcdRow(35207173, "F41.9", "4-char billing code", "Anxiety disorder, unspecified"),
        None,
    ),
    _ConditionEntry(
        436962,
        "Synthetic condition: insomnia",
        _IcdRow(45571810, "G47.00", "5-char billing code", "Insomnia, unspecified"),
        _IcdRow(44829292, "780.52", "5-dig billing code", "Insomnia, unspecified"),
    ),
    _ConditionEntry(
        31967,
        "Synthetic finding: nausea",
        _IcdRow(45534429, "R11.0", "4-char billing code", "Nausea"),
        _IcdRow(44831591, "787.02", "5-dig billing code", "Nausea alone"),
        concept_class_id="Clinical Finding",
    ),
    # Respiratory & Infectious
    _ConditionEntry(
        255573,
        "Synthetic condition: chronic obstructive pulmonary disease",
        _IcdRow(
            35208025,
            "J44.9",
            "4-char billing code",
            "Chronic obstructive pulmonary disease, unspecified",
        ),
        _IcdRow(
            44829013,
            "496",
            "3-dig billing code",
            "Chronic airway obstruction, not elsewhere classified",
        ),
    ),
    _ConditionEntry(
        317009,
        "Synthetic condition: asthma",
        _IcdRow(
            45572171,
            "J45.998",
            "6-char billing code",
            "Other asthma",
        ),
        _IcdRow(
            44821988,
            "493.90",
            "5-dig billing code",
            "Asthma, unspecified type, unspecified",
        ),
    ),
    _ConditionEntry(
        4266367,
        "Synthetic condition: influenza",
        _IcdRow(
            45581845,
            "J11.89",
            "5-char billing code",
            "Influenza due to unidentified influenza virus with other manifestations",
        ),
        _IcdRow(
            44832419,
            "487.8",
            "4-dig billing code",
            "Influenza with other manifestations",
        ),
    ),
    _ConditionEntry(
        37311061,
        "Synthetic condition: COVID-19 infection",
        _IcdRow(702953, "U07.1", "4-char billing code", "Emergency use of U07.1 | COVID-19"),
        None,
    ),
    _ConditionEntry(
        255848,
        "Synthetic condition: pneumonia",
        _IcdRow(35207956, "J18.9", "4-char billing code", "Pneumonia, unspecified organism"),
        _IcdRow(44829009, "486", "3-dig billing code", "Pneumonia, organism unspecified"),
    ),
    _ConditionEntry(
        132797,
        "Synthetic condition: sepsis",
        _IcdRow(35205553, "A41.9", "4-char billing code", "Sepsis, unspecified organism"),
        _IcdRow(44820254, "995.91", "5-dig billing code", "Sepsis"),
    ),
    # Neurodegenerative & Frailty / Charlson
    _ConditionEntry(
        4182210,
        "Synthetic condition: dementia",
        _IcdRow(
            45538000,
            "F03.90",
            "5-char billing code",
            "Unspecified dementia, unspecified severity, without behavioral disturbance",
        ),
        _IcdRow(
            44831083,
            "294.20",
            "5-dig billing code",
            "Dementia, unspecified, without behavioral disturbance",
        ),
    ),
    _ConditionEntry(
        443392,
        "Synthetic condition: malignant neoplasm",
        _IcdRow(
            1567632,
            "C80",
            "3-char nonbill code",
            "Malignant neoplasm without specification of site",
        ),
        _IcdRow(
            44827567,
            "199.1",
            "4-dig billing code",
            "Other malignant neoplasm without specification of site",
        ),
    ),
    _ConditionEntry(
        4212540,
        "Synthetic condition: chronic liver disease",
        None,
        None,
    ),
    _ConditionEntry(
        80809,
        "Synthetic condition: rheumatoid arthritis",
        _IcdRow(35208753, "M06.9", "4-char billing code", "Rheumatoid arthritis, unspecified"),
        _IcdRow(44831487, "714.0", "4-dig billing code", "Rheumatoid arthritis"),
    ),
    # 25 Verified Disjoint Benign Negative Controls (ZERO ancestor/descendant overlap
    # with any pathway condition or each other in real OHDSI Athena CONCEPT_ANCESTOR)
    _ConditionEntry(
        139099,
        "Synthetic control: ingrowing nail",
        _IcdRow(35208582, "L60.0", "4-char billing code", "Ingrowing nail"),
        _IcdRow(44834958, "703.0", "4-dig billing code", "Ingrowing nail"),
    ),
    _ConditionEntry(
        40568467,
        "Synthetic control: seborrheic keratosis",
        _IcdRow(1569811, "L82", "3-char nonbill code", "Seborrheic keratosis"),
        _IcdRow(44821097, "702.1", "4-dig nonbill code", "Seborrheic keratosis"),
    ),
    _ConditionEntry(
        374375,
        "Synthetic control: impacted cerumen",
        _IcdRow(45576813, "H61.20", "5-char billing code", "Impacted cerumen, unspecified ear"),
        _IcdRow(44834702, "380.4", "4-dig billing code", "Impacted cerumen"),
    ),
    _ConditionEntry(
        81151,
        "Synthetic control: ankle sprain",
        _IcdRow(
            45546040,
            "S93.409A",
            "7-char billing code",
            "Sprain of unspecified ligament of unspecified ankle, initial encounter",
        ),
        _IcdRow(44820150, "845.00", "5-dig billing code", "Sprain of ankle, unspecified site"),
    ),
    _ConditionEntry(
        373478,
        "Synthetic control: presbyopia",
        _IcdRow(35207566, "H52.4", "4-char billing code", "Presbyopia"),
        _IcdRow(44833487, "367.4", "4-dig billing code", "Presbyopia"),
    ),
    _ConditionEntry(
        134438,
        "Synthetic control: contact dermatitis",
        _IcdRow(
            35208481,
            "L25.9",
            "4-char billing code",
            "Unspecified contact dermatitis, unspecified cause",
        ),
        _IcdRow(
            44821092,
            "692.9",
            "4-dig billing code",
            "Contact dermatitis and other eczema, unspecified cause",
        ),
    ),
    _ConditionEntry(
        257007,
        "Synthetic control: allergic rhinitis",
        _IcdRow(45591555, "J30.9", "4-char billing code", "Allergic rhinitis, unspecified"),
        _IcdRow(44835974, "477.9", "4-dig billing code", "Allergic rhinitis, cause unspecified"),
    ),
    _ConditionEntry(
        4002650,
        "Synthetic control: plantar fasciitis",
        _IcdRow(
            1114418,
            "M67.A09",
            "6-char billing code",
            "Plantar fasciitis, unspecified foot",
        ),
        None,
    ),
    _ConditionEntry(
        81878,
        "Synthetic control: benign paroxysmal positional vertigo",
        _IcdRow(
            45576843,
            "H81.10",
            "5-char billing code",
            "Benign paroxysmal vertigo, unspecified ear",
        ),
        _IcdRow(
            44821940,
            "386.11",
            "5-dig billing code",
            "Benign paroxysmal positional vertigo",
        ),
    ),
    _ConditionEntry(
        194133,
        "Synthetic control: low back pain",
        _IcdRow(766412, "M54.50", "5-char billing code", "Low back pain, unspecified"),
        _IcdRow(44819973, "724.2", "4-dig billing code", "Lumbago"),
        concept_class_id="Clinical Finding",
    ),
    _ConditionEntry(
        260139,
        "Synthetic control: acute bronchitis",
        _IcdRow(35207966, "J20.9", "4-char billing code", "Acute bronchitis, unspecified"),
        _IcdRow(44833597, "466.0", "4-dig billing code", "Acute bronchitis"),
    ),
    _ConditionEntry(
        380094,
        "Synthetic control: carpal tunnel syndrome",
        _IcdRow(
            45605567,
            "G56.00",
            "5-char billing code",
            "Carpal tunnel syndrome, unspecified upper limb",
        ),
        _IcdRow(44834640, "354.0", "4-dig billing code", "Carpal tunnel syndrome"),
    ),
    _ConditionEntry(
        140673,
        "Synthetic control: hypothyroidism",
        _IcdRow(35206859, "E03.9", "4-char billing code", "Hypothyroidism, unspecified"),
        None,
    ),
    _ConditionEntry(
        436070,
        "Synthetic control: vitamin D deficiency",
        _IcdRow(35206992, "E55.9", "4-char billing code", "Vitamin D deficiency, unspecified"),
        _IcdRow(44829893, "268.9", "4-dig billing code", "Unspecified vitamin D deficiency"),
    ),
    _ConditionEntry(
        318800,
        "Synthetic control: gastroesophageal reflux",
        _IcdRow(1569558, "K21", "3-char nonbill code", "Gastro-esophageal reflux disease"),
        _IcdRow(44822019, "530.81", "5-dig billing code", "Esophageal reflux"),
    ),
    _ConditionEntry(
        75860,
        "Synthetic control: constipation",
        _IcdRow(45601182, "K59.00", "5-char billing code", "Constipation, unspecified"),
        _IcdRow(44827875, "564.00", "5-dig billing code", "Constipation, unspecified"),
        concept_class_id="Clinical Finding",
    ),
    _ConditionEntry(
        376382,
        "Synthetic control: tension-type headache",
        _IcdRow(
            45547738,
            "G44.209",
            "6-char billing code",
            "Tension-type headache, unspecified, not intractable",
        ),
        _IcdRow(44836987, "307.81", "5-dig billing code", "Tension headache"),
    ),
    _ConditionEntry(
        318736,
        "Synthetic control: migraine",
        _IcdRow(
            45600786,
            "G43.909",
            "6-char billing code",
            "Migraine, unspecified, not intractable, without status migrainosus",
        ),
        _IcdRow(44825342, "346.90", "5-dig billing code", "Migraine, unspecified"),
    ),
    _ConditionEntry(
        81902,
        "Synthetic control: urinary tract infection",
        _IcdRow(
            35209324,
            "N39.0",
            "4-char billing code",
            "Urinary tract infection, site not specified",
        ),
        _IcdRow(
            44820980,
            "599.0",
            "4-dig billing code",
            "Urinary tract infection, site not specified",
        ),
    ),
    _ConditionEntry(
        379019,
        "Synthetic control: conjunctivitis",
        _IcdRow(35207530, "H10.9", "4-char billing code", "Unspecified conjunctivitis"),
        _IcdRow(44830033, "372.30", "5-dig billing code", "Conjunctivitis, unspecified"),
    ),
    _ConditionEntry(
        372328,
        "Synthetic control: otitis media",
        _IcdRow(45581732, "H66.90", "5-char billing code", "Otitis media, unspecified ear"),
        _IcdRow(44831215, "382.9", "4-dig billing code", "Unspecified otitis media"),
    ),
    _ConditionEntry(
        133141,
        "Synthetic control: tinea pedis",
        _IcdRow(35205808, "B35.3", "4-char billing code", "Tinea pedis"),
        _IcdRow(44822853, "110.4", "4-dig billing code", "Dermatophytosis of foot"),
    ),
    _ConditionEntry(
        139900,
        "Synthetic control: urticaria",
        _IcdRow(35208543, "L50.9", "4-char billing code", "Urticaria, unspecified"),
        _IcdRow(44833802, "708.9", "4-dig billing code", "Urticaria, unspecified"),
    ),
    _ConditionEntry(
        440358,
        "Synthetic control: lipoma",
        None,
        _IcdRow(44832175, "214.9", "4-dig billing code", "Lipoma, unspecified site"),
    ),
    _ConditionEntry(
        195562,
        "Synthetic control: hemorrhoids",
        _IcdRow(1569665, "K64.9", "4-char billing code", "Unspecified hemorrhoids"),
        _IcdRow(44831267, "455.6", "4-dig billing code", "Unspecified hemorrhoids"),
    ),
)

# Exact Athena 2026-10b active Maps-to rows for ICD codes that map to parent/child
# standard concepts (including exact ICD-9-CM '250.4' -> (192279, 201820) for DCSI).
_EXTRA_ICD_MAPS: tuple[_ExtraIcdMap, ...] = (
    _ExtraIcdMap(
        "ICD9CM",
        _IcdRow(44824074, "250.4", "4-dig nonbill code", "Diabetes with renal manifestations"),
        (192279, 201820),
    ),
    _ExtraIcdMap(
        "ICD9CM",
        _IcdRow(
            44831045,
            "250.40",
            "5-dig billing code",
            "Diabetes with renal manifestations, type II or unspecified type, "
            "not stated as uncontrolled",
        ),
        (192279, 201820),
    ),
    _ExtraIcdMap(
        "ICD10CM",
        _IcdRow(
            45581353,
            "E11.319",
            "6-char billing code",
            "Type 2 diabetes mellitus with unspecified diabetic retinopathy without macular edema",
        ),
        (443733, 201826),
    ),
    _ExtraIcdMap(
        "ICD10CM",
        _IcdRow(
            45605403,
            "E11.40",
            "5-char billing code",
            "Type 2 diabetes mellitus with diabetic neuropathy, unspecified",
        ),
        (376065, 201826),
    ),
    _ExtraIcdMap(
        "ICD10CM",
        _IcdRow(
            35207155,
            "F32.9",
            "4-char billing code",
            "Major depressive disorder, single episode, unspecified",
        ),
        (4282096,),
    ),
    _ExtraIcdMap(
        "ICD9CM",
        _IcdRow(
            44836029,
            "571.8",
            "4-dig billing code",
            "Other chronic nonalcoholic liver disease",
        ),
        (201613,),
    ),
)

# Exact Athena 2026-10b non-self CONCEPT_ANCESTOR closure among all Tier-0
# non-custom SNOMED and Visit concepts (100% transitive, 0 discrepancies vs Athena).
_ATHENA_NON_CUSTOM_ANCESTORS: tuple[tuple[int, int, int, int], ...] = (
    (9201, 32037, 2, 2),
    (32810, 32869, 1, 1),
    (32817, 32818, 1, 1),
    (32817, 32827, 1, 1),
    (32817, 32838, 1, 1),
    (32817, 32840, 1, 1),
    (192279, 443731, 1, 1),
    (201820, 201826, 1, 1),
    (201820, 4024659, 2, 2),
    (253549, 81151, 5, 7),
    (253549, 4002650, 2, 3),
    (316866, 197930, 3, 4),
    (316866, 320128, 1, 1),
    (376065, 37016354, 1, 1),
    (440383, 4152280, 1, 1),
    (440383, 4282096, 2, 2),
    (441840, 31967, 3, 3),
    (441840, 75860, 7, 9),
    (441840, 80180, 4, 7),
    (441840, 80809, 4, 7),
    (441840, 81151, 5, 11),
    (441840, 81878, 4, 9),
    (441840, 81902, 4, 6),
    (441840, 132797, 3, 5),
    (441840, 133141, 4, 8),
    (441840, 134438, 2, 8),
    (441840, 139099, 4, 8),
    (441840, 139900, 4, 7),
    (441840, 140673, 4, 5),
    (441840, 192279, 3, 8),
    (441840, 192671, 3, 6),
    (441840, 194133, 3, 10),
    (441840, 195562, 4, 10),
    (441840, 197930, 5, 9),
    (441840, 201613, 5, 8),
    (441840, 201820, 4, 5),
    (441840, 201826, 5, 6),
    (441840, 253549, 2, 2),
    (441840, 255573, 4, 6),
    (441840, 255848, 5, 9),
    (441840, 257007, 4, 9),
    (441840, 260139, 4, 9),
    (441840, 312327, 6, 13),
    (441840, 313217, 6, 11),
    (441840, 316139, 3, 8),
    (441840, 316866, 3, 4),
    (441840, 317009, 3, 4),
    (441840, 317576, 5, 9),
    (441840, 318736, 4, 11),
    (441840, 318800, 4, 8),
    (441840, 320128, 4, 5),
    (441840, 321052, 4, 5),
    (441840, 372328, 4, 7),
    (441840, 373478, 6, 7),
    (441840, 374022, 3, 7),
    (441840, 374375, 5, 9),
    (441840, 376065, 4, 5),
    (441840, 376382, 4, 10),
    (441840, 379019, 4, 8),
    (441840, 380094, 4, 11),
    (441840, 381591, 3, 4),
    (441840, 432867, 5, 8),
    (441840, 434056, 4, 4),
    (441840, 436070, 5, 7),
    (441840, 436962, 4, 4),
    (441840, 439727, 6, 6),
    (441840, 440358, 6, 6),
    (441840, 440383, 4, 6),
    (441840, 442077, 3, 5),
    (441840, 442793, 2, 2),
    (441840, 443392, 4, 4),
    (441840, 443454, 4, 8),
    (441840, 443730, 3, 4),
    (441840, 443731, 4, 9),
    (441840, 443733, 4, 7),
    (441840, 443767, 3, 6),
    (441840, 4002650, 4, 6),
    (441840, 4024659, 3, 8),
    (441840, 4027663, 4, 7),
    (441840, 4043731, 5, 9),
    (441840, 4063381, 3, 4),
    (441840, 4152280, 5, 7),
    (441840, 4182210, 4, 7),
    (441840, 4212540, 4, 7),
    (441840, 4226121, 5, 10),
    (441840, 4245975, 4, 7),
    (441840, 4266367, 5, 6),
    (441840, 4282096, 6, 8),
    (441840, 4329847, 5, 12),
    (441840, 37016354, 5, 7),
    (441840, 37311061, 6, 6),
    (441840, 40568467, 4, 10),
    (441840, 46271022, 4, 9),
    (442793, 192279, 1, 1),
    (442793, 376065, 2, 2),
    (442793, 443730, 1, 1),
    (442793, 443731, 2, 2),
    (442793, 443733, 2, 2),
    (442793, 443767, 1, 1),
    (442793, 4226121, 3, 3),
    (442793, 37016354, 3, 3),
    (443454, 4043731, 1, 1),
    (443730, 376065, 1, 1),
    (443730, 37016354, 2, 2),
    (443733, 4226121, 1, 1),
    (443767, 443733, 1, 1),
    (443767, 4226121, 2, 2),
    (4063381, 255573, 1, 1),
    (4152280, 4282096, 1, 1),
    (4212540, 201613, 1, 1),
    (4329847, 312327, 1, 1),
)

# ---------------------------------------------------------------------------
# 34 Verified NLM RxNorm Public-Domain Ingredients + Standard Clinical Drugs
# Every (ingredient_id, drug_id, rxcui, dose) verified via OHDSI Hecate AND
# confirmed as a real ancestor-descendant pair in Athena CONCEPT_ANCESTOR.csv.
# ---------------------------------------------------------------------------

_DRUGS: tuple[_DrugEntry, ...] = (
    _DrugEntry(
        1118084,
        "140587",
        "celecoxib",
        19029025,
        "205323",
        "celecoxib 200 MG Oral Capsule",
        200.0,
    ),
    _DrugEntry(
        1124300,
        "3355",
        "diclofenac",
        40162359,
        "855926",
        "diclofenac sodium 75 MG Delayed Release Oral Tablet",
        75.0,
    ),
    _DrugEntry(
        1115008,
        "7258",
        "naproxen",
        19019273,
        "198014",
        "naproxen 500 MG Oral Tablet",
        500.0,
    ),
    _DrugEntry(
        1177480,
        "5640",
        "ibuprofen",
        19019072,
        "197805",
        "ibuprofen 400 MG Oral Tablet",
        400.0,
    ),
    _DrugEntry(
        923645,
        "7646",
        "omeprazole",
        19019418,
        "198051",
        "omeprazole 20 MG Delayed Release Oral Capsule",
        20.0,
    ),
    _DrugEntry(
        1503297,
        "6809",
        "metformin",
        40164929,
        "861007",
        "metformin hydrochloride 500 MG Oral Tablet",
        500.0,
    ),
    _DrugEntry(
        1560171,
        "4821",
        "glipizide",
        19077638,
        "310490",
        "glipizide 5 MG Oral Tablet",
        5.0,
    ),
    _DrugEntry(
        45774751,
        "1545653",
        "empagliflozin",
        45774754,
        "1545658",
        "empagliflozin 10 MG Oral Tablet",
        10.0,
    ),
    _DrugEntry(
        1545958,
        "83367",
        "atorvastatin",
        19123592,
        "617310",
        "atorvastatin 20 MG Oral Tablet",
        20.0,
    ),
    _DrugEntry(
        1308216,
        "29046",
        "lisinopril",
        19080128,
        "314076",
        "lisinopril 10 MG Oral Tablet",
        10.0,
    ),
    _DrugEntry(
        1332418,
        "17767",
        "amlodipine",
        1332419,
        "197361",
        "amlodipine 5 MG Oral Tablet",
        5.0,
    ),
    _DrugEntry(
        1307046,
        "6918",
        "metoprolol",
        40167218,
        "866514",
        "metoprolol tartrate 50 MG Oral Tablet",
        50.0,
    ),
    _DrugEntry(
        956874,
        "4603",
        "furosemide",
        957136,
        "313988",
        "furosemide 40 MG Oral Tablet",
        40.0,
    ),
    _DrugEntry(
        1310149,
        "11289",
        "warfarin",
        40163554,
        "855332",
        "warfarin sodium 5 MG Oral Tablet",
        5.0,
    ),
    _DrugEntry(
        43013024,
        "1364430",
        "apixaban",
        43013030,
        "1364445",
        "apixaban 5 MG Oral Tablet",
        5.0,
    ),
    _DrugEntry(
        40241331,
        "1114195",
        "rivaroxaban",
        40244448,
        "1232086",
        "rivaroxaban 20 MG Oral Tablet",
        20.0,
    ),
    _DrugEntry(
        1112807,
        "1191",
        "aspirin",
        19059056,
        "243670",
        "aspirin 81 MG Oral Tablet",
        81.0,
    ),
    _DrugEntry(
        739138,
        "36437",
        "sertraline",
        739209,
        "312941",
        "sertraline 50 MG Oral Tablet",
        50.0,
    ),
    _DrugEntry(
        755695,
        "4493",
        "fluoxetine",
        19077463,
        "310385",
        "fluoxetine 20 MG Oral Capsule",
        20.0,
    ),
    _DrugEntry(
        797617,
        "2556",
        "citalopram",
        19023636,
        "200371",
        "citalopram 20 MG Oral Tablet",
        20.0,
    ),
    _DrugEntry(
        743670,
        "39786",
        "venlafaxine",
        743752,
        "313586",
        "venlafaxine 75 MG Oral Tablet",
        75.0,
    ),
    _DrugEntry(
        1154343,
        "435",
        "albuterol",
        42903088,
        "1360201",
        "albuterol 0.09 MG/ACTUAT Metered Dose Inhaler",
        0.09,
    ),
    _DrugEntry(
        1106776,
        "69120",
        "tiotropium",
        19112761,
        "485032",
        "tiotropium 0.018 MG Inhalation Powder",
        0.018,
    ),
    _DrugEntry(
        1551099,
        "8640",
        "prednisone",
        1551170,
        "312615",
        "prednisone 20 MG Oral Tablet",
        20.0,
    ),
    _DrugEntry(
        1713332,
        "723",
        "amoxicillin",
        19073187,
        "308191",
        "amoxicillin 500 MG Oral Capsule",
        500.0,
    ),
    _DrugEntry(
        1734104,
        "18631",
        "azithromycin",
        19073777,
        "308460",
        "azithromycin 250 MG Oral Tablet",
        250.0,
    ),
    _DrugEntry(
        715997,
        "135447",
        "donepezil",
        40223778,
        "997229",
        "donepezil hydrochloride 5 MG Oral Tablet",
        5.0,
    ),
    _DrugEntry(
        701322,
        "6719",
        "memantine",
        40222834,
        "996561",
        "memantine hydrochloride 10 MG Oral Tablet",
        10.0,
    ),
    _DrugEntry(
        1125315,
        "161",
        "acetaminophen",
        19020053,
        "198440",
        "acetaminophen 500 MG Oral Tablet",
        500.0,
    ),
    _DrugEntry(
        1501700,
        "10582",
        "levothyroxine",
        40175210,
        "966221",
        "levothyroxine sodium 0.05 MG Oral Tablet",
        0.05,
    ),
    _DrugEntry(
        797399,
        "25480",
        "gabapentin",
        19077548,
        "310431",
        "gabapentin 300 MG Oral Capsule",
        300.0,
    ),
    _DrugEntry(
        974166,
        "5487",
        "hydrochlorothiazide",
        19078106,
        "310798",
        "hydrochlorothiazide 25 MG Oral Tablet",
        25.0,
    ),
    _DrugEntry(
        1367500,
        "52175",
        "losartan",
        40185304,
        "979492",
        "losartan potassium 50 MG Oral Tablet",
        50.0,
    ),
    _DrugEntry(
        948078,
        "40790",
        "pantoprazole",
        19080217,
        "314200",
        "pantoprazole 40 MG Delayed Release Oral Tablet",
        40.0,
    ),
    # Dedicated collision-free active-comparator pair for CustomTcoPathway positive controls
    _DrugEntry(
        1107830,
        "28889",
        "loratadine",
        1107882,
        "311372",
        "loratadine 10 MG Oral Tablet",
        10.0,
    ),
    _DrugEntry(
        1149196,
        "20610",
        "cetirizine",
        40228214,
        "1014678",
        "cetirizine hydrochloride 10 MG Oral Tablet",
        10.0,
    ),
    # Additional dgp_version=3 LEGEND-T2DM classes (DPP-4i, GLP-1RA) & orthogonal cluster companions
    # Every (ingredient_id, drug_id, RxCUI, dose) verified 100% against OHDSI Athena 2026-10b
    _DrugEntry(
        1580747,
        "593411",
        "sitagliptin",
        1465913,
        "2709603",
        "sitagliptin phosphate 100 MG Oral Tablet",
        100.0,
    ),
    _DrugEntry(
        793143,
        "1991302",
        "semaglutide",
        37496844,
        "2200656",
        "semaglutide 7 MG Oral Tablet",
        7.0,
    ),
    _DrugEntry(
        1167322,
        "519",
        "allopurinol",
        1167323,
        "197319",
        "allopurinol 100 MG Oral Tablet",
        100.0,
    ),
    _DrugEntry(
        715233,
        "1292",
        "baclofen",
        715235,
        "197391",
        "baclofen 10 MG Oral Tablet",
        10.0,
    ),
    _DrugEntry(
        1136601,
        "18993",
        "benzonatate",
        1136682,
        "197397",
        "benzonatate 100 MG Oral Capsule",
        100.0,
    ),
    _DrugEntry(
        733301,
        "1827",
        "buspirone",
        1465762,
        "2708991",
        "buspirone hydrochloride 10 MG Oral Capsule",
        10.0,
    ),
    _DrugEntry(
        1786621,
        "2231",
        "cephalexin",
        1786652,
        "197454",
        "cephalexin 500 MG Oral Tablet",
        500.0,
    ),
    _DrugEntry(
        19095164,
        "2418",
        "cholecalciferol",
        19059823,
        "245500",
        "cholecalciferol 0.025 MG Oral Capsule",
        0.025,
    ),
    _DrugEntry(
        1797513,
        "2551",
        "ciprofloxacin",
        1797536,
        "246353",
        "ciprofloxacin 500 MG Oral Capsule",
        500.0,
    ),
    _DrugEntry(
        1000632,
        "2623",
        "clotrimazole",
        1000733,
        "346558",
        "clotrimazole 10 MG Oral Tablet",
        10.0,
    ),
    _DrugEntry(
        1101554,
        "2683",
        "colchicine",
        1101556,
        "197541",
        "colchicine 0.6 MG Oral Tablet",
        0.6,
    ),
    _DrugEntry(
        778711,
        "21949",
        "cyclobenzaprine",
        778765,
        "828348",
        "cyclobenzaprine hydrochloride 10 MG Oral Tablet",
        10.0,
    ),
    _DrugEntry(
        941258,
        "82003",
        "docusate",
        40238221,
        "1099279",
        "docusate sodium 100 MG Oral Tablet",
        100.0,
    ),
    _DrugEntry(
        1738521,
        "3640",
        "doxycycline",
        1738611,
        "348869",
        "doxycycline hyclate 100 MG Delayed Release Oral Capsule",
        100.0,
    ),
    _DrugEntry(
        1548195,
        "4083",
        "estradiol",
        1548198,
        "197658",
        "estradiol 1 MG Oral Tablet",
        1.0,
    ),
    _DrugEntry(
        953076,
        "4278",
        "famotidine",
        19019002,
        "197690",
        "famotidine 20 MG Disintegrating Oral Tablet",
        20.0,
    ),
    _DrugEntry(
        1396131,
        "24947",
        "ferrous sulfate",
        19057006,
        "237506",
        "ferrous sulfate 325 MG Extended Release Oral Capsule",
        325.0,
    ),
    _DrugEntry(
        996416,
        "25025",
        "finasteride",
        19077375,
        "310346",
        "finasteride 5 MG Oral Tablet",
        5.0,
    ),
    _DrugEntry(
        975125,
        "5492",
        "hydrocortisone",
        975168,
        "197782",
        "hydrocortisone 10 MG Oral Tablet",
        10.0,
    ),
    _DrugEntry(
        1154161,
        "88249",
        "montelukast",
        19023368,
        "200224",
        "montelukast 10 MG Oral Tablet",
        10.0,
    ),
    _DrugEntry(
        920293,
        "7454",
        "nitrofurantoin",
        920299,
        "311988",
        "nitrofurantoin 100 MG Oral Tablet",
        100.0,
    ),
    _DrugEntry(
        1000560,
        "26225",
        "ondansetron",
        19005965,
        "104894",
        "ondansetron 4 MG Disintegrating Oral Tablet",
        4.0,
    ),
    _DrugEntry(
        918906,
        "32675",
        "oxybutynin",
        40166446,
        "863639",
        "oxybutynin chloride 5 MG Extended Release Oral Tablet",
        5.0,
    ),
    _DrugEntry(
        19049105,
        "8591",
        "potassium chloride",
        44818279,
        "1536449",
        "potassium chloride 500 MG Effervescent Oral Tablet",
        500.0,
    ),
    _DrugEntry(
        1140643,
        "37418",
        "sumatriptan",
        1140650,
        "313161",
        "sumatriptan 50 MG Oral Tablet",
        50.0,
    ),
    _DrugEntry(
        924566,
        "77492",
        "tamsulosin",
        40166539,
        "863675",
        "tamsulosin hydrochloride 0.4 MG Extended Release Oral Tablet",
        0.4,
    ),
    _DrugEntry(
        742267,
        "38404",
        "topiramate",
        742268,
        "151226",
        "topiramate 50 MG Oral Tablet",
        50.0,
    ),
    _DrugEntry(
        903963,
        "10759",
        "triamcinolone",
        19019893,
        "198303",
        "triamcinolone 4 MG Oral Tablet",
        4.0,
    ),
    _DrugEntry(
        744740,
        "39993",
        "zolpidem",
        40163499,
        "854885",
        "zolpidem tartrate 5 MG Disintegrating Oral Tablet",
        5.0,
    ),
)

# ---------------------------------------------------------------------------
# Verified Regenstrief LOINC & UCUM Measurements and Units
# ---------------------------------------------------------------------------

_UNITS: tuple[tuple[int, str, str], ...] = (
    (8523, "{ratio}", "ratio"),
    (8541, "/min", "per minute"),
    (8554, "%", "percent"),
    (8576, "mg", "milligram"),
    (8582, "cm", "centimeter"),
    (8583, "fL", "femtoliter"),
    (8645, "[U]/L", "unit per liter"),
    (8713, "g/dL", "gram per deciliter"),
    (8723, "mg/g", "milligram per gram"),
    (8725, "ng/L", "nanogram per liter"),
    (8748, "ug/L", "microgram per liter"),
    (8751, "mg/L", "milligram per liter"),
    (8753, "mmol/L", "millimole per liter"),
    (8795, "mL/min", "milliliter per minute"),
    (8840, "mg/dL", "milligram per deciliter"),
    (8842, "ng/mL", "nanogram per milliliter"),
    (8845, "pg/mL", "picogram per milliliter"),
    (8848, "10*3/uL", "thousand per microliter"),
    (8876, "mm[Hg]", "millimeter mercury column"),
    (9040, "10*-3.[iU]/L", "milli-international unit per liter"),
    (9529, "kg", "kilogram"),
    (9531, "kg/m2", "kilogram per square meter"),
    (720870, "mL/min/(173.10*-2.m2)", "milliliter per minute per 1.73 square meter"),
    (45744809, "{actuat}", "Actuation"),
)

_LABS: tuple[_LabEntry, ...] = (
    _LabEntry(
        3038553,
        "39156-5",
        "Body mass index (BMI) [Ratio]",
        "Clinical Observation",
        9531,
        18.5,
        24.9,
    ),
    _LabEntry(
        3004249, "8480-6", "Systolic blood pressure", "Clinical Observation", 8876, 90.0, 120.0
    ),
    _LabEntry(
        3012888, "8462-4", "Diastolic blood pressure", "Clinical Observation", 8876, 60.0, 80.0
    ),
    _LabEntry(
        3004410, "4548-4", "Hemoglobin A1c/Hemoglobin.total in Blood", "Lab Test", 8554, 4.0, 5.6
    ),
    _LabEntry(
        1619025,
        "98979-8",
        "Glomerular filtration rate [Volume Rate/Area] in Serum, Plasma or Blood "
        "by Creatinine-based formula (CKD-EPI 2021)/1.73 sq M",
        "Lab Test",
        720870,
        60.0,
        120.0,
    ),
    _LabEntry(
        3016723, "2160-0", "Creatinine [Mass/volume] in Serum or Plasma", "Lab Test", 8840, 0.6, 1.2
    ),
    _LabEntry(
        3028288,
        "13457-7",
        "Cholesterol in LDL [Mass/volume] in Serum or Plasma by calculation",
        "Lab Test",
        8840,
        50.0,
        100.0,
    ),
    _LabEntry(3000963, "718-7", "Hemoglobin [Mass/volume] in Blood", "Lab Test", 8713, 12.0, 17.5),
    _LabEntry(
        3020460,
        "1988-5",
        "C reactive protein [Mass/volume] in Serum or Plasma",
        "Lab Test",
        8751,
        0.0,
        5.0,
    ),
    _LabEntry(
        36306105,
        "89579-7",
        "Troponin I.cardiac [Mass/volume] in Serum or Plasma by High sensitivity method",
        "Lab Test",
        8725,
        0.0,
        19.0,
    ),
    _LabEntry(3025315, "29463-7", "Body weight", "Clinical Observation", 9529, 50.0, 95.0),
    _LabEntry(3036277, "8302-2", "Body height", "Clinical Observation", 8582, 150.0, 190.0),
    _LabEntry(3027018, "8867-4", "Heart rate", "Clinical Observation", 8541, 60.0, 100.0),
    _LabEntry(
        3004501, "2345-7", "Glucose [Mass/volume] in Serum or Plasma", "Lab Test", 8840, 70.0, 99.0
    ),
    # dgp_version=3 sparse co-ordered lab panels (CBC, BMP/CMP, Lipids, Thyroid, Renal, Acute)
    _LabEntry(
        3000905,
        "6690-2",
        "Leukocytes [#/volume] in Blood by Automated count",
        "Lab Test",
        8848,
        4.0,
        11.0,
    ),
    _LabEntry(
        3024929,
        "777-3",
        "Platelets [#/volume] in Blood by Automated count",
        "Lab Test",
        8848,
        150.0,
        400.0,
    ),
    _LabEntry(
        3023314,
        "4544-3",
        "Hematocrit [Volume Fraction] of Blood by Automated count",
        "Lab Test",
        8554,
        36.0,
        50.0,
    ),
    _LabEntry(
        3023599,
        "787-2",
        "MCV [Entitic mean volume] in Red Blood Cells by Automated count",
        "Lab Test",
        8583,
        80.0,
        100.0,
    ),
    _LabEntry(
        3019550,
        "2951-2",
        "Sodium [Moles/volume] in Serum or Plasma",
        "Lab Test",
        8753,
        136.0,
        145.0,
    ),
    _LabEntry(
        3023103,
        "2823-3",
        "Potassium [Moles/volume] in Serum or Plasma",
        "Lab Test",
        8753,
        3.5,
        5.1,
    ),
    _LabEntry(
        3014576,
        "2075-0",
        "Chloride [Moles/volume] in Serum or Plasma",
        "Lab Test",
        8753,
        98.0,
        107.0,
    ),
    _LabEntry(
        3015632,
        "2028-9",
        "Carbon dioxide, total [Moles/volume] in Serum or Plasma",
        "Lab Test",
        8753,
        22.0,
        29.0,
    ),
    _LabEntry(
        3013682,
        "3094-0",
        "Urea nitrogen [Mass/volume] in Serum or Plasma",
        "Lab Test",
        8840,
        7.0,
        20.0,
    ),
    _LabEntry(
        3006906,
        "17861-6",
        "Calcium [Mass/volume] in Serum or Plasma",
        "Lab Test",
        8840,
        8.6,
        10.2,
    ),
    _LabEntry(
        3006923,
        "1742-6",
        "Alanine aminotransferase [Enzymatic activity/volume] in Serum or Plasma",
        "Lab Test",
        8645,
        7.0,
        45.0,
    ),
    _LabEntry(
        3013721,
        "1920-8",
        "Aspartate aminotransferase [Enzymatic activity/volume] in Serum or Plasma",
        "Lab Test",
        8645,
        8.0,
        40.0,
    ),
    _LabEntry(
        3035995,
        "6768-6",
        "Alkaline phosphatase [Enzymatic activity/volume] in Serum or Plasma",
        "Lab Test",
        8645,
        40.0,
        130.0,
    ),
    _LabEntry(
        3024128,
        "1975-2",
        "Bilirubin.total [Mass/volume] in Serum or Plasma",
        "Lab Test",
        8840,
        0.1,
        1.2,
    ),
    _LabEntry(
        3024561,
        "1751-7",
        "Albumin [Mass/volume] in Serum or Plasma",
        "Lab Test",
        8713,
        3.5,
        5.0,
    ),
    _LabEntry(
        3027114,
        "2093-3",
        "Cholesterol [Mass/volume] in Serum or Plasma",
        "Lab Test",
        8840,
        120.0,
        200.0,
    ),
    _LabEntry(
        3007070,
        "2085-9",
        "Cholesterol in HDL [Mass/volume] in Serum or Plasma",
        "Lab Test",
        8840,
        40.0,
        80.0,
    ),
    _LabEntry(
        3022192,
        "2571-8",
        "Triglyceride [Mass/volume] in Serum or Plasma",
        "Lab Test",
        8840,
        40.0,
        150.0,
    ),
    _LabEntry(
        3009201,
        "3016-3",
        "Thyrotropin [Units/volume] in Serum or Plasma",
        "Lab Test",
        9040,
        0.4,
        4.5,
    ),
    _LabEntry(
        3029187,
        "33762-6",
        "Natriuretic peptide.B prohormone N-Terminal [Mass/volume] in Serum or Plasma",
        "Lab Test",
        8845,
        0.0,
        125.0,
    ),
    _LabEntry(
        3011960,
        "30934-4",
        "Natriuretic peptide B [Mass/volume] in Serum or Plasma",
        "Lab Test",
        8845,
        0.0,
        100.0,
    ),
    _LabEntry(
        3051714,
        "48065-7",
        "Fibrin D-dimer FEU [Mass/volume] in Platelet poor plasma",
        "Lab Test",
        8842,
        0.0,
        500.0,
    ),
    _LabEntry(
        3014111,
        "2524-7",
        "Lactate [Moles/volume] in Serum or Plasma",
        "Lab Test",
        8753,
        0.5,
        2.0,
    ),
    _LabEntry(
        3022217,
        "6301-6",
        "INR in Platelet poor plasma by Coagulation assay",
        "Lab Test",
        8523,
        0.8,
        1.2,
    ),
    _LabEntry(
        3001802,
        "14959-1",
        "Microalbumin/Creatinine [Mass Ratio] in Urine",
        "Lab Test",
        8723,
        0.0,
        30.0,
    ),
    _LabEntry(
        3001122,
        "2276-4",
        "Ferritin [Mass/volume] in Serum or Plasma",
        "Lab Test",
        8842,
        20.0,
        300.0,
    ),
)

# ---------------------------------------------------------------------------
# Verified Structural, Procedure, Observation, Specialty & Metadata Concepts
# ---------------------------------------------------------------------------

_STRUCTURAL_CONCEPTS: tuple[_ConceptRow, ...] = (
    _ConceptRow(
        0, "No matching concept", "Metadata", "None", "Undefined", None, "No matching concept"
    ),
    # Gender
    _ConceptRow(8507, "MALE", "Gender", "Gender", "Gender", "S", "M"),
    _ConceptRow(8532, "FEMALE", "Gender", "Gender", "Gender", "S", "F"),
    # Race
    _ConceptRow(8527, "White", "Race", "Race", "Race", "S", "5"),
    _ConceptRow(8516, "Black or African American", "Race", "Race", "Race", "S", "3"),
    _ConceptRow(8515, "Asian", "Race", "Race", "Race", "S", "2"),
    _ConceptRow(
        8557, "Native Hawaiian or Other Pacific Islander", "Race", "Race", "Race", "S", "4"
    ),
    _ConceptRow(8657, "American Indian or Alaska Native", "Race", "Race", "Race", "S", "1"),
    # Ethnicity
    _ConceptRow(
        38003563, "Hispanic or Latino", "Ethnicity", "Ethnicity", "Ethnicity", "S", "Hispanic"
    ),
    _ConceptRow(
        38003564,
        "Not Hispanic or Latino",
        "Ethnicity",
        "Ethnicity",
        "Ethnicity",
        "S",
        "Not Hispanic",
    ),
    # Visits
    _ConceptRow(9201, "Inpatient Visit", "Visit", "Visit", "Visit", "S", "IP"),
    _ConceptRow(9202, "Outpatient Visit", "Visit", "Visit", "Visit", "S", "OP"),
    _ConceptRow(9203, "Emergency Room Visit", "Visit", "Visit", "Visit", "S", "ER"),
    _ConceptRow(262, "Emergency Room and Inpatient Visit", "Visit", "Visit", "Visit", "S", "ERIP"),
    _ConceptRow(32037, "Intensive Care", "Visit", "Visit", "Visit", "S", "OMOP4822460"),
    # Type concepts (OMOP standard 328xx)
    _ConceptRow(32810, "Claim", "Type Concept", "Type Concept", "Type Concept", "S", "OMOP4976883"),
    _ConceptRow(
        32815,
        "Death Certificate",
        "Type Concept",
        "Type Concept",
        "Type Concept",
        "S",
        "OMOP4976888",
    ),
    _ConceptRow(32817, "EHR", "Type Concept", "Type Concept", "Type Concept", "S", "OMOP4976890"),
    _ConceptRow(
        32818,
        "EHR administration record",
        "Type Concept",
        "Type Concept",
        "Type Concept",
        "S",
        "OMOP4976891",
    ),
    _ConceptRow(
        32827,
        "EHR encounter record",
        "Type Concept",
        "Type Concept",
        "Type Concept",
        "S",
        "OMOP4976900",
    ),
    _ConceptRow(
        32838,
        "EHR prescription",
        "Type Concept",
        "Type Concept",
        "Type Concept",
        "S",
        "OMOP4976911",
    ),
    _ConceptRow(
        32840,
        "EHR problem list",
        "Type Concept",
        "Type Concept",
        "Type Concept",
        "S",
        "OMOP4976913",
    ),
    _ConceptRow(32856, "Lab", "Type Concept", "Type Concept", "Type Concept", "S", "OMOP4976929"),
    _ConceptRow(
        32869, "Pharmacy claim", "Type Concept", "Type Concept", "Type Concept", "S", "OMOP4976942"
    ),
    _ConceptRow(
        32882,
        "Standard algorithm",
        "Type Concept",
        "Type Concept",
        "Type Concept",
        "S",
        "OMOP4976955",
    ),
    # Condition Status
    _ConceptRow(
        32902,
        "Primary diagnosis",
        "Condition Status",
        "Condition Status",
        "Condition Status",
        "S",
        "OMOP4976972",
    ),
    _ConceptRow(
        32908,
        "Secondary diagnosis",
        "Condition Status",
        "Condition Status",
        "Condition Status",
        "S",
        "OMOP4976978",
    ),
    # CDM version concepts (standard_concept='S', verified against OHDSI Athena 2026-10b)
    _ConceptRow(756265, "OMOP CDM Version 5.4.0", "Metadata", "CDM", "CDM", "S", "CDM v5.4.0"),
    _ConceptRow(902984, "OMOP CDM Version 5.5.0", "Metadata", "CDM", "CDM", "S", "CDM v5.5.0"),
    _ConceptRow(
        4180186,
        "Synthetic qualifier: English language",
        "Language",
        "SNOMED",
        "Qualifier Value",
        "S",
        "CORE_LANG_EN",
    ),
    # Clinical Finding root (for Concepts("condition", ancestors=True))
    _ConceptRow(
        441840,
        "Synthetic root: clinical finding",
        "Condition",
        "SNOMED",
        "Clinical Finding",
        "S",
        "CORE_ROOT_441840",
    ),
    # Verified Standard Procedures (real Athena SNOMED standard IDs, clean-room synthetic labels)
    _ConceptRow(
        4036803,
        "Synthetic procedure: general medical exam",
        "Procedure",
        "SNOMED",
        "Procedure",
        "S",
        "CORE_PROC_4036803",
    ),
    _ConceptRow(
        4163951,
        "Synthetic procedure: electrocardiogram",
        "Procedure",
        "SNOMED",
        "Procedure",
        "S",
        "CORE_PROC_4163951",
    ),
    _ConceptRow(
        4294382,
        "Synthetic procedure: upper GI endoscopy",
        "Procedure",
        "SNOMED",
        "Procedure",
        "S",
        "CORE_PROC_4294382",
    ),
    # Additional dgp_version=3 standard SNOMED pathway procedures (verified Athena 2026-10b IDs)
    _ConceptRow(
        4163872,
        "Synthetic procedure: chest radiography",
        "Procedure",
        "SNOMED",
        "Procedure",
        "S",
        "CORE_PROC_4163872",
    ),
    _ConceptRow(
        4230911,
        "Synthetic procedure: echocardiography",
        "Procedure",
        "SNOMED",
        "Procedure",
        "S",
        "CORE_PROC_4230911",
    ),
    _ConceptRow(
        4216130,
        "Synthetic procedure: percutaneous coronary intervention",
        "Procedure",
        "SNOMED",
        "Procedure",
        "S",
        "CORE_PROC_4216130",
    ),
    _ConceptRow(
        4171675,
        "Synthetic procedure: coronary angiography",
        "Procedure",
        "SNOMED",
        "Procedure",
        "S",
        "CORE_PROC_4171675",
    ),
    _ConceptRow(
        4125350,
        "Synthetic procedure: cranial computed tomography",
        "Procedure",
        "SNOMED",
        "Procedure",
        "S",
        "CORE_PROC_4125350",
    ),
    _ConceptRow(
        37311324,
        "Synthetic procedure: brain magnetic resonance imaging",
        "Procedure",
        "SNOMED",
        "Procedure",
        "S",
        "CORE_PROC_37311324",
    ),
    _ConceptRow(
        4249893,
        "Synthetic procedure: colonoscopy",
        "Procedure",
        "SNOMED",
        "Procedure",
        "S",
        "CORE_PROC_4249893",
    ),
    _ConceptRow(
        4133840,
        "Synthetic procedure: spirometry",
        "Procedure",
        "SNOMED",
        "Procedure",
        "S",
        "CORE_PROC_4133840",
    ),
    _ConceptRow(
        42690466,
        "Synthetic procedure: renal bladder ultrasonography",
        "Procedure",
        "SNOMED",
        "Procedure",
        "S",
        "CORE_PROC_42690466",
    ),
    _ConceptRow(
        4332170,
        "Synthetic procedure: venipuncture",
        "Procedure",
        "SNOMED",
        "Procedure",
        "S",
        "CORE_PROC_4332170",
    ),
    _ConceptRow(
        4201612,
        "Synthetic procedure: ophthalmoscopy",
        "Procedure",
        "SNOMED",
        "Procedure",
        "S",
        "CORE_PROC_4201612",
    ),
    _ConceptRow(
        4120120,
        "Synthetic procedure: hemodialysis",
        "Procedure",
        "SNOMED",
        "Procedure",
        "S",
        "CORE_PROC_4120120",
    ),
    _ConceptRow(
        37158404,
        "Synthetic procedure: invasive mechanical ventilation",
        "Procedure",
        "SNOMED",
        "Procedure",
        "S",
        "CORE_PROC_37158404",
    ),
    _ConceptRow(
        4323715,
        "Synthetic procedure: red blood cell transfusion",
        "Procedure",
        "SNOMED",
        "Procedure",
        "S",
        "CORE_PROC_4323715",
    ),
    _ConceptRow(
        4238738,
        "Synthetic procedure: physical therapy",
        "Procedure",
        "SNOMED",
        "Procedure",
        "S",
        "CORE_PROC_4238738",
    ),
    _ConceptRow(
        1242258,
        "Synthetic procedure: cognitive assessment",
        "Procedure",
        "SNOMED",
        "Procedure",
        "S",
        "CORE_PROC_1242258",
    ),
    _ConceptRow(
        37017298,
        "Synthetic procedure: thoracic computed tomography",
        "Procedure",
        "SNOMED",
        "Procedure",
        "S",
        "CORE_PROC_37017298",
    ),
    _ConceptRow(
        37152177,
        "Synthetic procedure: carotid duplex ultrasonography",
        "Procedure",
        "SNOMED",
        "Procedure",
        "S",
        "CORE_PROC_37152177",
    ),
    _ConceptRow(
        4187078,
        "Synthetic procedure: electrocardiographic monitoring",
        "Procedure",
        "SNOMED",
        "Procedure",
        "S",
        "CORE_PROC_4187078",
    ),
    _ConceptRow(
        4233386,
        "Synthetic procedure: arthrocentesis",
        "Procedure",
        "SNOMED",
        "Procedure",
        "S",
        "CORE_PROC_4233386",
    ),
    # Verified Standard LOINC Observations & Answers (for MeasObsValueAsConcept)
    _ConceptRow(
        43054909,
        "Tobacco smoking status",
        "Observation",
        "LOINC",
        "Clinical Observation",
        "S",
        "72166-2",
    ),
    _ConceptRow(45879404, "Never smoker", "Meas Value", "LOINC", "Answer", "S", "LA18978-9"),
    _ConceptRow(45883458, "Former smoker", "Meas Value", "LOINC", "Answer", "S", "LA15920-4"),
    _ConceptRow(
        45881517, "Current every day smoker", "Meas Value", "LOINC", "Answer", "S", "LA18976-3"
    ),
    _ConceptRow(
        648994, "Alcohol use", "Observation", "LOINC", "Clinical Observation", "S", "111840-5"
    ),
    # Verified Medicare Specialties (exact Athena 2026-10b concept_codes: '1', '11', '6')
    _ConceptRow(
        38004446,
        "General Practice",
        "Provider",
        "Medicare Specialty",
        "Physician Specialty",
        "S",
        "1",
    ),
    _ConceptRow(
        38004456,
        "Internal Medicine",
        "Provider",
        "Medicare Specialty",
        "Physician Specialty",
        "S",
        "11",
    ),
    _ConceptRow(
        38004451, "Cardiology", "Provider", "Medicare Specialty", "Physician Specialty", "S", "6"
    ),
    # Verified Route of administration
    _ConceptRow(
        4132161,
        "Synthetic qualifier: oral route",
        "Route",
        "SNOMED",
        "Qualifier Value",
        "S",
        "CORE_ROUTE_ORAL",
    ),
)

# ---------------------------------------------------------------------------
# Authoritative Structural Metadata Tables (verified vs GiBleed_5.5 / Hecate)
# Every referenced metadata concept_id is materialized in concept.parquet so
# vocabulary / domain / concept_class / relationship have ZERO dangling FKs.
# ---------------------------------------------------------------------------

_VOCABULARY_DEFS: tuple[tuple[str, str, str, str | None, int], ...] = (
    ("None", "OMOP Standardized Vocabularies", "OMOP generated", "v5.0 omopsim-0.1", 44819096),
    (
        "SNOMED",
        "SNOMED surrogate concept IDs (clean-room labels)",
        "https://ohdsi.github.io/CommonDataModel/",
        "omopsim-core-0.1",
        44819097,
    ),
    (
        "RxNorm",
        "RxNorm (NLM)",
        "https://www.nlm.nih.gov/research/umls/rxnorm/",
        "RxNorm Prescribable",
        44819104,
    ),
    (
        "LOINC",
        "Logical Observation Identifiers Names and Codes (Regenstrief Institute)",
        "https://loinc.org/",
        "LOINC open",
        44819102,
    ),
    (
        "UCUM",
        "Unified Code for Units of Measure (Regenstrief Institute)",
        "https://ucum.org/",
        "UCUM open",
        44819107,
    ),
    (
        "ICD10CM",
        "International Classification of Diseases, Tenth Revision, Clinical Modification (NCHS)",
        "https://www.cdc.gov/nchs/icd/",
        "ICD10CM FY2025",
        44819098,
    ),
    (
        "ICD9CM",
        "International Classification of Diseases, Ninth Revision, Clinical Modification (NCHS)",
        "https://www.cdc.gov/nchs/icd/",
        "ICD9CM v32",
        5046,
    ),
    ("Gender", "OMOP Gender", "OMOP generated", None, 44819108),
    ("Race", "Race and Ethnicity Code Set (USBC)", "https://www.cdc.gov/", "Version 1.0", 44819109),
    ("Ethnicity", "OMOP Ethnicity", "OMOP generated", None, 44819134),
    ("Visit", "OMOP Visit", "OMOP generated", None, 44819119),
    ("Type Concept", "OMOP Type Concept", "OMOP generated", None, 32808),
    ("Condition Status", "OMOP Condition Status", "OMOP generated", None, 32887),
    ("Medicare Specialty", "Medicare Specialty", "OMOP generated", None, 44819138),
    (
        "CDM",
        "OMOP Common Data Model",
        "https://github.com/OHDSI/CommonDataModel",
        "CDM v5.4 / v5.5",
        32485,
    ),
    ("Domain", "OMOP Domain", "OMOP generated", None, 44819147),
    ("Vocabulary", "OMOP Vocabulary", "OMOP generated", None, 44819232),
    ("Concept Class", "OMOP Concept Class", "OMOP generated", None, 44819233),
    ("Relationship", "OMOP Relationship", "OMOP generated", None, 44819235),
    (
        "omopsim_bg",
        "omopsim Tier-0 Local Synthetic Background Conditions",
        "https://github.com/egillax/omopsim",
        "omopsim-0.1",
        2_000_000_001,
    ),
)

_DOMAIN_DEFS: tuple[tuple[str, str, int], ...] = (
    ("Condition", "Condition", 19),
    ("Drug", "Drug", 13),
    ("Measurement", "Measurement", 21),
    ("Meas Value", "Measurement value", 24),
    ("Observation", "Observation", 27),
    ("Procedure", "Procedure", 10),
    ("Visit", "Visit", 8),
    ("Gender", "Gender", 2),
    ("Race", "Race", 3),
    ("Ethnicity", "Ethnicity", 4),
    ("Unit", "Unit", 16),
    ("Type Concept", "Type Concept", 58),
    ("Condition Status", "Condition Status", 32889),
    ("Metadata", "Metadata", 7),
    ("Language", "Language", 33068),
    ("Provider", "Provider", 33),
    ("Route", "Route Of Administration", 15),
)

_CONCEPT_CLASS_DEFS: tuple[tuple[str, str, int], ...] = (
    ("Undefined", "Undefined", 44819044),
    ("Disorder", "Disorder", 33099),
    ("Clinical Finding", "Clinical Finding", 44818997),
    ("Ingredient", "Ingredient", 44818981),
    ("Clinical Drug", "Semantic Clinical Drug", 44819028),
    ("Lab Test", "Laboratory Class", 45754678),
    ("Clinical Observation", "Clinical Class", 45754679),
    ("Answer", "Answers", 45754682),
    ("Unit", "Unit", 44819072),
    ("Procedure", "Procedure", 44819080),
    ("Visit", "OMOP Visit", 44819023),
    ("Gender", "Gender", 44819086),
    ("Race", "Race", 44819030),
    ("Ethnicity", "Ethnicity", 44819035),
    ("Type Concept", "Type Concept", 581453),
    ("Condition Status", "OMOP Condition Status", 32888),
    ("Physician Specialty", "OMOP Physician Specialty", 32576),
    ("CDM", "CDM", 32522),
    ("Qualifier Value", "Qualifier Value", 44819021),
    ("Domain", "Domain", 44819025),
    ("Vocabulary", "OMOP Vocabulary", 44819279),
    ("Concept Class", "OMOP Concept Class", 44819247),
    ("Relationship", "OMOP Relationship", 44819274),
    ("3-char nonbill code", "3-character non-billing code", 46233658),
    ("4-char nonbill code", "4-character non-billing code", 46233659),
    ("3-char billing code", "3-character billing code", 46233663),
    ("4-char billing code", "4-character billing code", 46233664),
    ("5-char billing code", "5-character billing code", 46233665),
    ("6-char billing code", "6-character billing code", 46233666),
    ("7-char billing code", "7-character billing code", 46233667),
    ("3-dig billing code", "3-digit billing code", 45754868),
    ("4-dig billing code", "4-digit billing code", 45754869),
    ("5-dig billing code", "5-digit billing code", 45754870),
    ("3-dig nonbill code", "3-digit non-billing code", 45754876),
    ("4-dig nonbill code", "4-digit non-billing code", 45754877),
)

# Exact Athena relationship flags & relationship_concept_ids (verified vs GiBleed_5.5)
_RELATIONSHIP_DEFS: tuple[tuple[str, str, str, str, str, int], ...] = (
    ("Maps to", "Non-standard to Standard map (OMOP)", "0", "0", "Mapped from", 44818977),
    ("Mapped from", "Standard to Non-standard map (OMOP)", "0", "0", "Maps to", 44818976),
    ("Is a", "Is a", "0", "0", "Subsumes", 44818821),
    ("Subsumes", "Subsumes", "1", "1", "Is a", 44818723),
    ("RxNorm has ing", "Has ingredient (RxNorm)", "1", "0", "RxNorm ing of", 44818719),
    ("RxNorm ing of", "Ingredient of (RxNorm)", "1", "1", "RxNorm has ing", 44818817),
)

# 10 synthetic background organ-system groups + 1,200 Zipf background conditions
# Stored explicitly in local custom vocabulary `omopsim_bg` (OMOP reserved range >= 2_000_000_000).
BG_GROUP_BASE_ID: int = 2_000_000_100
BG_COND_BASE_ID: int = 2_000_001_000
BG_COND_COUNT: int = 1_200

_BG_ORGAN_SYSTEMS: tuple[str, ...] = (
    "Cardiovascular",
    "Endocrine & Metabolic",
    "Respiratory",
    "Gastrointestinal",
    "Musculoskeletal",
    "Neurological",
    "Dermatological",
    "Genitourinary",
    "Ophthalmological & ENT",
    "General & Symptom",
)


def build_core_vocab_tables() -> dict[str, pa.Table]:
    """Build all 12 OMOP CDM v5.4 / v5.5 Tier-0 clean-room vocabulary Arrow tables."""
    concepts: dict[int, _ConceptRow] = {}
    rel_rows: set[tuple[int, int, str]] = set()
    anc_rows: dict[tuple[int, int], tuple[int, int]] = {}
    # (drug_id, ingredient_id, amount_val, amount_unit, num_val, num_unit, den_val, den_unit)
    strength_rows: list[
        tuple[
            int,
            int,
            float | None,
            int | None,
            float | None,
            int | None,
            float | None,
            int | None,
        ]
    ] = []

    def add_concept(row: _ConceptRow) -> None:
        concepts[row.concept_id] = row

    def add_anc(anc: int, desc: int, min_sep: int, max_sep: int) -> None:
        key = (anc, desc)
        prev = anc_rows.get(key)
        if prev is None:
            anc_rows[key] = (min_sep, max_sep)
        else:
            anc_rows[key] = (min(prev[0], min_sep), max(prev[1], max_sep))

    # 1. Structural concepts + Units + Labs
    for row in _STRUCTURAL_CONCEPTS:
        add_concept(row)
    for uid, code, name in _UNITS:
        add_concept(_ConceptRow(uid, name, "Unit", "UCUM", "Unit", "S", code))
    for lab in _LABS:
        add_concept(
            _ConceptRow(
                lab.concept_id,
                lab.name,
                "Measurement",
                "LOINC",
                lab.concept_class_id,
                "S",
                lab.loinc_code,
            )
        )

    # 2. Metadata concepts referenced by vocabulary / domain / concept_class / relationship
    # (uses Athena's standard 'OMOP generated' concept_code and eliminates dangling metadata FKs)
    for vid, vname, _vref, _vver, vcid in _VOCABULARY_DEFS:
        if vcid not in concepts:
            code = "OMOP generated" if vcid < 2_000_000_000 else f"OMOP_VOCAB_{vid}"
            add_concept(
                _ConceptRow(vcid, vname, "Metadata", "Vocabulary", "Vocabulary", None, code)
            )
    for _did, dname, dcid in _DOMAIN_DEFS:
        if dcid not in concepts:
            add_concept(
                _ConceptRow(dcid, dname, "Metadata", "Domain", "Domain", None, "OMOP generated")
            )
    for _ccid, ccname, cccid in _CONCEPT_CLASS_DEFS:
        if cccid not in concepts:
            cc_code = {45754678: "1", 45754679: "2"}.get(cccid, "OMOP generated")
            add_concept(
                _ConceptRow(
                    cccid,
                    ccname,
                    "Metadata",
                    "Concept Class",
                    "Concept Class",
                    None,
                    cc_code,
                )
            )
    for _rid, rname, _ih, _da, _rev, rcid in _RELATIONSHIP_DEFS:
        if rcid not in concepts:
            add_concept(
                _ConceptRow(
                    rcid,
                    rname,
                    "Metadata",
                    "Relationship",
                    "Relationship",
                    None,
                    "OMOP generated",
                )
            )

    # 3. Condition parents (exact Athena standard_concept & concept_class_id, clean-room labels)
    add_anc(441840, 441840, 0, 0)
    for pid, pname, pclass, pstd in _CONDITION_PARENTS:
        add_concept(_ConceptRow(pid, pname, "Condition", "SNOMED", pclass, pstd, f"CORE_GRP_{pid}"))
        if pstd == "S":
            add_anc(pid, pid, 0, 0)

    # 4. Conditions + verified active Athena ICD-10-CM & ICD-9-CM source codes + Maps to
    for entry in _CONDITIONS:
        add_concept(
            _ConceptRow(
                entry.concept_id,
                entry.name,
                "Condition",
                "SNOMED",
                entry.concept_class_id,
                "S",
                f"CORE_COND_{entry.concept_id}",
            )
        )
        add_anc(entry.concept_id, entry.concept_id, 0, 0)

        if entry.icd10 is not None:
            add_concept(
                _ConceptRow(
                    entry.icd10.concept_id,
                    entry.icd10.name,
                    "Condition",
                    "ICD10CM",
                    entry.icd10.concept_class_id,
                    None,
                    entry.icd10.code,
                )
            )
            rel_rows.add((entry.icd10.concept_id, entry.concept_id, "Maps to"))
            rel_rows.add((entry.concept_id, entry.icd10.concept_id, "Mapped from"))

        if entry.icd9 is not None:
            add_concept(
                _ConceptRow(
                    entry.icd9.concept_id,
                    entry.icd9.name,
                    "Condition",
                    "ICD9CM",
                    entry.icd9.concept_class_id,
                    None,
                    entry.icd9.code,
                )
            )
            rel_rows.add((entry.icd9.concept_id, entry.concept_id, "Maps to"))
            rel_rows.add((entry.concept_id, entry.icd9.concept_id, "Mapped from"))

    # Additional verified multi-target / parent Athena Maps-to edges (incl. ICD9CM '250.4' DCSI)
    for extra in _EXTRA_ICD_MAPS:
        add_concept(
            _ConceptRow(
                extra.icd.concept_id,
                extra.icd.name,
                "Condition",
                extra.vocabulary_id,
                extra.icd.concept_class_id,
                None,
                extra.icd.code,
            )
        )
        for target_id in extra.target_ids:
            rel_rows.add((extra.icd.concept_id, target_id, "Maps to"))
            rel_rows.add((target_id, extra.icd.concept_id, "Mapped from"))
    # Exact Athena multi-target Maps-to: ICD10CM E11.21 (45591027) -> both 443731 & 201826
    rel_rows.add((45591027, 201826, "Maps to"))
    rel_rows.add((201826, 45591027, "Mapped from"))

    # Exact Athena 2026-10b non-self CONCEPT_ANCESTOR closure across all Tier-0 non-custom concepts
    for anc_id, desc_id, min_sep, max_sep in (
        *_ATHENA_NON_CUSTOM_ANCESTORS,
        (902984, 756265, 4, 4),
        (38004456, 38004451, 2, 2),
    ):
        add_anc(anc_id, desc_id, min_sep, max_sep)
        if min_sep == 1:
            rel_rows.add((desc_id, anc_id, "Is a"))
            rel_rows.add((anc_id, desc_id, "Subsumes"))

    # 5. Verified RxNorm Ingredients + Clinical Drugs + drug_strength (NO WHO ATC in Tier-0)
    for d in _DRUGS:
        add_concept(
            _ConceptRow(
                d.ingredient_id,
                d.ingredient_name,
                "Drug",
                "RxNorm",
                "Ingredient",
                "S",
                d.ingredient_rxcui,
            )
        )
        add_concept(
            _ConceptRow(
                d.drug_id,
                d.drug_name,
                "Drug",
                "RxNorm",
                "Clinical Drug",
                "S",
                d.drug_rxcui,
            )
        )
        # Exact Athena 2026-10b Ingredient -> Clinical Drug ancestor levels (2, 3)
        add_anc(d.ingredient_id, d.drug_id, 2, 3)
        if d.drug_id == 42903088:
            # Exact Athena DRUG_STRENGTH for albuterol 0.09 MG/ACTUAT Metered Dose Inhaler
            strength_rows.append(
                (d.drug_id, d.ingredient_id, None, None, 0.09, 8576, None, 45744809)
            )
        else:
            strength_rows.append(
                (d.drug_id, d.ingredient_id, d.amount_mg, 8576, None, None, None, None)
            )

    # 6. Complete Athena self-ancestor (0, 0) & self Maps-to/Mapped-from for all standard concepts
    for cid, crow in concepts.items():
        if 0 < cid < 2_000_000_000 and crow.standard_concept == "S":
            add_anc(cid, cid, 0, 0)
            rel_rows.add((cid, cid, "Maps to"))
            rel_rows.add((cid, cid, "Mapped from"))

    # 7. 1,200 Tier-0 local Zipf background conditions under dedicated `omopsim_bg` vocabulary
    for g_idx, organ in enumerate(_BG_ORGAN_SYSTEMS):
        gid = BG_GROUP_BASE_ID + g_idx
        add_concept(
            _ConceptRow(
                gid,
                f"{organ} clinical condition group",
                "Condition",
                "omopsim_bg",
                "Clinical Finding",
                "S",
                f"OMOPSIM_BG_GRP_{g_idx:02d}",
            )
        )
        add_anc(gid, gid, 0, 0)
        add_anc(441840, gid, 3, 3)
        rel_rows.add((gid, 441840, "Is a"))
        rel_rows.add((441840, gid, "Subsumes"))

    for idx in range(BG_COND_COUNT):
        cid = BG_COND_BASE_ID + idx
        g_idx = idx % len(_BG_ORGAN_SYSTEMS)
        gid = BG_GROUP_BASE_ID + g_idx
        organ = _BG_ORGAN_SYSTEMS[g_idx]
        add_concept(
            _ConceptRow(
                cid,
                f"{organ} background condition {idx + 1:04d}",
                "Condition",
                "omopsim_bg",
                "Clinical Finding",
                "S",
                f"OMOPSIM_BG_{idx + 1:04d}",
            )
        )
        add_anc(cid, cid, 0, 0)
        add_anc(gid, cid, 1, 1)
        add_anc(441840, cid, 4, 4)
        rel_rows.add((cid, gid, "Is a"))
        rel_rows.add((gid, cid, "Subsumes"))

    # Materialize deterministic sorted Arrow tables matching exact OMOP NOT NULL schemas
    sorted_concepts = [concepts[k] for k in sorted(concepts)]
    concept_table = pa.table(
        {
            "concept_id": pa.array([c.concept_id for c in sorted_concepts], type=pa.int32()),
            "concept_name": pa.array([c.concept_name for c in sorted_concepts], type=pa.string()),
            "domain_id": pa.array([c.domain_id for c in sorted_concepts], type=pa.string()),
            "vocabulary_id": pa.array([c.vocabulary_id for c in sorted_concepts], type=pa.string()),
            "concept_class_id": pa.array(
                [c.concept_class_id for c in sorted_concepts], type=pa.string()
            ),
            "standard_concept": pa.array(
                [c.standard_concept for c in sorted_concepts], type=pa.string()
            ),
            "concept_code": pa.array([c.concept_code for c in sorted_concepts], type=pa.string()),
            "valid_start_date": pa.array([_VALID_START] * len(sorted_concepts), type=pa.date32()),
            "valid_end_date": pa.array([_VALID_END] * len(sorted_concepts), type=pa.date32()),
            "invalid_reason": pa.array([None] * len(sorted_concepts), type=pa.string()),
        },
        schema=CONCEPT_SCHEMA,
    )

    vocabulary_table = pa.table(
        {
            "vocabulary_id": pa.array([v[0] for v in _VOCABULARY_DEFS], type=pa.string()),
            "vocabulary_name": pa.array([v[1] for v in _VOCABULARY_DEFS], type=pa.string()),
            "vocabulary_reference": pa.array([v[2] for v in _VOCABULARY_DEFS], type=pa.string()),
            "vocabulary_version": pa.array([v[3] for v in _VOCABULARY_DEFS], type=pa.string()),
            "vocabulary_concept_id": pa.array([v[4] for v in _VOCABULARY_DEFS], type=pa.int32()),
        },
        schema=VOCABULARY_SCHEMA,
    )

    domain_table = pa.table(
        {
            "domain_id": pa.array([d[0] for d in _DOMAIN_DEFS], type=pa.string()),
            "domain_name": pa.array([d[1] for d in _DOMAIN_DEFS], type=pa.string()),
            "domain_concept_id": pa.array([d[2] for d in _DOMAIN_DEFS], type=pa.int32()),
        },
        schema=DOMAIN_SCHEMA,
    )

    concept_class_table = pa.table(
        {
            "concept_class_id": pa.array([c[0] for c in _CONCEPT_CLASS_DEFS], type=pa.string()),
            "concept_class_name": pa.array([c[1] for c in _CONCEPT_CLASS_DEFS], type=pa.string()),
            "concept_class_concept_id": pa.array(
                [c[2] for c in _CONCEPT_CLASS_DEFS], type=pa.int32()
            ),
        },
        schema=CONCEPT_CLASS_SCHEMA,
    )

    relationship_table = pa.table(
        {
            "relationship_id": pa.array([r[0] for r in _RELATIONSHIP_DEFS], type=pa.string()),
            "relationship_name": pa.array([r[1] for r in _RELATIONSHIP_DEFS], type=pa.string()),
            "is_hierarchical": pa.array([r[2] for r in _RELATIONSHIP_DEFS], type=pa.string()),
            "defines_ancestry": pa.array([r[3] for r in _RELATIONSHIP_DEFS], type=pa.string()),
            "reverse_relationship_id": pa.array(
                [r[4] for r in _RELATIONSHIP_DEFS], type=pa.string()
            ),
            "relationship_concept_id": pa.array(
                [r[5] for r in _RELATIONSHIP_DEFS], type=pa.int32()
            ),
        },
        schema=RELATIONSHIP_SCHEMA,
    )

    sorted_rels = sorted(rel_rows)
    concept_relationship_table = pa.table(
        {
            "concept_id_1": pa.array([r[0] for r in sorted_rels], type=pa.int32()),
            "concept_id_2": pa.array([r[1] for r in sorted_rels], type=pa.int32()),
            "relationship_id": pa.array([r[2] for r in sorted_rels], type=pa.string()),
            "valid_start_date": pa.array([_VALID_START] * len(sorted_rels), type=pa.date32()),
            "valid_end_date": pa.array([_VALID_END] * len(sorted_rels), type=pa.date32()),
            "invalid_reason": pa.array([None] * len(sorted_rels), type=pa.string()),
        },
        schema=CONCEPT_RELATIONSHIP_SCHEMA,
    )

    sorted_anc = sorted(anc_rows.items())
    concept_ancestor_table = pa.table(
        {
            "ancestor_concept_id": pa.array([k[0] for k, _ in sorted_anc], type=pa.int32()),
            "descendant_concept_id": pa.array([k[1] for k, _ in sorted_anc], type=pa.int32()),
            "min_levels_of_separation": pa.array([v[0] for _, v in sorted_anc], type=pa.int32()),
            "max_levels_of_separation": pa.array([v[1] for _, v in sorted_anc], type=pa.int32()),
        },
        schema=CONCEPT_ANCESTOR_SCHEMA,
    )

    concept_synonym_table = pa.table(
        {
            "concept_id": pa.array([], type=pa.int32()),
            "concept_synonym_name": pa.array([], type=pa.string()),
            "language_concept_id": pa.array([], type=pa.int32()),
        },
        schema=CONCEPT_SYNONYM_SCHEMA,
    )

    drug_strength_table = pa.table(
        {
            "drug_concept_id": pa.array([r[0] for r in strength_rows], type=pa.int32()),
            "ingredient_concept_id": pa.array([r[1] for r in strength_rows], type=pa.int32()),
            "amount_value": pa.array([r[2] for r in strength_rows], type=pa.float64()),
            "amount_unit_concept_id": pa.array([r[3] for r in strength_rows], type=pa.int32()),
            "numerator_value": pa.array([r[4] for r in strength_rows], type=pa.float64()),
            "numerator_unit_concept_id": pa.array([r[5] for r in strength_rows], type=pa.int32()),
            "denominator_value": pa.array([r[6] for r in strength_rows], type=pa.float64()),
            "denominator_unit_concept_id": pa.array([r[7] for r in strength_rows], type=pa.int32()),
            "box_size": pa.array([None] * len(strength_rows), type=pa.int32()),
            "valid_start_date": pa.array([_VALID_START] * len(strength_rows), type=pa.date32()),
            "valid_end_date": pa.array([_VALID_END] * len(strength_rows), type=pa.date32()),
            "invalid_reason": pa.array([None] * len(strength_rows), type=pa.string()),
        },
        schema=DRUG_STRENGTH_SCHEMA,
    )

    pack_content_table = pa.table(
        {
            "pack_concept_id": pa.array([], type=pa.int32()),
            "drug_concept_id": pa.array([], type=pa.int32()),
            "amount": pa.array([], type=pa.int32()),
            "box_size": pa.array([], type=pa.int32()),
        },
        schema=PACK_CONTENT_SCHEMA,
    )

    concept_metadata_table = pa.table(
        {
            "concept_id": pa.array([], type=pa.int32()),
            "concept_category": pa.array([], type=pa.string()),
            "reuse_status": pa.array([], type=pa.string()),
        },
        schema=CONCEPT_METADATA_SCHEMA,
    )

    concept_relationship_metadata_table = pa.table(
        {
            "concept_id_1": pa.array([], type=pa.int32()),
            "concept_id_2": pa.array([], type=pa.int32()),
            "relationship_id": pa.array([], type=pa.string()),
            "relationship_predicate_id": pa.array([], type=pa.string()),
            "relationship_group": pa.array([], type=pa.int32()),
            "mapping_source": pa.array([], type=pa.string()),
            "confidence": pa.array([], type=pa.float64()),
            "mapping_tool": pa.array([], type=pa.string()),
            "mapper": pa.array([], type=pa.string()),
            "reviewer": pa.array([], type=pa.string()),
        },
        schema=CONCEPT_RELATIONSHIP_METADATA_SCHEMA,
    )

    return {
        "concept": concept_table,
        "vocabulary": vocabulary_table,
        "domain": domain_table,
        "concept_class": concept_class_table,
        "relationship": relationship_table,
        "concept_relationship": concept_relationship_table,
        "concept_ancestor": concept_ancestor_table,
        "concept_synonym": concept_synonym_table,
        "drug_strength": drug_strength_table,
        "pack_content": pack_content_table,
        "concept_metadata": concept_metadata_table,
        "concept_relationship_metadata": concept_relationship_metadata_table,
    }


def write_core_vocab_bundle(out_dir: Path) -> Path:
    """Materialize all 12 Tier-0 vocabulary Parquet tables into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = build_core_vocab_tables()
    for name, table in tables.items():
        pq.write_table(table, out_dir / f"{name}.parquet", compression="zstd")
    return out_dir


if __name__ == "__main__":
    target = Path(__file__).resolve().parent.parent / "src" / "omopsim" / "vocab" / "_core"
    write_core_vocab_bundle(target)
    print(f"Wrote Tier-0 core vocabulary bundle to {target}")
