"""Deterministic builder for the bundled Tier-0 clean-room OMOP v5.4 vocabulary.

Licensing invariant (see ``design/vocab_manifest.md``):
- OMOP structural vocabularies: OHDSI Apache-2.0.
- RxNorm Current Prescribable Content, ICD-10-CM, ICD-9-CM, CVX: US Public Domain.
- LOINC & UCUM: Regenstrief open license (attributed in ``NOTICE``).
- SNOMED & ATC rows: emit real OHDSI Apache-2.0 surrogate ``concept_id`` integers
  with clean-room English display names, non-proprietary placeholder codes for SNOMED,
  and a self-authored grouping hierarchy covering ``RiskScore``, ``Concepts(ancestors=True)``,
  and all built-in clinical pathways. No copyrighted SNOMED CT FSNs/codes or full WHO ATC
  databases are redistributed.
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
# Arrow schemas matching OMOP CDM v5.4 vocabulary tables exactly
# ---------------------------------------------------------------------------

CONCEPT_SCHEMA = pa.schema(
    [
        ("concept_id", pa.int32()),
        ("concept_name", pa.string()),
        ("domain_id", pa.string()),
        ("vocabulary_id", pa.string()),
        ("concept_class_id", pa.string()),
        ("standard_concept", pa.string()),
        ("concept_code", pa.string()),
        ("valid_start_date", pa.date32()),
        ("valid_end_date", pa.date32()),
        ("invalid_reason", pa.string()),
    ]
)

VOCABULARY_SCHEMA = pa.schema(
    [
        ("vocabulary_id", pa.string()),
        ("vocabulary_name", pa.string()),
        ("vocabulary_reference", pa.string()),
        ("vocabulary_version", pa.string()),
        ("vocabulary_concept_id", pa.int32()),
    ]
)

DOMAIN_SCHEMA = pa.schema(
    [
        ("domain_id", pa.string()),
        ("domain_name", pa.string()),
        ("domain_concept_id", pa.int32()),
    ]
)

CONCEPT_CLASS_SCHEMA = pa.schema(
    [
        ("concept_class_id", pa.string()),
        ("concept_class_name", pa.string()),
        ("concept_class_concept_id", pa.int32()),
    ]
)

RELATIONSHIP_SCHEMA = pa.schema(
    [
        ("relationship_id", pa.string()),
        ("relationship_name", pa.string()),
        ("is_hierarchical", pa.string()),
        ("defines_ancestry", pa.string()),
        ("reverse_relationship_id", pa.string()),
        ("relationship_concept_id", pa.int32()),
    ]
)

CONCEPT_RELATIONSHIP_SCHEMA = pa.schema(
    [
        ("concept_id_1", pa.int32()),
        ("concept_id_2", pa.int32()),
        ("relationship_id", pa.string()),
        ("valid_start_date", pa.date32()),
        ("valid_end_date", pa.date32()),
        ("invalid_reason", pa.string()),
    ]
)

CONCEPT_ANCESTOR_SCHEMA = pa.schema(
    [
        ("ancestor_concept_id", pa.int32()),
        ("descendant_concept_id", pa.int32()),
        ("min_levels_of_separation", pa.int32()),
        ("max_levels_of_separation", pa.int32()),
    ]
)

CONCEPT_SYNONYM_SCHEMA = pa.schema(
    [
        ("concept_id", pa.int32()),
        ("concept_synonym_name", pa.string()),
        ("language_concept_id", pa.int32()),
    ]
)

DRUG_STRENGTH_SCHEMA = pa.schema(
    [
        ("drug_concept_id", pa.int32()),
        ("ingredient_concept_id", pa.int32()),
        ("amount_value", pa.float64()),
        ("amount_unit_concept_id", pa.int32()),
        ("numerator_value", pa.float64()),
        ("numerator_unit_concept_id", pa.int32()),
        ("denominator_value", pa.float64()),
        ("denominator_unit_concept_id", pa.int32()),
        ("box_size", pa.int32()),
        ("valid_start_date", pa.date32()),
        ("valid_end_date", pa.date32()),
        ("invalid_reason", pa.string()),
    ]
)

# OMOP CDM v5.5 additional vocabulary tables
PACK_CONTENT_SCHEMA = pa.schema(
    [
        ("pack_concept_id", pa.int32()),
        ("drug_concept_id", pa.int32()),
        ("amount", pa.int32()),
        ("box_size", pa.int32()),
    ]
)

CONCEPT_METADATA_SCHEMA = pa.schema(
    [
        ("concept_id", pa.int32()),
        ("concept_category", pa.string()),
        ("reuse_status", pa.string()),
    ]
)

CONCEPT_RELATIONSHIP_METADATA_SCHEMA = pa.schema(
    [
        ("concept_id_1", pa.int32()),
        ("concept_id_2", pa.int32()),
        ("relationship_id", pa.string()),
        ("relationship_predicate_id", pa.string()),
        ("relationship_group", pa.int32()),
        ("mapping_source", pa.string()),
        ("confidence", pa.float64()),
        ("mapping_tool", pa.string()),
        ("mapper", pa.string()),
        ("reviewer", pa.string()),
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


class _ConditionEntry(NamedTuple):
    concept_id: int
    name: str
    parent_ids: tuple[int, ...]
    icd10: tuple[int, str, str] | None  # (source_concept_id, code, name)
    icd9: tuple[int, str, str] | None  # (source_concept_id, code, name)


class _DrugEntry(NamedTuple):
    ingredient_id: int
    ingredient_code: str
    ingredient_name: str
    drug_id: int
    drug_code: str
    drug_name: str
    strength_mg: float
    atc_group_ids: tuple[int, ...]


class _LabEntry(NamedTuple):
    concept_id: int
    loinc_code: str
    name: str
    unit_concept_id: int
    range_low: float
    range_high: float


# Clean-room ATC-level grouping nodes (1/3/4/5-char codes for FeatureExtraction/prognos).
_ATC_GROUPS: tuple[tuple[int, str, str, tuple[int, ...]], ...] = (
    # Level 1 (1 char)
    (21600001, "A", "Alimentary tract and metabolism group", ()),
    (21600959, "B", "Blood and blood forming organs group", ()),
    (21601237, "C", "Cardiovascular system group", ()),
    (21602795, "H", "Systemic hormonal preparations group", ()),
    (21602796, "J", "Antiinfectives for systemic use group", ()),
    (21603931, "M", "Musculo-skeletal system group", ()),
    (21604180, "N", "Nervous system group", ()),
    (21603248, "R", "Respiratory system group", ()),
    # Level 3/4 (4-5 chars)
    (21600095, "A02BC", "Proton pump inhibitors", (21600001,)),
    (21600712, "A10B", "Blood glucose lowering drugs", (21600001,)),
    (21600744, "A10BA", "Biguanides", (21600712, 21600001)),
    (21600749, "A10BB", "Sulfonylureas", (21600712, 21600001)),
    (21600789, "A10BK", "SGLT2 inhibitors", (21600712, 21600001)),
    (21600960, "B01A", "Antithrombotic agents", (21600959,)),
    (21600961, "B01AA", "Vitamin K antagonists", (21600960, 21600959)),
    (21600985, "B01AC", "Platelet aggregation inhibitors", (21600960, 21600959)),
    (21601019, "B01AF", "Direct factor Xa inhibitors", (21600960, 21600959)),
    (21601461, "C03CA", "Loop diuretics", (21601237,)),
    (21601419, "C03AA", "Thiazide diuretics", (21601237,)),
    (21601664, "C07AB", "Beta blocking agents selective", (21601237,)),
    (21601744, "C08CA", "Dihydropyridine calcium blockers", (21601237,)),
    (21601782, "C09AA", "ACE inhibitors plain", (21601237,)),
    (21601815, "C09CA", "Angiotensin II receptor blockers", (21601237,)),
    (21601853, "C10AA", "HMG CoA reductase inhibitors", (21601237,)),
    (21602722, "H02AB", "Glucocorticoids", (21602795,)),
    (21602770, "H03AA", "Thyroid hormones", (21602795,)),
    (21602798, "J01CA", "Penicillins extended spectrum", (21602796,)),
    (21603090, "J01FA", "Macrolides", (21602796,)),
    (21603932, "M01A", "Antiinflammatory antirheumatic products", (21603931,)),
    (21603933, "M01AB", "Acetic acid derivatives NSAIDs", (21603932, 21603931)),
    (21603955, "M01AE", "Propionic acid derivatives NSAIDs", (21603932, 21603931)),
    (21603981, "M01AH", "Coxibs", (21603932, 21603931)),
    (21604296, "N02BE", "Anilides analgesics", (21604180,)),
    (21604422, "N03AX", "Other antiepileptics", (21604180,)),
    (21604686, "N06A", "Antidepressants", (21604180,)),
    (21604729, "N06AB", "Selective serotonin reuptake inhibitors", (21604686, 21604180)),
    (21604752, "N06AX", "Other antidepressants", (21604686, 21604180)),
    (21604789, "N06DA", "Anticholinesterases", (21604180,)),
    (21604799, "N06DX", "Other anti-dementia drugs", (21604180,)),
    (21603249, "R03AC", "Selective beta-2-adrenoreceptor agonists", (21603248,)),
    (21603312, "R03BB", "Anticholinergics inhaled", (21603248,)),
)

# Parent condition grouping concepts (placed at depth 3 under Clinical finding 441840
# so Concepts("condition", ancestors=True) and RiskScore SQL queries match cleanly).
_CONDITION_PARENTS: tuple[tuple[int, str], ...] = (
    (316866, "Hypertensive condition"),
    (201820, "Diabetes mellitus"),
    (443767, "Diabetes with chronic complication"),
    (442793, "Renal complication of diabetes"),
    (4030518, "Chronic kidney condition"),
    (4329847, "Myocardial infarction"),
    (317309, "Coronary arteriosclerosis"),
    (381591, "Cerebrovascular condition"),
    (434056, "Cerebrovascular accident"),
    (4043731, "Ischemic cerebral infarction"),
    (321596, "Peripheral arterial occlusive condition"),
    (4247120, "Peptic ulcer condition"),
    (440383, "Depressive condition"),
    (4063381, "Chronic pulmonary condition"),
    (4064161, "Chronic hepatic condition"),
    (432851, "Metastatic solid neoplasm"),
    (439727, "HIV infection"),
    (192606, "Hemiplegia"),
    (257628, "Connective tissue condition"),
    (4245975, "Severe hepatic failure"),
    # Excluded ancestor placeholders referenced by CHA2DS2-VASc SQL (valid concepts)
    (197930, "Secondary pregnancy hypertension"),
    (195771, "Gestational diabetes"),
)

# Leaf / primary standard condition concepts (real OHDSI standard concept_ids,
# clean-room English labels, paired with real US Public Domain ICD-10-CM & ICD-9-CM codes).
_CONDITIONS: tuple[_ConditionEntry, ...] = (
    # Cardiometabolic & Renal
    _ConditionEntry(
        320128,
        "Essential hypertension",
        (316866,),
        (35207668, "I10", "Essential (primary) hypertension"),
        (44821949, "401.9", "Unspecified essential hypertension"),
    ),
    _ConditionEntry(
        201826,
        "Type 2 diabetes mellitus",
        (201820,),
        (35206881, "E11.9", "Type 2 diabetes mellitus without complications"),
        (44836914, "250.00", "Diabetes mellitus without mention of complication, type II"),
    ),
    _ConditionEntry(
        200687,
        "Diabetic nephropathy",
        (443767, 442793, 201820, 4030518),
        (35206869, "E11.21", "Type 2 diabetes mellitus with diabetic nephropathy"),
        (44835746, "250.40", "Diabetes with renal manifestations, type II"),
    ),
    _ConditionEntry(
        443732,
        "Diabetic retinopathy",
        (443767, 201820),
        (35206873, "E11.319", "Type 2 diabetes mellitus with unspecified diabetic retinopathy"),
        (44820682, "250.50", "Diabetes with ophthalmic manifestations, type II"),
    ),
    _ConditionEntry(
        443730,
        "Diabetic neuropathy",
        (443767, 201820),
        (35206877, "E11.40", "Type 2 diabetes mellitus with diabetic neuropathy"),
        (44829879, "250.60", "Diabetes with neurological manifestations, type II"),
    ),
    _ConditionEntry(
        432867,
        "Hyperlipidemia",
        (),
        (35207105, "E78.5", "Hyperlipidemia, unspecified"),
        (44832191, "272.4", "Other and unspecified hyperlipidemia"),
    ),
    _ConditionEntry(
        46271022,
        "Chronic kidney disease",
        (4030518,),
        (35209052, "N18.3", "Chronic kidney disease, stage 3"),
        (44825777, "585.3", "Chronic kidney disease, Stage III"),
    ),
    _ConditionEntry(
        317576,
        "Coronary arteriosclerosis",
        (317309,),
        (35207701, "I25.10", "Atherosclerotic heart disease of native coronary artery"),
        (44825429, "414.01", "Coronary atherosclerosis of native coronary artery"),
    ),
    _ConditionEntry(
        312327,
        "Acute myocardial infarction",
        (4329847, 317309),
        (35207685, "I21.9", "Acute myocardial infarction, unspecified"),
        (44834721, "410.90", "Acute myocardial infarction, unspecified site"),
    ),
    _ConditionEntry(
        316139,
        "Heart failure",
        (),
        (35207804, "I50.9", "Heart failure, unspecified"),
        (44826639, "428.0", "Congestive heart failure, unspecified"),
    ),
    _ConditionEntry(
        321052,
        "Peripheral vascular disease",
        (321596,),
        (35207877, "I73.9", "Peripheral vascular disease, unspecified"),
        (44826658, "443.9", "Peripheral vascular disease, unspecified"),
    ),
    # Atrial fibrillation & stroke
    _ConditionEntry(
        313217,
        "Atrial fibrillation",
        (),
        (35207787, "I48.91", "Unspecified atrial fibrillation"),
        (44827786, "427.31", "Atrial fibrillation"),
    ),
    _ConditionEntry(
        443454,
        "Cerebral infarction",
        (381591, 434056, 4043731),
        (35207829, "I63.9", "Cerebral infarction, unspecified"),
        (44825461, "434.91", "Cerebral artery occlusion, unspecified with cerebral infarction"),
    ),
    # Musculoskeletal & GI bleed
    _ConditionEntry(
        80180,
        "Osteoarthritis",
        (),
        (35208742, "M19.90", "Unspecified osteoarthritis, unspecified site"),
        (44832609, "715.90", "Osteoarthrosis, unspecified whether generalized or localized"),
    ),
    _ConditionEntry(
        4027663,
        "Peptic ulcer",
        (4247120,),
        (35208297, "K27.9", "Peptic ulcer, site unspecified"),
        (44830175, "533.90", "Peptic ulcer of unspecified site"),
    ),
    _ConditionEntry(
        192671,
        "Gastrointestinal hemorrhage",
        (),
        (35208469, "K92.2", "Gastrointestinal hemorrhage, unspecified"),
        (44820892, "578.9", "Hemorrhage of gastrointestinal tract, unspecified"),
    ),
    # Mental health
    _ConditionEntry(
        4152280,
        "Major depressive disorder",
        (440383,),
        (35207298, "F32.9", "Major depressive disorder, single episode, unspecified"),
        (44835852, "296.20", "Major depressive affective disorder, single episode"),
    ),
    _ConditionEntry(
        442077,
        "Anxiety disorder",
        (),
        (35207339, "F41.9", "Anxiety disorder, unspecified"),
        (44829972, "300.00", "Anxiety state, unspecified"),
    ),
    _ConditionEntry(
        436962,
        "Insomnia",
        (),
        (35207512, "G47.00", "Insomnia, unspecified"),
        (44821077, "780.52", "Insomnia, unspecified"),
    ),
    _ConditionEntry(
        31967,
        "Nausea",
        (),
        (35209536, "R11.0", "Nausea"),
        (44824584, "787.02", "Nausea alone"),
    ),
    # Respiratory & infection
    _ConditionEntry(
        255573,
        "Chronic obstructive pulmonary disease",
        (4063381,),
        (35208065, "J44.9", "Chronic obstructive pulmonary disease, unspecified"),
        (44825525, "496", "Chronic airway obstruction, not elsewhere classified"),
    ),
    _ConditionEntry(
        317009,
        "Asthma",
        (4063381,),
        (35208074, "J45.909", "Unspecified asthma, uncomplicated"),
        (44837107, "493.90", "Asthma, unspecified type"),
    ),
    _ConditionEntry(
        4266367,
        "Influenza",
        (),
        (35208013, "J11.1", "Influenza due to unidentified influenza virus with respiratory"),
        (44835966, "487.1", "Influenza with other respiratory manifestations"),
    ),
    _ConditionEntry(
        37311061,
        "COVID-19 respiratory infection",
        (),
        (37310254, "U07.1", "COVID-19"),
        None,
    ),
    _ConditionEntry(
        255848,
        "Pneumonia",
        (),
        (35208031, "J18.9", "Pneumonia, unspecified organism"),
        (44821999, "486", "Pneumonia, organism unspecified"),
    ),
    _ConditionEntry(
        132797,
        "Sepsis",
        (),
        (35205452, "A41.9", "Sepsis, unspecified organism"),
        (44837356, "995.91", "Sepsis"),
    ),
    # Neurodegenerative & Charlson coverage
    _ConditionEntry(
        4182210,
        "Dementia",
        (),
        (35207222, "F03.90", "Unspecified dementia without behavioral disturbance"),
        (44834597, "294.20", "Dementia, unspecified, without behavioral disturbance"),
    ),
    _ConditionEntry(
        443392,
        "Malignant neoplasm",
        (),
        (35206478, "C80.1", "Malignant (primary) neoplasm, unspecified"),
        (44825243, "199.1", "Other malignant neoplasm of unspecified site"),
    ),
    _ConditionEntry(
        4212540,
        "Chronic liver disease",
        (4064161,),
        (35208420, "K76.9", "Liver disease, unspecified"),
        (44830213, "571.8", "Other chronic nonalcoholic liver disease"),
    ),
    _ConditionEntry(
        80809,
        "Rheumatoid arthritis",
        (257628,),
        (35208639, "M06.9", "Rheumatoid arthritis, unspecified"),
        (44833790, "714.0", "Rheumatoid arthritis"),
    ),
    # Exact-null Negative Control Outcomes (25 common benign/incidental conditions)
    _ConditionEntry(139099, "Ingrowing nail", (), (35208568, "L60.0", "Ingrowing nail"), None),
    _ConditionEntry(
        133834, "Seborrheic keratosis", (), (35208592, "L82.1", "Other seborrheic keratosis"), None
    ),
    _ConditionEntry(
        374375, "Impacted cerumen", (), (35207604, "H61.20", "Impacted cerumen, unspecified"), None
    ),
    _ConditionEntry(
        28060, "Acute pharyngitis", (), (35207994, "J02.9", "Acute pharyngitis, unspecified"), None
    ),
    _ConditionEntry(
        81151, "Ankle sprain", (), (35211346, "S93.409A", "Sprain of unspecified ligament"), None
    ),
    _ConditionEntry(377889, "Presbyopia", (), (35207587, "H52.4", "Presbyopia"), None),
    _ConditionEntry(
        140214,
        "Contact dermatitis",
        (),
        (35208519, "L25.9", "Unspecified contact dermatitis"),
        None,
    ),
    _ConditionEntry(
        257012, "Allergic rhinitis", (), (35208048, "J30.9", "Allergic rhinitis, unspecified"), None
    ),
    _ConditionEntry(
        134736, "Plantar fasciitis", (), (35208926, "M72.2", "Plantar fascial fibromatosis"), None
    ),
    _ConditionEntry(
        380094,
        "Benign paroxysmal vertigo",
        (),
        (35207634, "H81.10", "Benign paroxysmal vertigo"),
        None,
    ),
    _ConditionEntry(194133, "Low back pain", (), (35208857, "M54.5", "Low back pain"), None),
    _ConditionEntry(
        260139, "Acute bronchitis", (), (35208034, "J20.9", "Acute bronchitis, unspecified"), None
    ),
    _ConditionEntry(
        40481087, "Viral upper respiratory infection", (), (35208005, "J06.9", "Acute URI"), None
    ),
    _ConditionEntry(
        137829, "Carpal tunnel syndrome", (), (35207524, "G56.00", "Carpal tunnel syndrome"), None
    ),
    _ConditionEntry(
        140673, "Hypothyroidism", (), (35206819, "E03.9", "Hypothyroidism, unspecified"), None
    ),
    _ConditionEntry(
        434613, "Vitamin D deficiency", (), (35207015, "E55.9", "Vitamin D deficiency"), None
    ),
    _ConditionEntry(
        318800, "Gastroesophageal reflux", (), (35208280, "K21.9", "GERD without esophagitis"), None
    ),
    _ConditionEntry(
        75860, "Constipation", (), (35208384, "K59.00", "Constipation, unspecified"), None
    ),
    _ConditionEntry(378253, "Headache", (), (35209565, "R51", "Headache"), None),
    _ConditionEntry(436676, "Migraine", (), (35207498, "G43.909", "Migraine, unspecified"), None),
    _ConditionEntry(
        81902, "Urinary tract infection", (), (35209115, "N39.0", "Urinary tract infection"), None
    ),
    _ConditionEntry(
        373478, "Conjunctivitis", (), (35207554, "H10.9", "Unspecified conjunctivitis"), None
    ),
    _ConditionEntry(
        380731, "Otitis media", (), (35207618, "H66.90", "Otitis media, unspecified"), None
    ),
    _ConditionEntry(135333, "Tinea pedis", (), (35205543, "B35.3", "Tinea pedis"), None),
    _ConditionEntry(138384, "Urticaria", (), (35208561, "L50.9", "Urticaria, unspecified"), None),
)

# Real NLM RxNorm Current Prescribable Content ingredients + clinical drugs (Public Domain).
_DRUGS: tuple[_DrugEntry, ...] = (
    # NSAIDs & GI
    _DrugEntry(
        1118084,
        "140587",
        "celecoxib",
        1118088,
        "213469",
        "celecoxib 200 MG Oral Capsule",
        200.0,
        (21603981, 21603932, 21603931),
    ),
    _DrugEntry(
        1124300,
        "3355",
        "diclofenac",
        1124310,
        "855926",
        "diclofenac sodium 50 MG Delayed Release Oral Tablet",
        50.0,
        (21603933, 21603932, 21603931),
    ),
    _DrugEntry(
        1115008,
        "7258",
        "naproxen",
        1115171,
        "198014",
        "naproxen 500 MG Oral Tablet",
        500.0,
        (21603955, 21603932, 21603931),
    ),
    _DrugEntry(
        1177480,
        "5640",
        "ibuprofen",
        19019073,
        "197806",
        "ibuprofen 400 MG Oral Tablet",
        400.0,
        (21603955, 21603932, 21603931),
    ),
    _DrugEntry(
        923645,
        "7646",
        "omeprazole",
        19095309,
        "198051",
        "omeprazole 20 MG Delayed Release Oral Capsule",
        20.0,
        (21600095, 21600001),
    ),
    # Cardiometabolic & Renal
    _DrugEntry(
        1503297,
        "6809",
        "metformin",
        1503328,
        "861007",
        "metformin hydrochloride 500 MG Oral Tablet",
        500.0,
        (21600744, 21600712, 21600001),
    ),
    _DrugEntry(
        1560171,
        "4821",
        "glipizide",
        1560174,
        "310490",
        "glipizide 5 MG Oral Tablet",
        5.0,
        (21600749, 21600712, 21600001),
    ),
    _DrugEntry(
        45774751,
        "1545653",
        "empagliflozin",
        45774754,
        "1545658",
        "empagliflozin 10 MG Oral Tablet",
        10.0,
        (21600789, 21600712, 21600001),
    ),
    _DrugEntry(
        1545958,
        "83367",
        "atorvastatin",
        1545999,
        "617312",
        "atorvastatin 20 MG Oral Tablet",
        20.0,
        (21601853, 21601237),
    ),
    _DrugEntry(
        1308216,
        "29046",
        "lisinopril",
        1308221,
        "314076",
        "lisinopril 10 MG Oral Tablet",
        10.0,
        (21601782, 21601237),
    ),
    _DrugEntry(
        1332418,
        "17767",
        "amlodipine",
        1332419,
        "197361",
        "amlodipine 5 MG Oral Tablet",
        5.0,
        (21601744, 21601237),
    ),
    _DrugEntry(
        1307046,
        "6918",
        "metoprolol",
        1307188,
        "866924",
        "metoprolol tartrate 50 MG Oral Tablet",
        50.0,
        (21601664, 21601237),
    ),
    _DrugEntry(
        956874,
        "4603",
        "furosemide",
        956908,
        "310429",
        "furosemide 40 MG Oral Tablet",
        40.0,
        (21601461, 21601237),
    ),
    # Anticoagulants & antiplatelets
    _DrugEntry(
        1310149,
        "11289",
        "warfarin",
        1310156,
        "855332",
        "warfarin sodium 5 MG Oral Tablet",
        5.0,
        (21600961, 21600960, 21600959),
    ),
    _DrugEntry(
        43013024,
        "1364430",
        "apixaban",
        43013026,
        "1364435",
        "apixaban 5 MG Oral Tablet",
        5.0,
        (21601019, 21600960, 21600959),
    ),
    _DrugEntry(
        40241331,
        "1114195",
        "rivaroxaban",
        40241335,
        "1114198",
        "rivaroxaban 20 MG Oral Tablet",
        20.0,
        (21601019, 21600960, 21600959),
    ),
    _DrugEntry(
        1112807,
        "1191",
        "aspirin",
        1112808,
        "243670",
        "aspirin 81 MG Delayed Release Oral Tablet",
        81.0,
        (21600985, 21600960, 21600959),
    ),
    # Mental health
    _DrugEntry(
        739138,
        "36437",
        "sertraline",
        739140,
        "312940",
        "sertraline 50 MG Oral Tablet",
        50.0,
        (21604729, 21604686, 21604180),
    ),
    _DrugEntry(
        755695,
        "4493",
        "fluoxetine",
        755697,
        "310384",
        "fluoxetine 20 MG Oral Capsule",
        20.0,
        (21604729, 21604686, 21604180),
    ),
    _DrugEntry(
        797617,
        "2556",
        "citalopram",
        797619,
        "200329",
        "citalopram 20 MG Oral Tablet",
        20.0,
        (21604729, 21604686, 21604180),
    ),
    _DrugEntry(
        743670,
        "39786",
        "venlafaxine",
        743671,
        "313586",
        "venlafaxine 75 MG Oral Tablet",
        75.0,
        (21604752, 21604686, 21604180),
    ),
    # Respiratory & infection
    _DrugEntry(
        1154343,
        "435",
        "albuterol",
        1154345,
        "745752",
        "albuterol 0.09 MG/ACTUAT Metered Dose Inhaler",
        0.09,
        (21603249, 21603248),
    ),
    _DrugEntry(
        1135710,
        "274766",
        "tiotropium",
        1135712,
        "896759",
        "tiotropium 0.018 MG/ACTUAT Inhalation Powder",
        0.018,
        (21603312, 21603248),
    ),
    _DrugEntry(
        1551099,
        "8640",
        "prednisone",
        1551170,
        "312615",
        "prednisone 20 MG Oral Tablet",
        20.0,
        (21602722, 21602795),
    ),
    _DrugEntry(
        1713332,
        "723",
        "amoxicillin",
        1713671,
        "308191",
        "amoxicillin 500 MG Oral Capsule",
        500.0,
        (21602798, 21602796),
    ),
    _DrugEntry(
        1734104,
        "18631",
        "azithromycin",
        1734108,
        "308460",
        "azithromycin 250 MG Oral Tablet",
        250.0,
        (21603090, 21602796),
    ),
    # Dementia
    _DrugEntry(
        715997,
        "135447",
        "donepezil",
        715999,
        "997223",
        "donepezil hydrochloride 5 MG Oral Tablet",
        5.0,
        (21604789, 21604180),
    ),
    _DrugEntry(
        701322,
        "6719",
        "memantine",
        701324,
        "996563",
        "memantine hydrochloride 10 MG Oral Tablet",
        10.0,
        (21604799, 21604180),
    ),
    # Common background drugs
    _DrugEntry(
        1125315,
        "161",
        "acetaminophen",
        1127433,
        "313782",
        "acetaminophen 500 MG Oral Tablet",
        500.0,
        (21604296, 21604180),
    ),
    _DrugEntry(
        1501700,
        "10582",
        "levothyroxine",
        1501710,
        "966222",
        "levothyroxine sodium 0.05 MG Oral Tablet",
        0.05,
        (21602770, 21602795),
    ),
    _DrugEntry(
        797399,
        "25480",
        "gabapentin",
        797401,
        "310431",
        "gabapentin 300 MG Oral Capsule",
        300.0,
        (21604422, 21604180),
    ),
    _DrugEntry(
        974166,
        "5487",
        "hydrochlorothiazide",
        974167,
        "310798",
        "hydrochlorothiazide 25 MG Oral Tablet",
        25.0,
        (21601419, 21601237),
    ),
    _DrugEntry(
        1367500,
        "52175",
        "losartan",
        1367502,
        "979480",
        "losartan potassium 50 MG Oral Tablet",
        50.0,
        (21601815, 21601237),
    ),
    _DrugEntry(
        948078,
        "40790",
        "pantoprazole",
        948080,
        "314200",
        "pantoprazole 40 MG Delayed Release Oral Tablet",
        40.0,
        (21600095, 21600001),
    ),
)

# Real Regenstrief LOINC & UCUM measurements (open license, attributed in NOTICE).
_UNITS: tuple[tuple[int, str, str], ...] = (
    (9531, "kg/m2", "kilogram per square meter"),
    (8876, "mm[Hg]", "millimeter mercury column"),
    (8554, "%", "percent"),
    (8795, "mL/min/{1.73_m2}", "milliliter per minute per 1.73 square meter"),
    (8840, "mg/dL", "milligram per deciliter"),
    (8713, "g/dL", "gram per deciliter"),
    (8751, "mg/L", "milligram per liter"),
    (8725, "ng/mL", "nanogram per milliliter"),
    (8576, "mg", "milligram"),
    (9529, "kg", "kilogram"),
    (8582, "cm", "centimeter"),
    (8541, "/min", "per minute"),
)

_LABS: tuple[_LabEntry, ...] = (
    _LabEntry(3038553, "39156-5", "Body mass index (BMI) [Ratio]", 9531, 18.5, 24.9),
    _LabEntry(3004249, "8480-6", "Systolic blood pressure", 8876, 90.0, 120.0),
    _LabEntry(3012888, "8462-4", "Diastolic blood pressure", 8876, 60.0, 80.0),
    _LabEntry(3004410, "4548-4", "Hemoglobin A1c/Hemoglobin.total in Blood", 8554, 4.0, 5.6),
    _LabEntry(
        3049187, "62238-1", "Glomerular filtration rate/1.73 sq M.predicted", 8795, 60.0, 120.0
    ),
    _LabEntry(3016723, "2160-0", "Creatinine [Mass/volume] in Serum or Plasma", 8840, 0.6, 1.2),
    _LabEntry(
        3028288, "2089-1", "Cholesterol in LDL [Mass/volume] in Serum or Plasma", 8840, 50.0, 100.0
    ),
    _LabEntry(3000963, "718-7", "Hemoglobin [Mass/volume] in Blood", 8713, 12.0, 17.5),
    _LabEntry(
        3020460, "1988-5", "C reactive protein [Mass/volume] in Serum or Plasma", 8751, 0.0, 5.0
    ),
    _LabEntry(
        3033745, "10839-9", "Troponin I.cardiac [Mass/volume] in Serum or Plasma", 8725, 0.0, 0.04
    ),
    _LabEntry(3025315, "29463-7", "Body weight", 9529, 50.0, 95.0),
    _LabEntry(3036277, "8302-2", "Body height", 8582, 150.0, 190.0),
    _LabEntry(3027018, "8867-4", "Heart rate", 8541, 60.0, 100.0),
    _LabEntry(3004501, "2345-7", "Glucose [Mass/volume] in Serum or Plasma", 8840, 70.0, 99.0),
)

# Structural OMOP concepts (Apache-2.0).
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
    _ConceptRow(32037, "Intensive Care", "Visit", "Visit", "Visit", "S", "ICU"),
    # Type concepts (v5.4 standard 328xx)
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
    # CDM version & Language
    _ConceptRow(756265, "OMOP CDM Version 5.4.0", "Metadata", "CDM", "CDM", "S", "CDM v5.4.0"),
    _ConceptRow(902984, "OMOP CDM Version 5.5.0", "Metadata", "CDM", "CDM", "S", "CDM v5.5.0"),
    _ConceptRow(
        4180186, "English language", "Language", "SNOMED", "Qualifier Value", "S", "CORE_LANG_EN"
    ),
    # Clinical Finding root (for Concepts("condition", ancestors=True))
    _ConceptRow(
        441840,
        "Clinical finding",
        "Condition",
        "SNOMED",
        "Clinical Finding",
        "S",
        "CORE_ROOT_441840",
    ),
    # Common Procedures & Observations (clean-room labels, standard concept_ids)
    _ConceptRow(
        40756884,
        "General medical examination",
        "Procedure",
        "SNOMED",
        "Procedure",
        "S",
        "CORE_PROC_40756884",
    ),
    _ConceptRow(
        4066212,
        "Electrocardiogram procedure",
        "Procedure",
        "SNOMED",
        "Procedure",
        "S",
        "CORE_PROC_4066212",
    ),
    _ConceptRow(
        4032404,
        "Upper gastrointestinal endoscopy",
        "Procedure",
        "SNOMED",
        "Procedure",
        "S",
        "CORE_PROC_4032404",
    ),
    _ConceptRow(
        4041284,
        "Tobacco smoking status",
        "Observation",
        "SNOMED",
        "Observable Entity",
        "S",
        "CORE_OBS_4041284",
    ),
    _ConceptRow(
        4222303,
        "Alcohol intake status",
        "Observation",
        "SNOMED",
        "Observable Entity",
        "S",
        "CORE_OBS_4222303",
    ),
    # Specialties
    _ConceptRow(38004456, "General Practice", "Provider", "Specialty", "Specialty", "S", "01"),
    _ConceptRow(38004446, "Internal Medicine", "Provider", "Specialty", "Specialty", "S", "11"),
    _ConceptRow(38004450, "Cardiology", "Provider", "Specialty", "Specialty", "S", "06"),
    _ConceptRow(38004510, "Emergency Medicine", "Provider", "Specialty", "Specialty", "S", "93"),
    # Vocabulary / Domain / Class / Relationship metadata concept IDs
    _ConceptRow(
        44819096,
        "OMOP Standardized Vocabularies",
        "Metadata",
        "Vocabulary",
        "Vocabulary",
        None,
        "OMOP generated",
    ),
    _ConceptRow(44819097, "SNOMED", "Metadata", "Vocabulary", "Vocabulary", None, "OMOP generated"),
    _ConceptRow(44819104, "RxNorm", "Metadata", "Vocabulary", "Vocabulary", None, "OMOP generated"),
    _ConceptRow(44819102, "LOINC", "Metadata", "Vocabulary", "Vocabulary", None, "OMOP generated"),
    _ConceptRow(44819107, "UCUM", "Metadata", "Vocabulary", "Vocabulary", None, "OMOP generated"),
    _ConceptRow(44819098, "ICD9CM", "Metadata", "Vocabulary", "Vocabulary", None, "OMOP generated"),
    _ConceptRow(
        44819099, "ICD10CM", "Metadata", "Vocabulary", "Vocabulary", None, "OMOP generated"
    ),
    _ConceptRow(44819117, "ATC", "Metadata", "Vocabulary", "Vocabulary", None, "OMOP generated"),
    _ConceptRow(44819134, "Gender", "Metadata", "Vocabulary", "Vocabulary", None, "OMOP generated"),
    _ConceptRow(44819135, "Race", "Metadata", "Vocabulary", "Vocabulary", None, "OMOP generated"),
    _ConceptRow(
        44819136, "Ethnicity", "Metadata", "Vocabulary", "Vocabulary", None, "OMOP generated"
    ),
    _ConceptRow(44819137, "Visit", "Metadata", "Vocabulary", "Vocabulary", None, "OMOP generated"),
    _ConceptRow(
        44819138, "Type Concept", "Metadata", "Vocabulary", "Vocabulary", None, "OMOP generated"
    ),
    _ConceptRow(
        44819139, "Condition Status", "Metadata", "Vocabulary", "Vocabulary", None, "OMOP generated"
    ),
    _ConceptRow(44819140, "CDM", "Metadata", "Vocabulary", "Vocabulary", None, "OMOP generated"),
    _ConceptRow(
        44819141, "Specialty", "Metadata", "Vocabulary", "Vocabulary", None, "OMOP generated"
    ),
)


def build_core_vocab_tables() -> dict[str, pa.Table]:
    """Build all 9 OMOP CDM v5.4 Tier-0 clean-room vocabulary Arrow tables."""
    concepts_by_id: dict[int, _ConceptRow] = {}

    def add_concept(row: _ConceptRow) -> None:
        concepts_by_id.setdefault(row.concept_id, row)

    for row in _STRUCTURAL_CONCEPTS:
        add_concept(row)

    for uid, ucode, uname in _UNITS:
        add_concept(_ConceptRow(uid, uname, "Unit", "UCUM", "Unit", "S", ucode))

    for lab in _LABS:
        add_concept(
            _ConceptRow(
                lab.concept_id,
                lab.name,
                "Measurement",
                "LOINC",
                "Lab Test",
                "S",
                lab.loinc_code,
            )
        )

    for atc_id, atc_code, atc_name, _ in _ATC_GROUPS:
        add_concept(_ConceptRow(atc_id, atc_name, "Drug", "ATC", "ATC", "C", atc_code))

    for pid, pname in _CONDITION_PARENTS:
        add_concept(
            _ConceptRow(
                pid,
                pname,
                "Condition",
                "SNOMED",
                "Clinical Finding",
                "S",
                f"CORE_COND_{pid}",
            )
        )

    rel_rows: set[tuple[int, int, str]] = set()
    anc_rows: dict[tuple[int, int], tuple[int, int]] = {}

    def add_anc(anc: int, desc: int, min_sep: int, max_sep: int) -> None:
        key = (anc, desc)
        prev = anc_rows.get(key)
        if prev is None:
            anc_rows[key] = (min_sep, max_sep)
        else:
            anc_rows[key] = (min(prev[0], min_sep), max(prev[1], max_sep))

    # Root Clinical finding -> parent condition groups (depth 3 so min_levels_of_separation > 2)
    add_anc(441840, 441840, 0, 0)
    for pid, _ in _CONDITION_PARENTS:
        add_anc(pid, pid, 0, 0)
        add_anc(441840, pid, 3, 3)

    # Conditions + ICD-10-CM / ICD-9-CM source codes + Maps to relationships
    for cond in _CONDITIONS:
        add_concept(
            _ConceptRow(
                cond.concept_id,
                cond.name,
                "Condition",
                "SNOMED",
                "Clinical Finding",
                "S",
                f"CORE_COND_{cond.concept_id}",
            )
        )
        add_anc(cond.concept_id, cond.concept_id, 0, 0)
        depth = 4 if cond.parent_ids else 3
        add_anc(441840, cond.concept_id, depth, depth)
        for pid in cond.parent_ids:
            add_anc(pid, cond.concept_id, 1, 1)
            rel_rows.add((cond.concept_id, pid, "Is a"))
            rel_rows.add((pid, cond.concept_id, "Subsumes"))

        if cond.icd10 is not None:
            src_id, src_code, src_name = cond.icd10
            add_concept(
                _ConceptRow(
                    src_id, src_name, "Condition", "ICD10CM", "3-char billing code", None, src_code
                )
            )
            rel_rows.add((src_id, cond.concept_id, "Maps to"))
            rel_rows.add((cond.concept_id, src_id, "Mapped from"))

        if cond.icd9 is not None:
            src_id, src_code, src_name = cond.icd9
            add_concept(
                _ConceptRow(
                    src_id, src_name, "Condition", "ICD9CM", "5-dig billing code", None, src_code
                )
            )
            rel_rows.add((src_id, cond.concept_id, "Maps to"))
            rel_rows.add((cond.concept_id, src_id, "Mapped from"))

    # Drugs + RxNorm Ingredients + ATC ancestors + drug_strength
    strength_rows: list[tuple[int, int, float, int]] = []
    for atc_id, _, _, atc_parents in _ATC_GROUPS:
        add_anc(atc_id, atc_id, 0, 0)
        for idx, p_id in enumerate(atc_parents, start=1):
            add_anc(p_id, atc_id, idx, idx)

    for drug in _DRUGS:
        add_concept(
            _ConceptRow(
                drug.ingredient_id,
                drug.ingredient_name,
                "Drug",
                "RxNorm",
                "Ingredient",
                "S",
                drug.ingredient_code,
            )
        )
        add_concept(
            _ConceptRow(
                drug.drug_id,
                drug.drug_name,
                "Drug",
                "RxNorm",
                "Clinical Drug",
                "S",
                drug.drug_code,
            )
        )
        add_anc(drug.ingredient_id, drug.ingredient_id, 0, 0)
        add_anc(drug.drug_id, drug.drug_id, 0, 0)
        add_anc(drug.ingredient_id, drug.drug_id, 1, 1)
        rel_rows.add((drug.drug_id, drug.ingredient_id, "RxNorm has ing"))
        rel_rows.add((drug.ingredient_id, drug.drug_id, "RxNorm ing of"))

        for level_offset, atc_id in enumerate(drug.atc_group_ids, start=1):
            add_anc(atc_id, drug.ingredient_id, level_offset, level_offset)
            add_anc(atc_id, drug.drug_id, level_offset + 1, level_offset + 1)

        strength_rows.append((drug.drug_id, drug.ingredient_id, drug.strength_mg, 8576))

    # Clean-room Zipf background condition cloud (OMOP reserved local range >= 2_000_000_000)
    # Provides realistic ~1,200-concept high-dimensional sparsity in Tier-0 core without
    # colliding with any real Athena concept_id or copying any proprietary terminology.
    bg_groups = (
        (2_000_000_100, "Background cardiometabolic group"),
        (2_000_000_101, "Background renal vascular group"),
        (2_000_000_102, "Background neuropsychiatric group"),
        (2_000_000_103, "Background respiratory inflammatory group"),
        (2_000_000_104, "Background gastrointestinal frailty group"),
        (2_000_000_105, "Background musculoskeletal group"),
        (2_000_000_106, "Background dermatologic group"),
        (2_000_000_107, "Background ophthalmologic otologic group"),
        (2_000_000_108, "Background genitourinary endocrine group"),
        (2_000_000_109, "Background general primary care group"),
    )
    for gid, gname in bg_groups:
        add_concept(
            _ConceptRow(
                gid,
                gname,
                "Condition",
                "SNOMED",
                "Clinical Finding",
                "S",
                f"CORE_BG_GRP_{gid - 2_000_000_100:02d}",
            )
        )
        add_anc(gid, gid, 0, 0)
        add_anc(441840, gid, 3, 3)

    for idx in range(1_200):
        cid = 2_000_001_000 + idx
        grp_id, grp_name = bg_groups[idx % len(bg_groups)]
        add_concept(
            _ConceptRow(
                cid,
                f"Synthetic background condition {idx + 1:04d} ({grp_name.lower()})",
                "Condition",
                "SNOMED",
                "Clinical Finding",
                "S",
                f"CORE_BG_{idx:04d}",
            )
        )
        add_anc(cid, cid, 0, 0)
        add_anc(grp_id, cid, 1, 1)
        add_anc(441840, cid, 4, 4)

    # Build PyArrow tables
    sorted_concepts = sorted(concepts_by_id.values(), key=lambda r: r.concept_id)
    concept_table = pa.table(
        {
            "concept_id": pa.array([r.concept_id for r in sorted_concepts], type=pa.int32()),
            "concept_name": pa.array([r.concept_name for r in sorted_concepts], type=pa.string()),
            "domain_id": pa.array([r.domain_id for r in sorted_concepts], type=pa.string()),
            "vocabulary_id": pa.array([r.vocabulary_id for r in sorted_concepts], type=pa.string()),
            "concept_class_id": pa.array(
                [r.concept_class_id for r in sorted_concepts], type=pa.string()
            ),
            "standard_concept": pa.array(
                [r.standard_concept for r in sorted_concepts], type=pa.string()
            ),
            "concept_code": pa.array([r.concept_code for r in sorted_concepts], type=pa.string()),
            "valid_start_date": pa.array([_VALID_START] * len(sorted_concepts), type=pa.date32()),
            "valid_end_date": pa.array([_VALID_END] * len(sorted_concepts), type=pa.date32()),
            "invalid_reason": pa.array([None] * len(sorted_concepts), type=pa.string()),
        },
        schema=CONCEPT_SCHEMA,
    )

    vocab_rows = [
        (
            "None",
            "OMOP Standardized Vocabularies",
            "OMOP generated",
            "v5.0 omopsim-core-0.1.0",
            44819096,
        ),
        (
            "SNOMED",
            "Clean-room OMOP Standard Condition Surrogates",
            "https://www.ohdsi.org/",
            "omopsim-core-0.1.0",
            44819097,
        ),
        (
            "RxNorm",
            "NLM RxNorm Current Prescribable Content",
            "https://www.nlm.nih.gov/research/umls/rxnorm/",
            "RxNorm Prescribable",
            44819104,
        ),
        (
            "LOINC",
            "Logical Observation Identifiers Names and Codes (Regenstrief)",
            "https://loinc.org/",
            "LOINC core subset",
            44819102,
        ),
        (
            "UCUM",
            "Unified Code for Units of Measure (Regenstrief)",
            "https://ucum.org/",
            "UCUM core subset",
            44819107,
        ),
        (
            "ICD9CM",
            "ICD-9-CM (US Public Domain NCHS)",
            "https://www.cdc.gov/nchs/icd/",
            "ICD9CM v32",
            44819098,
        ),
        (
            "ICD10CM",
            "ICD-10-CM (US Public Domain NCHS)",
            "https://www.cdc.gov/nchs/icd/",
            "ICD10CM FY2025",
            44819099,
        ),
        (
            "ATC",
            "Clean-room Drug Classification Groups",
            "https://www.ohdsi.org/",
            "omopsim-core-0.1.0",
            44819117,
        ),
        ("Gender", "OMOP Gender", "OMOP generated", None, 44819134),
        ("Race", "USBC Race Code Set", "OMOP generated", "Version 1.0", 44819135),
        ("Ethnicity", "OMOP Ethnicity", "OMOP generated", None, 44819136),
        ("Visit", "OMOP Visit", "OMOP generated", None, 44819137),
        ("Type Concept", "OMOP Type Concept", "OMOP generated", None, 44819138),
        ("Condition Status", "OMOP Condition Status", "OMOP generated", None, 44819139),
        ("CDM", "OMOP Common Data Model", "OMOP generated", "CDM v5.4.0", 44819140),
        ("Specialty", "OMOP Provider Specialty", "OMOP generated", None, 44819141),
        ("Vocabulary", "OMOP Vocabulary", "OMOP generated", None, 44819096),
    ]
    vocabulary_table = pa.table(
        {
            "vocabulary_id": pa.array([r[0] for r in vocab_rows], type=pa.string()),
            "vocabulary_name": pa.array([r[1] for r in vocab_rows], type=pa.string()),
            "vocabulary_reference": pa.array([r[2] for r in vocab_rows], type=pa.string()),
            "vocabulary_version": pa.array([r[3] for r in vocab_rows], type=pa.string()),
            "vocabulary_concept_id": pa.array([r[4] for r in vocab_rows], type=pa.int32()),
        },
        schema=VOCABULARY_SCHEMA,
    )

    domain_rows = [
        ("Condition", "Condition", 19),
        ("Condition Status", "Condition Status", 32889),
        ("Drug", "Drug", 13),
        ("Ethnicity", "Ethnicity", 4),
        ("Gender", "Gender", 2),
        ("Language", "Language", 49),
        ("Measurement", "Measurement", 21),
        ("Metadata", "Metadata", 7),
        ("Observation", "Observation", 27),
        ("Procedure", "Procedure", 10),
        ("Provider", "Provider Specialty", 33),
        ("Race", "Race", 3),
        ("Type Concept", "Type Concept", 58),
        ("Unit", "Unit", 16),
        ("Visit", "Visit", 8),
    ]
    domain_table = pa.table(
        {
            "domain_id": pa.array([r[0] for r in domain_rows], type=pa.string()),
            "domain_name": pa.array([r[1] for r in domain_rows], type=pa.string()),
            "domain_concept_id": pa.array([r[2] for r in domain_rows], type=pa.int32()),
        },
        schema=DOMAIN_SCHEMA,
    )

    concept_class_ids = sorted({r.concept_class_id for r in sorted_concepts})
    concept_class_table = pa.table(
        {
            "concept_class_id": pa.array(concept_class_ids, type=pa.string()),
            "concept_class_name": pa.array(concept_class_ids, type=pa.string()),
            "concept_class_concept_id": pa.array(
                [44819000 + i for i in range(len(concept_class_ids))], type=pa.int32()
            ),
        },
        schema=CONCEPT_CLASS_SCHEMA,
    )

    relationship_rows = [
        ("Maps to", "Maps to standard concept", "0", "0", "Mapped from", 44818790),
        ("Mapped from", "Mapped from source concept", "0", "0", "Maps to", 44818868),
        ("Is a", "Is a (hierarchical)", "1", "1", "Subsumes", 44818821),
        ("Subsumes", "Subsumes (hierarchical)", "1", "1", "Is a", 44818721),
        ("RxNorm has ing", "Drug has ingredient", "0", "1", "RxNorm ing of", 44818815),
        ("RxNorm ing of", "Ingredient of drug", "0", "1", "RxNorm has ing", 44818715),
    ]
    relationship_table = pa.table(
        {
            "relationship_id": pa.array([r[0] for r in relationship_rows], type=pa.string()),
            "relationship_name": pa.array([r[1] for r in relationship_rows], type=pa.string()),
            "is_hierarchical": pa.array([r[2] for r in relationship_rows], type=pa.string()),
            "defines_ancestry": pa.array([r[3] for r in relationship_rows], type=pa.string()),
            "reverse_relationship_id": pa.array(
                [r[4] for r in relationship_rows], type=pa.string()
            ),
            "relationship_concept_id": pa.array([r[5] for r in relationship_rows], type=pa.int32()),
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
            "numerator_value": pa.array([None] * len(strength_rows), type=pa.float64()),
            "numerator_unit_concept_id": pa.array([None] * len(strength_rows), type=pa.int32()),
            "denominator_value": pa.array([None] * len(strength_rows), type=pa.float64()),
            "denominator_unit_concept_id": pa.array([None] * len(strength_rows), type=pa.int32()),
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
    """Materialize all 9 Tier-0 vocabulary Parquet tables into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = build_core_vocab_tables()
    for name, table in tables.items():
        pq.write_table(table, out_dir / f"{name}.parquet", compression="zstd")
    return out_dir


if __name__ == "__main__":
    target = Path(__file__).resolve().parent / "_core"
    write_core_vocab_bundle(target)
    print(f"Wrote Tier-0 core vocabulary bundle to {target}")
