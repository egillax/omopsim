# `omopsim` Two-Layer Data Generating Process (DGP) Mathematical Spec

`omopsim` generates a synthetic OMOP CDM v5.4 / v5.5 database for healthcare site $s$ via two explicitly decoupled stochastic maps (default `dgp_version=3`; `dgp_version=2` remains selectable for historical regressions):

$$\mathcal{D}_{\text{OMOP}}^{(s)} \;=\; \mathcal{O}_s\!\Big(\mathcal{B}\big(\Theta_{\text{bio}},\, \mathcal{P}_s\big)\Big)$$

- **Layer 1 ($\mathcal{B}$):** Latent patient biology, longitudinal physiology, disease onset, treatment initiation/adherence, and all-cause mortality in continuous calendar time $t \in [T_{\text{start}}, T_{\text{end}}]$.
- **Layer 2 ($\mathcal{O}_s$):** Healthcare-system observation lens (`claims`, `gp`, `ehr`, `linked`) mapping latent timelines into imperfect, site-specific OMOP CDM v5.4 records.

Each patient $i \in \{1, \dots, N\}$ uses two independent per-person RNG streams derived from `(seed, person_id)`:
- $\text{RNG}^{\text{bio}}_i = \text{PCG64}(\text{SplitMix64}(\text{seed}, i, \text{TAG\_BIO}))$
- $\text{RNG}^{\text{site}}_i = \text{PCG64}(\text{SplitMix64}(\text{seed}, i, \text{TAG\_SITE}))$

Thus changing `SiteProfile` while holding `(population, clinical, seed)` fixed projects the **exact same latent patients** through different healthcare systems.

---

## 1. Layer 1 — Latent Clinical & Biological Model ($\mathcal{B}$)

### 1.1 Demographics & Latent Multimorbidity State

For each person $i$:
1. **Sex** $X_{\text{sex},i} \sim \text{Bernoulli}(p_{\text{female}})$ (mapped to OMOP `8532` Female / `8507` Male).
2. **Birth date** $b_i$ sampled from the configured age pyramid at study midpoint (e.g., `us_adult`, `eu_gp`, `elderly_medicare`, or custom piecewise age density), enforcing exact calendar consistency.
3. **Orthogonal race & ethnicity** sampled from site population marginals (always valid standard OMOP concepts).
4. **Socioeconomic deprivation** $S_i \sim \mathcal{N}(0, 1)$, correlated with location/care-site assignment.
5. **5-factor latent multimorbidity vector** $\mathbf{u}_i \in \mathbb{R}^5$ drawn from a correlated Gaussian copula conditioned on baseline age $a_i$, sex, and deprivation $S_i$:
   $$\mathbf{u}_i = \boldsymbol{\mu}(a_i, X_{\text{sex},i}, S_i) + \mathbf{L}\boldsymbol{\varepsilon}_i, \qquad \boldsymbol{\varepsilon}_i \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_5), \qquad \boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top$$
   - $u_{i,1}$: **Cardiometabolic** (HTN, T2DM, dyslipidemia, BMI, CAD, MI, CHF, AFib, ischemic stroke)
   - $u_{i,2}$: **Renal-vascular** (CKD/eGFR, PVD, diabetic nephropathy, hemorrhage)
   - $u_{i,3}$: **Neuro-psychiatric** (major depression, anxiety, insomnia, dementia, alcohol misuse)
   - $u_{i,4}$: **Respiratory-inflammatory** (COPD, asthma, influenza/COVID pneumonia, sepsis)
   - $u_{i,5}$: **GI / oncologic / general frailty** (OA, peptic ulcer, GI bleed, malignancy, baseline mortality)
6. **4-dimensional orthogonal unmeasured confounding** $\mathbf{U}_i^{\text{unobs}} \in \mathbb{R}^4 \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_4)$ in `dgp_version=3` (projected along distinct clinical channels for cardiorenal, GI/frailty, metabolic, and acute-severity pathways, plus scalar `u_unobs` summary for backward compatibility; never written to `cdm.*`, persisted only in `oracle_person`).
7. **Correlated 10-cluster latent feature geometry** (`dgp_version=3`): couples the 100 structured background ICD-10-CM conditions, 65 RxNorm drug ingredients, 40 LOINC lab/vital panels, and 23 procedures through shared latent clinical clusters so high-dimensional OMOP feature matrices exhibit realistic low-rank spectral structure (`effective_rank_ratio ≈ 0.76–0.78`) rather than white noise.
8. **Latent healthcare-seeking propensity** $H_i \sim \mathcal{N}(0, 1)$, correlated with $\mathbf{u}_i$ and $S_i$ (drives visit frequency, ascertainment delay, prospective acute-acuity episodes, and negative-control confounding).

### 1.2 Continuous-Time Multi-State Competing Risks & Hawkes Cascades

All disease onset, acute event, and mortality times are generated in **continuous time** ($O(\text{events})$—never a daily tick loop):

- **Event hazard** for clinical event $k$ at age $a(t)$ and calendar time $t$:
  $$\lambda_{i,k}(t \mid \mathcal{F}_{t^-}) \;=\; \lambda_{0,k}\big(a(t),\, t\big)\,\exp\!\big(\eta_{i,k}(t^-)\big) \;+\; \sum_{e \in \mathcal{H}_i(t^-)} \alpha_{e \to k}\,\exp\!\big(-\beta_{e \to k}(t - t_e)\big)$$
  where:
  - $\lambda_{0,k}(a, t)$ is piecewise-Weibull or Gompertz in age $a(t)$, optionally modulated by seasonal factors (e.g., winter influenza peak) and calendar shocks (e.g., 2020 COVID-19 wave).
  - $\eta_{i,k}(t^-)$ supports main effects of $(\mathbf{u}_i, S_i, U_i^{\text{unobs}})$, active prior diseases/treatments, continuous biomarker values, configurable nonlinearities (`age²`, `BMI²`), higher-order interactions (e.g., `COPD × age`), and piecewise time-varying coefficients (non-proportional hazards).
  - The Hawkes excitation term $\alpha_{e \to k} e^{-\beta_{e \to k}(t - t_e)}$ creates realistic acute clinical cascades (e.g., influenza/COVID $\to$ pneumonia $\to$ hospitalization/ICU; MI $\to$ CHF; NSAID initiation $\to$ acute GI bleed).
- **Exact sampling algorithm:**
  - Piecewise-constant / closed-form Weibull hazard inversion for baseline & chronic transitions.
  - **Ogata thinning** over piecewise upper hazard bounds $\bar{\lambda}_{i,k}$ for Hawkes-excited and state-dependent hazards.
- **Absorbing competing all-cause mortality** ($k = \text{death}$): Gompertz baseline hazard shifted by multimorbidity burden, acute events, and frailty $u_{i,5}$. No biological events occur after true biological death time $T^{\text{death}}_i$.

### 1.3 Integrated General-Population Clinical Pathways (`dgp_version=3`)

All pathways run **simultaneously inside the same general population** (**65 verified RxNorm ingredients**, **40 LOINC measurement panels**, **23 procedures**, **100 structured ICD-10-CM background diseases**, and **25 disjoint exact-null negative controls**) so any OHDSI cohort definition extracts realistic patients and comorbidities from one database:

| Pathway | Core Conditions / Events | Core Drugs (65 RxNorm Ingredients) | Key Biomarkers (40 LOINCs) | Classic OHDSI Tasks Enabled |
|---|---|---|---|---|
| **1. Cardiometabolic & Renal** | HTN, T2DM, dyslipidemia, CKD, CAD, MI, CHF (incl. ADHF), PVD, diabetic complications | 4-class HTN (`ACEi`, `ARB`, `CCB`, `Thiazide`), 4-class T2DM (`Metformin`, `SU`, `SGLT2i`, `GLP-1 RA`), statins, beta-blockers, loop diuretics | BMI, SBP, DBP, HbA1c, glucose, eGFR, Creatinine, BUN, K+, Na+, LDL, HDL, TG, BNP/NT-proBNP | LEGEND-HTN, LEGEND-T2DM, `DCSI`, `Charlson`, T2DM→CKD/MI/Stroke |
| **2. Atrial Fibrillation & Thrombosis** | AFib, ischemic stroke, major bleeding | Warfarin, DOACs (Apixaban/Rivaroxaban) | eGFR, Hemoglobin, Platelets, INR, SBP | Reps 2020 (`CHADS2`, `CHA2DS2-VASc`), AFib DOAC vs Warfarin |
| **3. Musculoskeletal & GI Safety** | Osteoarthritis, peptic ulcer, GI hemorrhage | Celecoxib, Diclofenac, Naproxen, Ibuprofen, PPIs (Omeprazole, Pantoprazole) | Hemoglobin, Hematocrit, Ferritin, Creatinine | Eunomia replacement, `CohortMethod` + `EmpiricalCalibration` / PLP |
| **4. Mental Health** | Major depressive disorder, anxiety, insomnia, substance use + nausea/multi-outcome set | SSRIs / SNRIs (Sertraline, Fluoxetine, Citalopram, Escitalopram, Venlafaxine) | BMI, SBP, TSH, Liver panel | Reps 2018, Reps 2021 (3-yr LTFU) |
| **5. Acute Respiratory / Infection** | COPD, asthma, influenza, COVID-19 (2020+ shift), pneumonia, sepsis | Inhaled bronchodilators, corticosteroids, antibiotics, antivirals | CRP, WBC, Lactate, Procalcitonin, Troponin, Hemoglobin | Williams 2022 (`Seek COVER`), SCCS |
| **6. Neurodegenerative / Aging** | Dementia, mild cognitive impairment, falls/fractures | Donepezil, Memantine | BMI, SBP, HbA1c, Vitamin B12, TSH | John 2022 (`Walters DRS`) |
| **7. Negative Controls** | **25 exact-null outcomes** ($\text{HR}_{\text{drug}} \equiv 1.00$), driven by age, sex, frailty, care-seeking $H_i$, and 4D unmeasured confounding | — | — | Schuemie empirical calibration (`CohortMethod` / `EmpiricalCalibration`) |
| **8. Correlated Background Cloud** | 100 structured ICD-10-CM background conditions + Tier-1 Athena Zipf long tail, clustered across 10 latent clinical dimensions | Concomitant chronic & acute background Rx | Complete metabolic, CBC, lipid, hepatic, cardiac & endocrine panels (40 LOINCs) + 23 procedures | Realistic OMOP high-dimensional spectral geometry & sparsity |

### 1.4 Coupled Longitudinal Biomarkers

Continuous biomarkers (BMI, SBP, DBP, HbA1c, eGFR, Creatinine, LDL, Hemoglobin, CRP, Troponin) follow patient-specific **mixed-effects + Ornstein-Uhlenbeck (OU)** dynamics:

$$dY_{i,m}(t) = \theta_m\Big(\mu_{i,m}(t) - Y_{i,m}(t)\Big)\,dt + \sigma_m\,dW_{i,m}(t)$$

Because the OU transition density is exact Gaussian for any step $\Delta t$:

$$Y_{i,m}(t + \Delta t) \mid Y_{i,m}(t) \;\sim\; \mathcal{N}\!\left(\mu_{i,m} + \big(Y_{i,m}(t) - \mu_{i,m}\big)e^{-\theta_m \Delta t},\; \frac{\sigma_m^2}{2\theta_m}\big(1 - e^{-2\theta_m \Delta t}\big)\right)$$

biomarkers are evaluated **analytically at arbitrary measurement timestamps** with zero time-discretization error. The equilibrium setpoint $\mu_{i,m}(t)$ shifts smoothly with age, latent factors $\mathbf{u}_i$, active diseases (e.g., T2DM shifts HbA1c, CKD reduces eGFR and raises Creatinine, acute MI spikes Troponin, infection spikes CRP), and active medications (e.g., Metformin lowers HbA1c, statins lower LDL, ACEi lowers SBP).

### 1.5 Treatment Assignment, Provider IV, and Adherence

When a patient crosses a clinical indication (diagnosis or biomarker threshold), treatment choice $A_i$ among candidate drugs follows a multinomial logit / hazard policy:

$$\text{logit}\,P(A_i = 1 \mid \mathcal{F}_{t^-}) = \gamma_0 + \boldsymbol{\gamma}_x^\top \mathbf{x}_i(t^-) + \gamma_u U_i^{\text{unobs}} + \nu_{\text{provider}(i)} + \delta_{\text{calendar}}(t)$$

- $\boldsymbol{\gamma}_x$: observed confounding by indication (guideline thresholds + disease severity).
- $\gamma_u$: configurable unmeasured confounding weight (default moderate, dialable to `0.0` for clean randomized/unconfounded baselines).
- $\nu_{\text{provider}} \sim \mathcal{N}(0, \sigma_{\text{iv}}^2)$: provider-preference random effect (valid instrumental variable).
- $\delta_{\text{calendar}}(t)$: secular adoption curves (e.g., SGLT2i and DOAC uptake over 2016–2024).
- **Adherence & refills:** Each initiated drug generates sequential dispensing/prescription episodes with patient-level adherence propensity (Proportion of Days Covered, PDC), days supply (30/60/90d), refill jitter, and discontinuation hazard—producing realistic `drug_era` persistence windows (30-day gap rule).

---

## 2. Layer 2 — Healthcare-System `SiteProfile` Observation Lens ($\mathcal{O}_s$)

Layer 2 transforms each patient's continuous latent timeline into OMOP CDM v5.4 / v5.5 tables according to site profile $s$:

| Dimension | `claims` *(US commercial / Medicare-age claims)* | `gp` *(European general practice)* | `ehr` *(Hospital electronic health record)* | `linked` *(Linked national registry)* |
|---|---|---|---|---|
| **Demographics & Covariate Shift** | Commercial 18–64 age cliff (`p90 ≈ 64`, `0` aged 80+) or Medicare 65+ | Race routinely unrecorded (`0%` known race, matching common European primary-care CDMs) | Full hospital adult mix + US race/ethnicity | Full national population registry |
| **`observation_period`** | Closed enrollment spells with churn, multi-spell re-enrollment & orthogonal LTFU floor | Long continuous registration (`p10 ≈ 0.65y`) | Open-world encounter-inferred (`p10 ≈ 0.26y`) | Long closed registration + registry linkage |
| **Visits (`visit_occurrence`)** | Complete cross-facility OP / ED (`0.28–0.89/py`) / IP | Dense GP/OP; ER (`0.27–0.46/py`) & delayed/incomplete IP | Dense IP / ED / ICU (`visit_detail`) + acute workups | Complete GP + IP / ED / ICU |
| **Diagnoses** | Billing ICD-10-CM/9-CM → SNOMED; calibrated GI bleed PPV (`0.64–0.83`) + secondary IP codes | Coarser primary-care coding; 7–30d hospital discharge lag | Fine SNOMED + IP primary/secondary `condition_status_concept_id` | Dual GP + primary IP |
| **Drugs** | Pharmacy dispensing (`days_supply`, refills, PDC); misses OTC | GP prescribing; misses hospital/IV drugs & primary non-adherence | Dense inpatient MAR; incomplete outpatient refills | Prescribing + dispensing + MAR |
| **Labs & Vitals (`measurement`)** | Sparse vitals (`1.2–1.7%` BMI/BP) & mostly order-only labs | Rich outpatient vitals (`~94%`) + chronic panel orders | Rich vitals (`~90%`) + **Agniel (2018) acute workup lab-presence MNAR** | High-completeness numeric 40-LOINC panels + ranges |
| **`death`** | ~15–50% captured (missed deaths look like disenrollment) | ~67–90% captured with notification lag | High in-hospital capture, low out-of-hospital (silent competing-risk distortion) | ~91–99% via registry linkage |

### Cross-Site Shift & ETL-Quirk Knobs
Every `SiteProfile` exposes explicit perturbations:
- Case-mix / age-pyramid shift and baseline-hazard multiplier.
- MAR / MNAR loss-to-follow-up censoring slope (correlated with frailty / $U_i^{\text{unobs}}$).
- Calendar coding transitions (ICD-9-CM $\to$ ICD-10-CM switch date).
- Deliberate ETL-quirk toggles for robustness testing (`drop_unit_concept_id`, `drop_reference_ranges`, `drop_death_table`, `truncate_lookback_days` capping retained observation period span causally from spell start without peeking at future death, and `day0_outcome_leakage_prob`).

---

## 3. Rao-Blackwellized Ground-Truth Oracle (`oracle.*`)

The oracle lives strictly in `oracle/` (Parquet) or the `oracle` schema (DuckDB/PostgreSQL):

- **`oracle_person`**: `person_id`, `gender_concept_id`, `true_birth_date`, `true_death_date`, `u1..u5`, `u_unobs`, `u_unobs_2..4`, `deprivation`, `care_seeking`, `adherence_pdc`, `provider_id`, `provider_iv`, `provider_iv_anticoag`, `provider_iv_dm`.
- **`oracle_disease_onset`**: `person_id`, `pathway`, `condition_concept_id`, `true_onset_date`, `first_observed_date` (nullable if missed by $\mathcal{O}_s$).
- **Supported Oracle Endpoints:** Exact forward-conditioned competing-risk cumulative incidence (`predict_risk` + `true_risk_se`), survival, and counterfactuals across all **8 clinical endpoints** (`ami`, `stroke`, `gi_bleed`, `chf`, `ckd`, `dementia`, `nausea`, `sepsis`), `death`, and all 25 negative controls.
- **`oracle_treatment`**: `person_id`, `pathway`, `drug_concept_id`, `ingredient_concept_id`, `index_date`, `stop_date`, `true_propensity` (nullable for background drugs), `true_log_hr`.
- **`oracle_metadata`**: `spec_json`, `spec_sha256`, `seed`, `omopsim_version`, `vocab_tier`.

### On-Demand Forward-Conditioned Evaluation (`oracle.predict_risk(...)`, `oracle.counterfactuals(...)`, `oracle.true_hr(...)`)
Given any cohort `(person_id, cohort_start_date)`, target outcome $k$, and horizon $h$:
- **Cause-specific cumulative incidence** $p^*_{i,k}(t_0, h)$ (with sample Monte Carlo standard error `true_risk_se`), **event-free survival** $S^*_{i,k}(t_0, h)$, and **competing mortality risk** over $(t_0, \min(t_0 + h, \text{cal\_end})]$, computed by averaging 16-point adaptive Gauss-Legendre competing-risk integrals across 128 Rao-Blackwellized forward trajectories conditioned strictly on history $\le t_0$ (using Common Random Numbers across counterfactual arms and the exact same Rust hazard kernels as Layer 1).
- **Structural hazard ratios** via `oracle.true_hr(...)` (exact analytical log-HR exponentiated for structurally constant treatment pairs) and **counterfactual contrasts** via `oracle.counterfactuals(...)`.
