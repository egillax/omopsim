//! Deterministic per-person random number generation (`SplitMix64 -> PCG64`).
//!
//! Each `person_id` derives independent `PCG64` streams keyed by `(seed, person_id, domain)`
//! so that:
//! - outputs are bit-for-bit identical regardless of Rayon thread count,
//! - generating `N1 < N2` persons produces an exact prefix of `N2`, and
//! - Layer 1 (`Biology`) and Layer 2 (`SiteObservation`) are strictly decoupled, allowing the
//!   same latent population to be projected through multiple healthcare-system `SiteProfile`s.

const PCG_DEFAULT_MULTIPLIER_128: u128 = 0x2360_ED05_1FC6_5DA4_4385_DF64_9FCC_F645;

/// Independent RNG domains per person.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub enum StreamDomain {
    /// Layer 1 latent demographics, copula, disease onset, labs, treatment, mortality.
    Biology = 0x4249_4F4C_4F47_5931,
    /// Layer 2 healthcare-system observation lens (`claims` / `gp` / `ehr` / `linked`).
    SiteObservation = 0x5349_5445_4C45_4E53,
    /// Auxiliary oracle sampling if ever needed.
    Oracle = 0x4F52_4143_4C45_3031,
}

impl StreamDomain {
    /// Parse a domain tag from its canonical string name.
    pub fn from_name(name: &str) -> Result<Self, String> {
        match name {
            "bio" | "biology" => Ok(Self::Biology),
            "site" | "site_observation" => Ok(Self::SiteObservation),
            "oracle" => Ok(Self::Oracle),
            other => Err(format!(
                "unknown RNG stream domain '{other}'; expected 'bio', 'site', or 'oracle'"
            )),
        }
    }
}

/// Feature-level substream tags.
///
/// Keying each Layer-1 and Layer-2 subsystem onto its own independent `SplitMix64 -> PCG64`
/// substream ensures that enabling or modifying one feature (e.g. negative controls, background
/// cloud size, misclassification, SCCS, or drug-utilization modules) NEVER reshuffles RNG draws
/// in unrelated subsystems.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u64)]
pub enum FeatureTag {
    BioDemographics = 0x1001_524E_475F_4445,
    BioChronic = 0x1002_524E_475F_4348,
    BioTreatments = 0x1003_524E_475F_5458,
    BioAcute = 0x1004_524E_475F_4143,
    BioNegativeControls = 0x1005_524E_475F_4E43,
    BioBackground = 0x1006_524E_475F_4247,
    BioBackgroundDrugs = 0x100B_524E_475F_4244,
    BioMortality = 0x1007_524E_475F_4D54,
    BioLabs = 0x1008_524E_475F_4C42,
    BioRecognition = 0x1009_524E_475F_5243,
    BioSccs = 0x100A_524E_475F_5343,
    BioDus = 0x100C_524E_475F_4455,
    BioCustomTco = 0x100D_524E_475F_5443,
    BioUnobsExtra = 0x100E_524E_475F_5545,
    BioSyndromeClusters = 0x100F_524E_475F_5343,
    BioProdromalAcuity = 0x1011_524E_475F_5041,
    BioAdSwitch = 0x1012_524E_475F_4153,
    BioDrugEffects = 0x1013_524E_475F_4445,
    SiteObsPeriods = 0x2001_524E_475F_4F50,
    SiteDeath = 0x2002_524E_475F_4454,
    SiteConditions = 0x2003_524E_475F_434E,
    SiteNegativeControlConditions = 0x2004_524E_475F_4E43,
    SiteBackgroundConditions = 0x2005_524E_475F_4247,
    SiteTreatments = 0x2006_524E_475F_5458,
    SiteBackgroundTreatments = 0x2007_524E_475F_4254,
    SiteWellness = 0x2008_524E_475F_574C,
    SiteAgnielMnar = 0x2009_524E_475F_4D4E,
    SiteLabs = 0x200A_524E_475F_4C42,
    SiteMisclassification = 0x200B_524E_475F_4D43,
    SiteDus = 0x200C_524E_475F_4455,
    SiteInpatient = 0x200D_524E_475F_4950,
    SiteSccs = 0x200E_524E_475F_5343,
    SiteCustomTco = 0x200F_524E_475F_5443,
    SiteSecondaryIpCoding = 0x2010_524E_475F_5349,
    SiteErVisits = 0x2011_524E_475F_4552,
    SiteLabPanels = 0x2012_524E_475F_4C50,
    SiteDrugEffects = 0x2013_524E_475F_4445,
}

/// SplitMix64 mixing generator used solely for deterministic key expansion.
#[derive(Clone, Copy, Debug)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    #[inline]
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// 128-bit state, 64-bit output PCG-XSL-RR generator with buffered normal state.
#[derive(Clone, Copy, Debug)]
pub struct Pcg64 {
    state: u128,
    inc: u128,
    has_spare_normal: bool,
    spare_normal: f64,
}

impl Pcg64 {
    /// Derive a deterministic per-person, per-domain stream from `(seed, person_id, domain)`.
    #[inline]
    pub fn for_person(seed: u64, person_id: u64, domain: StreamDomain) -> Self {
        // Mix all three inputs nonlinearly through SplitMix64 so adjacent person IDs
        // and adjacent seeds land in completely uncorrelated 128-bit state/increment spaces.
        let mut sm = SplitMix64::new(
            seed.wrapping_mul(0xD1B5_4A32_D192_ED03)
                ^ person_id.wrapping_mul(0x94D0_49BB_1331_11EB)
                ^ (domain as u64),
        );
        let init_state = (u128::from(sm.next_u64()) << 64) | u128::from(sm.next_u64());
        let init_seq = (u128::from(sm.next_u64()) << 64) | u128::from(sm.next_u64());
        Self::from_seed_and_seq(init_state, init_seq)
    }

    /// Derive a deterministic per-person, per-domain, per-feature substream.
    #[inline]
    pub fn for_person_feature(
        seed: u64,
        person_id: u64,
        domain: StreamDomain,
        tag: FeatureTag,
    ) -> Self {
        let mut sm = SplitMix64::new(
            seed.wrapping_mul(0xD1B5_4A32_D192_ED03)
                ^ person_id.wrapping_mul(0x94D0_49BB_1331_11EB)
                ^ (domain as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
                ^ (tag as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
        );
        let init_state = (u128::from(sm.next_u64()) << 64) | u128::from(sm.next_u64());
        let init_seq = (u128::from(sm.next_u64()) << 64) | u128::from(sm.next_u64());
        Self::from_seed_and_seq(init_state, init_seq)
    }

    /// Standard PCG64 seeding protocol ensuring an odd increment and warm state transition.
    #[inline]
    pub fn from_seed_and_seq(init_state: u128, init_seq: u128) -> Self {
        let mut rng = Self {
            state: 0,
            inc: (init_seq << 1) | 1,
            has_spare_normal: false,
            spare_normal: 0.0,
        };
        let _ = rng.next_u64();
        rng.state = rng.state.wrapping_add(init_state);
        let _ = rng.next_u64();
        rng
    }

    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self
            .state
            .wrapping_mul(PCG_DEFAULT_MULTIPLIER_128)
            .wrapping_add(self.inc);
        let xorshifted = ((self.state >> 64) as u64) ^ (self.state as u64);
        let rot = (self.state >> 122) as u32;
        xorshifted.rotate_right(rot)
    }

    /// Uniform double strictly in `(0.0, 1.0)` (safe for `ln()` and never rounds to `1.0`).
    #[inline(always)]
    pub fn next_uniform_open01(&mut self) -> f64 {
        // Use 52 high bits with half-ULP offset -> ((u >> 12) + 0.5) * 2^-52.
        // Because f64 has 53 significand bits, every value from 0.5 * 2^-52 up to
        // (2^52 - 0.5) * 2^-52 = 1.0 - 2^-53 is exactly representable and strictly in (0, 1).
        let bits = self.next_u64() >> 12;
        ((bits as f64) + 0.5) * (1.0 / ((1_u64 << 52) as f64))
    }

    /// Standard Normal `N(0, 1)` via Marsaglia polar method (exact, branch-light, cached pair).
    #[inline]
    pub fn next_standard_normal(&mut self) -> f64 {
        if self.has_spare_normal {
            self.has_spare_normal = false;
            return self.spare_normal;
        }
        loop {
            let u = 2.0 * self.next_uniform_open01() - 1.0;
            let v = 2.0 * self.next_uniform_open01() - 1.0;
            let s = u * u + v * v;
            if s > 0.0 && s < 1.0 {
                let scale = (-2.0 * s.ln() / s).sqrt();
                self.spare_normal = v * scale;
                self.has_spare_normal = true;
                return u * scale;
            }
        }
    }

    /// Standard Exponential `Exp(1)` via exact inverse CDF.
    #[inline(always)]
    pub fn next_exponential(&mut self) -> f64 {
        -self.next_uniform_open01().ln()
    }

    /// Bernoulli trial with probability `p`.
    #[inline(always)]
    pub fn next_bernoulli(&mut self, p: f64) -> bool {
        if p <= 0.0 {
            return false;
        }
        if p >= 1.0 {
            return true;
        }
        self.next_uniform_open01() < p
    }
}

/// Independent deterministic provider-preference instrumental variable `N(0, sd^2)`.
///
/// Each clinical pathway passes a distinct `pathway_tag` so provider preferences across
/// pathways (e.g. NSAID choice vs AFib anticoagulation vs T2DM second-line therapy) are
/// mutually independent and satisfy the IV exclusion restriction.
#[inline]
pub fn provider_iv_normal(seed: u64, provider_id: i64, pathway_tag: u64, sd: f64) -> f64 {
    let mut sm = SplitMix64::new(
        seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ (provider_id as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ pathway_tag.wrapping_mul(0x94D0_49BB_1331_11EB),
    );
    let init_state = (u128::from(sm.next_u64()) << 64) | u128::from(sm.next_u64());
    let init_seq = (u128::from(sm.next_u64()) << 64) | u128::from(sm.next_u64());
    let mut rng = Pcg64::from_seed_and_seq(init_state, init_seq);
    rng.next_standard_normal() * sd
}

/// Draw one standard normal per person `1..=n_persons` in deterministic Rayon chunks.
///
/// Serves as the M0 verification harness for thread invariance and prefix stability.
pub fn sample_normals_parallel(
    seed: u64,
    n_persons: usize,
    domain: StreamDomain,
    num_threads: Option<usize>,
) -> Result<Vec<f64>, String> {
    use rayon::prelude::*;

    let compute = || {
        (1..=n_persons as u64)
            .into_par_iter()
            .map(|person_id| {
                let mut rng = Pcg64::for_person(seed, person_id, domain);
                rng.next_standard_normal()
            })
            .collect::<Vec<f64>>()
    };

    if let Some(threads) = num_threads {
        if threads == 0 {
            return Err("num_threads must be >= 1".to_string());
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|e| format!("failed to build Rayon thread pool: {e}"))?;
        Ok(pool.install(compute))
    } else {
        Ok(compute())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thread_invariant_and_prefix_stable() {
        let one = sample_normals_parallel(42, 500, StreamDomain::Biology, Some(1)).unwrap();
        let four = sample_normals_parallel(42, 500, StreamDomain::Biology, Some(4)).unwrap();
        assert_eq!(one, four, "output must be bit-for-bit identical across thread counts");

        let small = sample_normals_parallel(42, 100, StreamDomain::Biology, Some(2)).unwrap();
        assert_eq!(&one[..100], &small[..], "N=100 must be an exact prefix of N=500");
    }

    #[test]
    fn biology_and_site_streams_are_independent() {
        let bio = sample_normals_parallel(42, 200, StreamDomain::Biology, Some(1)).unwrap();
        let site =
            sample_normals_parallel(42, 200, StreamDomain::SiteObservation, Some(1)).unwrap();
        assert_ne!(bio, site);
        let identical = bio.iter().zip(site.iter()).filter(|(a, b)| a == b).count();
        assert_eq!(identical, 0);
    }

    #[test]
    fn standard_normal_and_exponential_moments_match() {
        let mut rng = Pcg64::for_person(12345, 1, StreamDomain::Biology);
        let n = 50_000;
        let mut sum_z = 0.0;
        let mut sum_z2 = 0.0;
        let mut sum_e = 0.0;
        for _ in 0..n {
            let z = rng.next_standard_normal();
            sum_z += z;
            sum_z2 += z * z;
            sum_e += rng.next_exponential();
        }
        let mean_z = sum_z / n as f64;
        let var_z = sum_z2 / n as f64 - mean_z * mean_z;
        let mean_e = sum_e / n as f64;
        assert!(mean_z.abs() < 0.02, "normal mean out of bounds: {mean_z}");
        assert!((var_z - 1.0).abs() < 0.03, "normal var out of bounds: {var_z}");
        assert!((mean_e - 1.0).abs() < 0.03, "exp mean out of bounds: {mean_e}");
    }

    #[test]
    fn open01_extremes_strictly_inside_unit_interval() {
        let lo = ((0_u64 >> 12) as f64 + 0.5) * (1.0 / ((1_u64 << 52) as f64));
        let hi = ((u64::MAX >> 12) as f64 + 0.5) * (1.0 / ((1_u64 << 52) as f64));
        assert!(lo > 0.0 && lo < 1.0);
        assert!(hi > 0.0 && hi < 1.0);
        assert!((-hi.ln()).is_finite() && -hi.ln() > 0.0);
    }

    #[test]
    fn provider_ivs_are_pathway_independent() {
        let n = 1_000_i64;
        let mut s_xy = 0.0;
        let mut s_x2 = 0.0;
        let mut s_y2 = 0.0;
        for pid in 1..=n {
            let x = provider_iv_normal(42, pid, 1, 0.5);
            let y = provider_iv_normal(42, pid, 2, 0.5);
            s_xy += x * y;
            s_x2 += x * x;
            s_y2 += y * y;
        }
        let corr = s_xy / (s_x2 * s_y2).sqrt();
        assert!(corr.abs() < 0.10, "cross-pathway provider IV correlation too high: {corr}");
    }
}
