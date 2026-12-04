/* omopsim interactive UI controller (zero dependencies) */

(function () {
  "use strict";

  // 1. Theme persistence
  const root = document.documentElement;
  const saved = localStorage.getItem("omopsim-theme");
  const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  const initialTheme = saved || (prefersDark ? "dark" : "light");
  root.setAttribute("data-theme", initialTheme);

  const themeBtn = document.getElementById("theme-toggle");
  function syncThemeIcon() {
    if (!themeBtn) return;
    const isDark = root.getAttribute("data-theme") === "dark";
    themeBtn.setAttribute("aria-label", isDark ? "Switch to light mode" : "Switch to dark mode");
    themeBtn.innerHTML = isDark
      ? '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="5"/><path d="M12 1v2M12 21v2M4.22 4.22l1.42 1.42M18.36 18.36l1.42 1.42M1 12h2M21 12h2M4.22 19.78l1.42-1.42M18.36 5.64l1.42-1.42"/></svg>'
      : '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>';
  }
  syncThemeIcon();
  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      localStorage.setItem("omopsim-theme", next);
      syncThemeIcon();
    });
  }

  // 2. Code tabs (Hero & Docs)
  document.querySelectorAll("[data-tab-group]").forEach((group) => {
    const tabs = group.querySelectorAll("[data-tab]");
    const panes = group.querySelectorAll("[data-pane]");
    tabs.forEach((tab) => {
      tab.addEventListener("click", () => {
        const key = tab.getAttribute("data-tab");
        tabs.forEach((t) => t.classList.toggle("active", t === tab));
        panes.forEach((p) => p.classList.toggle("active", p.getAttribute("data-pane") === key));
      });
    });
  });

  // 3. Copy buttons
  document.querySelectorAll("[data-copy-target]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const selector = btn.getAttribute("data-copy-target");
      let text = "";
      if (selector === "active-pane") {
        const container = btn.closest("[data-tab-group]");
        const active = container && container.querySelector(".code-pane.active");
        text = active ? active.innerText : "";
      } else {
        const el = document.querySelector(selector);
        text = el ? el.innerText : "";
      }
      if (!text) return;
      try {
        await navigator.clipboard.writeText(text.trim());
        const orig = btn.textContent;
        btn.textContent = "Copied";
        btn.classList.add("copied");
        setTimeout(() => {
          btn.textContent = orig;
          btn.classList.remove("copied");
        }, 1600);
      } catch (_err) {
        btn.textContent = "Select & Copy";
      }
    });
  });

  // 4. Interactive Two-Layer Observation Lens Explorer
  const LENS_DATA = {
    gp: {
      title: "EU Primary Care (gp — European primary care)",
      summary:
        "Long continuous registration spells, rich outpatient vitals & chronic labs, GP prescribing (missing inpatient MAR), delayed hospital discharge reporting, and EU GDPR race suppression (0% known race).",
      bars: [
        { label: "Outpatient vitals capture (BMI / BP)", val: "93.7%", pct: 94 },
        { label: "Numeric lab result completeness", val: "88.0%", pct: 88 },
        { label: "GI Bleed 1-code PPV (1M Athena)", val: "81.1%", pct: 81 },
        { label: "Biological death capture", val: "67.2%", pct: 67, amber: true },
        { label: "Known race completeness (EU GDPR)", val: "0.0%", pct: 2, amber: true }
      ],
      tags: ["Long registration (p10 0.65y)", "GP prescribing", "ER 0.27–0.46/py", "GDPR race=0%", "Zero payer_plan_period"]
    },
    claims: {
      title: "US Claims (claims — Commercial & Medicare claims)",
      summary:
        "Closed insurance enrollment spells with churn and payer_plan_period records, billing ICD-10/9 codes across OP/ED/IP, pharmacy dispensing with PDC/days_supply, sparse vitals (1.2–1.7%), and realistic commercial 18–64 age cliff (p90 = 64).",
      bars: [
        { label: "Outpatient vitals capture (BMI / BP)", val: "1.2–1.7%", pct: 3, amber: true },
        { label: "Numeric lab result completeness (order-only)", val: "18.0%", pct: 18, amber: true },
        { label: "GI Bleed 1-code PPV (Comm / Med)", val: "64.1–83.0%", pct: 74 },
        { label: "In-hospital biological death capture", val: "15.7%", pct: 16, amber: true },
        { label: "Payer plan spell coverage", val: "100%", pct: 100 }
      ],
      tags: ["Commercial 18–64 cliff", "Churn spells (1.27/pt)", "Pharmacy dispensing", "ER 0.28–0.89/py", "Agniel claims null"]
    },
    ehr: {
      title: "Hospital EHR (ehr — Academic hospital EHR)",
      summary:
        "Open-world encounter-inferred observation periods, dense inpatient/ED/ICU visit_detail and MAR, primary/secondary IP coding, and prospective Agniel (2018) acute workup lab-presence signal (+0.0055 CHF / +0.0026 AMI AUROC lift).",
      bars: [
        { label: "Vitals capture (BMI / BP)", val: "90.1%", pct: 90 },
        { label: "Numeric lab result completeness", val: "94.0%", pct: 94 },
        { label: "GI Bleed 1-code PPV (IP/ER def3: 93–97%)", val: "81.6%", pct: 82 },
        { label: "Out-of-hospital death capture (in-hosp only)", val: "15.4%", pct: 15, amber: true },
        { label: "EHR GI Bleed PLP AUROC (v2: 0.546)", val: "0.716", pct: 72 }
      ],
      tags: ["Encounter-inferred obs", "Agniel lab-presence MNAR", "IP/ICU visit_detail", "Inpatient MAR", "T2DM/CHF IP PPV 94–98%"]
    },
    linked: {
      title: "Linked National Registry (linked — Linked national registry)",
      summary:
        "Gold-standard multi-source linkage combining continuous registration, complete primary care + hospital IP/ED/ICU visits, prescribing + dispensing + MAR, full 40-LOINC numeric panels, and national death registry capture.",
      bars: [
        { label: "Vitals & 40-LOINC numeric lab completeness", val: "95.0%", pct: 95 },
        { label: "National registry death capture", val: "90.9%", pct: 91 },
        { label: "Cross-setting visit completeness", val: "98.0%", pct: 98 },
        { label: "Mean observation duration", val: "7.59 yrs", pct: 84 },
        { label: "DQD 2.9.1 pass rate (v5.4 & v5.5)", val: "100.0%", pct: 100 }
      ],
      tags: ["Registry death linkage", "GP + IP + ED + ICU", "Prescribing + MAR", "40 LOINCs + 23 procedures", "Zero PHI"]
    }
  };

  const lensTitle = document.getElementById("lens-title");
  const lensSummary = document.getElementById("lens-summary");
  const lensBars = document.getElementById("lens-bars");
  const lensTags = document.getElementById("lens-tags");

  function renderLens(key) {
    const item = LENS_DATA[key];
    if (!item || !lensTitle || !lensBars) return;
    lensTitle.textContent = item.title;
    lensSummary.textContent = item.summary;
    lensBars.innerHTML = item.bars
      .map(
        (b) => `
      <div class="metric-row">
        <div class="metric-row-top">
          <span>${b.label}</span>
          <strong>${b.val}</strong>
        </div>
        <div class="bar-track">
          <div class="bar-fill ${b.amber ? "amber" : ""}" style="width: ${b.pct}%"></div>
        </div>
      </div>`
      )
      .join("");
    lensTags.innerHTML = item.tags.map((t) => `<span class="tag">${t}</span>`).join("");
  }

  document.querySelectorAll("[data-lens]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const key = btn.getAttribute("data-lens");
      document.querySelectorAll("[data-lens]").forEach((b) => b.classList.toggle("active", b === btn));
      renderLens(key);
    });
  });
  if (lensTitle) renderLens("gp");

  // 5. Docs live filter
  const docSearch = document.getElementById("docs-search");
  if (docSearch) {
    const sections = Array.from(document.querySelectorAll(".doc-section"));
    const navLinks = Array.from(document.querySelectorAll(".docs-nav a"));
    docSearch.addEventListener("input", () => {
      const q = docSearch.value.trim().toLowerCase();
      sections.forEach((sec) => {
        const hit = !q || sec.innerText.toLowerCase().includes(q);
        sec.style.display = hit ? "" : "none";
      });
      navLinks.forEach((lnk) => {
        const targetId = lnk.getAttribute("href").replace(/^#/, "");
        const sec = document.getElementById(targetId);
        lnk.style.display = !sec || sec.style.display !== "none" ? "" : "none";
      });
    });
  }

  // 6. Benchmark section filter tabs
  document.querySelectorAll("[data-bench-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.getAttribute("data-bench-filter");
      document.querySelectorAll("[data-bench-filter]").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll("[data-bench-group]").forEach((panel) => {
        const show = target === "all" || panel.getAttribute("data-bench-group") === target;
        panel.style.display = show ? "" : "none";
      });
    });
  });
})();
