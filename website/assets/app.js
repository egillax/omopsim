/* omopsim website controller: theme toggle, code tabs, clipboard copy, table highlight, docs search + scrollspy */

(function () {
  "use strict";

  // 1. Light / dark theme
  const root = document.documentElement;
  const saved = localStorage.getItem("omopsim-theme");
  const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
  root.setAttribute("data-theme", saved || (prefersDark ? "dark" : "light"));

  const themeBtn = document.getElementById("theme-toggle");
  function syncThemeBtn() {
    if (!themeBtn) return;
    const dark = root.getAttribute("data-theme") === "dark";
    themeBtn.setAttribute("aria-label", dark ? "Switch to light mode" : "Switch to dark mode");
    themeBtn.innerHTML = dark
      ? '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41"/></svg>'
      : '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>';
  }
  syncThemeBtn();
  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      localStorage.setItem("omopsim-theme", next);
      syncThemeBtn();
    });
  }

  // 2. Code tabs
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

  // 3. Copy to clipboard
  document.querySelectorAll("[data-copy-target]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const sel = btn.getAttribute("data-copy-target");
      let text = "";
      if (sel === "active-pane") {
        const grp = btn.closest("[data-tab-group]");
        const pane = grp && grp.querySelector(".code-pane.active");
        text = pane ? pane.innerText : "";
      } else {
        const el = document.querySelector(sel);
        text = el ? el.innerText : "";
      }
      if (!text) return;
      try {
        await navigator.clipboard.writeText(text.trim());
        const prev = btn.textContent;
        btn.textContent = "Copied";
        setTimeout(() => {
          btn.textContent = prev;
        }, 1400);
      } catch (_e) {
        btn.textContent = "Copy failed";
      }
    });
  });

  // 4. Site modality column highlight (table stays fully visible at all times)
  const modBtns = document.querySelectorAll("[data-col-focus]");
  const modTable = document.getElementById("modality-table");
  if (modBtns.length && modTable) {
    modBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const col = btn.getAttribute("data-col-focus");
        modBtns.forEach((b) => b.classList.toggle("active", b === btn));
        modTable.querySelectorAll("[data-col]").forEach((cell) => {
          cell.classList.toggle("col-active", col !== "all" && cell.getAttribute("data-col") === col);
        });
      });
    });
  }

  // 5. Docs filter + scrollspy
  const filterInput = document.getElementById("docs-filter");
  const sections = Array.from(document.querySelectorAll(".doc-section"));
  const tocLinks = Array.from(document.querySelectorAll(".docs-toc a"));

  if (filterInput && sections.length) {
    filterInput.addEventListener("input", () => {
      const q = filterInput.value.trim().toLowerCase();
      sections.forEach((sec) => {
        const match = !q || sec.innerText.toLowerCase().includes(q);
        sec.style.display = match ? "" : "none";
      });
      tocLinks.forEach((a) => {
        const id = a.getAttribute("href").replace(/^#/, "");
        const sec = document.getElementById(id);
        a.style.display = !sec || sec.style.display !== "none" ? "" : "none";
      });
    });
  }

  if (sections.length && tocLinks.length && "IntersectionObserver" in window) {
    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries.filter((e) => e.isIntersecting);
        if (!visible.length) return;
        const id = visible[0].target.id;
        tocLinks.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === "#" + id));
      },
      { rootMargin: "-80px 0px -65% 0px", threshold: 0 }
    );
    sections.forEach((s) => observer.observe(s));
  }

  // 6. Benchmark section filter
  const benchBtns = document.querySelectorAll("[data-bench-filter]");
  if (benchBtns.length) {
    benchBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.getAttribute("data-bench-filter");
        benchBtns.forEach((b) => b.classList.toggle("active", b === btn));
        document.querySelectorAll("[data-bench-group]").forEach((sec) => {
          sec.style.display = target === "all" || sec.getAttribute("data-bench-group") === target ? "" : "none";
        });
      });
    });
  }
})();
