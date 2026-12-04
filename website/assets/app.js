/* omopsim interactive UI controller (theme button, ARIA tabs, clipboard copy, docs search + scrollspy) */

(function () {
  "use strict";

  const root = document.documentElement;
  const themeBtn = document.getElementById("theme-toggle");

  function syncThemeBtn() {
    if (!themeBtn) return;
    const dark = root.getAttribute("data-theme") === "dark";
    themeBtn.setAttribute("aria-label", dark ? "Switch to light mode" : "Switch to dark mode");
    themeBtn.innerHTML = dark
      ? '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M4.93 19.07l1.41-1.41M17.66 6.34l1.41-1.41"/></svg>'
      : '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/></svg>';
  }

  syncThemeBtn();
  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      root.setAttribute("data-theme", next);
      try {
        localStorage.setItem("omopsim-theme", next);
      } catch (_e) {}
      syncThemeBtn();
    });
  }

  // ARIA-compliant code tabs
  document.querySelectorAll("[data-tab-group]").forEach((group) => {
    const tabs = group.querySelectorAll('[role="tab"]');
    const panes = group.querySelectorAll("[data-pane]");
    tabs.forEach((tab) => {
      tab.addEventListener("click", () => {
        const key = tab.getAttribute("data-tab");
        tabs.forEach((t) => {
          const active = t === tab;
          t.classList.toggle("active", active);
          t.setAttribute("aria-selected", active ? "true" : "false");
        });
        panes.forEach((p) => {
          const active = p.getAttribute("data-pane") === key;
          p.classList.toggle("active", active);
          p.hidden = !active;
        });
      });
    });
  });

  // Clipboard copy with reliable reset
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
      const prev = btn.textContent;
      try {
        await navigator.clipboard.writeText(text.trim());
        btn.textContent = "Copied";
      } catch (_e) {
        btn.textContent = "Select & Copy";
      }
      setTimeout(() => {
        btn.textContent = prev;
      }, 1500);
    });
  });

  // Mobile TOC drawer: collapse by default on narrow viewports so content starts above the fold
  const tocDrawer = document.getElementById("toc-drawer");
  if (tocDrawer && window.innerWidth <= 920) {
    tocDrawer.removeAttribute("open");
  }

  // Docs search filter: hides orphaned .toc-group headers + shows empty state
  const filterInput = document.getElementById("docs-filter");
  const filterEmpty = document.getElementById("filter-empty");
  const sections = Array.from(document.querySelectorAll(".doc-section"));
  const tocLinks = Array.from(document.querySelectorAll(".docs-toc a"));
  const tocGroups = Array.from(document.querySelectorAll(".toc-group"));

  if (filterInput && sections.length) {
    filterInput.addEventListener("input", () => {
      const q = filterInput.value.trim().toLowerCase();
      let visibleCount = 0;

      sections.forEach((sec) => {
        const match = !q || sec.innerText.toLowerCase().includes(q);
        sec.style.display = match ? "" : "none";
        if (match) visibleCount += 1;
      });

      tocLinks.forEach((a) => {
        const id = a.getAttribute("href").replace(/^#/, "");
        const sec = document.getElementById(id);
        a.style.display = !sec || sec.style.display !== "none" ? "" : "none";
      });

      tocGroups.forEach((grp) => {
        let sib = grp.nextElementSibling;
        let hasVisible = false;
        while (sib && !sib.classList.contains("toc-group")) {
          if (sib.tagName === "A" && sib.style.display !== "none") {
            hasVisible = true;
            break;
          }
          sib = sib.nextElementSibling;
        }
        grp.style.display = hasVisible ? "" : "none";
      });

      if (filterEmpty) {
        filterEmpty.style.display = visibleCount === 0 ? "block" : "none";
      }
    });
  }

  // Scrollspy with bottom-of-page fallback so the final section always activates
  if (sections.length && tocLinks.length) {
    const setActive = (id) => {
      tocLinks.forEach((a) => a.classList.toggle("active", a.getAttribute("href") === "#" + id));
    };

    const onScroll = () => {
      const atBottom = window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 24;
      if (atBottom) {
        const visibleSecs = sections.filter((s) => s.style.display !== "none");
        if (visibleSecs.length) {
          setActive(visibleSecs[visibleSecs.length - 1].id);
          return;
        }
      }
      let current = null;
      for (const sec of sections) {
        if (sec.style.display === "none") continue;
        if (sec.getBoundingClientRect().top <= 110) current = sec.id;
      }
      if (current) setActive(current);
    };

    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
  }
})();
