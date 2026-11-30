(() => {
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const videos = [...document.querySelectorAll("video")];

  // Autoplay (muted) only when visible and motion is allowed; controls stay available either way.
  if (!reduce && "IntersectionObserver" in window) {
    const io = new IntersectionObserver((entries) => {
      for (const e of entries) {
        const v = e.target;
        if (e.isIntersecting && !v.dataset.userPaused) v.play().catch(() => {});
        else v.pause();
      }
    }, { threshold: 0.5 });
    videos.forEach((v) => {
      v.addEventListener("pause", () => { if (v.dataset.auto !== "1" && !v.ended) v.dataset.userPaused = "1"; });
      v.addEventListener("play", () => { delete v.dataset.userPaused; });
      io.observe(v);
    });
  }

  // Only one video decodes at a time.
  videos.forEach((v) => v.addEventListener("play", () => videos.forEach((o) => o !== v && o.pause())));

  // Theme: explicit choice is stored; otherwise the OS preference applies (see CSS).
  const root = document.documentElement;
  document.getElementById("theme-toggle")?.addEventListener("click", () => {
    const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
    const next = dark ? "light" : "dark";
    root.dataset.theme = next;
    try { localStorage.setItem("theme", next); } catch {}
  });

  const btn = document.getElementById("copy-bib");
  btn?.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(document.getElementById("bib-text").textContent);
      btn.textContent = "Copied";
    } catch { btn.textContent = "Select & copy"; }
    setTimeout(() => (btn.textContent = "Copy"), 1800);
  });
})();
