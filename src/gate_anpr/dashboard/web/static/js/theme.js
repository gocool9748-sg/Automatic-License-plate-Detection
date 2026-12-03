// Runs before the page paints: apply the saved theme (no flash of the wrong one).
try {
  const t = JSON.parse(localStorage.getItem("anpr.theme") || '"system"');
  if (t === "light" || t === "dark") document.documentElement.dataset.theme = t;
} catch (e) { /* private mode: follow the system */ }
