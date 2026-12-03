// First-admin setup page (only while the database has no accounts).

import { icon, pwField, wirePasswordField } from "/static/js/ui.js";

const form = document.getElementById("setup-form");
const msg = document.getElementById("setup-msg");
const btn = document.getElementById("setup-btn");
document.getElementById("pw-slot").innerHTML = pwField("password", "Password", { meter: true }) + pwField("confirm", "Password again");
wirePasswordField(form);

function fail(text) {
  msg.hidden = false;
  msg.className = "form-error";
  msg.innerHTML = `${icon("alert", "sm")}<span></span>`;
  msg.querySelector("span").textContent = text;
  msg.classList.remove("shake"); void msg.offsetWidth; msg.classList.add("shake");
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  if (form.password.value !== form.confirm.value) return fail("The two passwords are different.");
  btn.classList.add("loading");
  btn.disabled = true;
  try {
    const r = await fetch("/api/setup", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Requested-With": "anpr" },
      body: JSON.stringify({ token: form.token.value.trim(), username: form.username.value.trim(),
                             display_name: form.display_name.value.trim(), password: form.password.value }),
    });
    const data = await r.json().catch(() => ({}));
    if (r.ok) { location.replace("/#/users"); return; }
    if (r.status === 409) { location.replace("/login"); return; }
    fail(data.error || "Setup failed.");
  } catch {
    fail("Cannot reach the server. Try again in a moment.");
  } finally {
    btn.classList.remove("loading");
    btn.disabled = false;
  }
});
