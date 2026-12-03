// Users (admin): add, edit role / name, disable, reset password, delete.

import { agoEpoch, api, esc, initials, state } from "../core.js";
import { busy, confirmDialog, emptyState, errorState, formData, genPassword, icon, modal, pwField, roleBadge, skeletonRows, toast, toastError, wirePasswordField } from "../ui.js";

function roleChooser(current) {
  return `<div class="field"><span class="label">Role</span>
    <div class="stack" style="gap:8px">
      <label class="panel row" style="cursor:pointer;flex-wrap:nowrap;align-items:flex-start;padding:10px 12px">
        <input type="radio" name="role" value="operator" ${current !== "admin" ? "checked" : ""} style="margin-top:4px">
        <span><b>Operator</b><br><span class="small muted">Gate guards: watch live, search, export, correct plates, acknowledge alerts.</span></span></label>
      <label class="panel row" style="cursor:pointer;flex-wrap:nowrap;align-items:flex-start;padding:10px 12px">
        <input type="radio" name="role" value="admin" ${current === "admin" ? "checked" : ""} style="margin-top:4px">
        <span><b>Admin</b><br><span class="small muted">Everything operators can do, plus users, the watchlist and the audit log.</span></span></label>
    </div></div>`;
}

function showError(m, msg) {
  const err = m.el.querySelector(".form-error");
  err.hidden = false;
  err.textContent = msg;
  err.classList.remove("shake"); void err.offsetWidth; err.classList.add("shake");
}

function addUser() {
  const m = modal({
    title: "Add a user",
    subtitle: "Give the user name and password to the person - they can change the password later under My account.",
    body: `<form class="form-grid" autocomplete="off" novalidate>
      <div class="form-row">
        <div class="field"><label for="f-username">User name</label><input class="input" id="f-username" name="username" placeholder="e.g. guard1" maxlength="32" required>
          <span class="hint">Letters, digits, . - _</span></div>
        <div class="field"><label for="f-display">Full name</label><input class="input" id="f-display" name="display_name" placeholder="e.g. Ravi Kumar" maxlength="64"></div>
      </div>
      ${roleChooser("operator")}
      ${pwField("password", "Password", { meter: true })}
      <button type="button" class="btn btn-sm btn-ghost" data-gen style="justify-self:start">${icon("key", "sm")}Generate a strong password</button>
      <div class="form-error" hidden></div>
    </form>`,
    foot: `<button class="btn" data-close>Cancel</button><button class="btn btn-primary" data-save>${icon("plus", "sm")}Create user</button>`,
  });
  const form = m.el.querySelector("form");
  wirePasswordField(form);
  setTimeout(() => form.username.focus(), 30);
  m.el.querySelector("[data-gen]").onclick = () => {
    form.password.value = genPassword();
    form.password.type = "text";
    form.password.dispatchEvent(new Event("input"));
  };
  const save = () => busy(m.el.querySelector("[data-save]"), async () => {
    const d = formData(form);
    d.role = form.querySelector("[name=role]:checked").value;
    try {
      const u = await api("/api/users", { method: "POST", body: d });
      toast(`${u.username} can now sign in.`, "success", { title: "User created" });
      m.close(u);
    } catch (e) { showError(m, e.message); }
  });
  m.el.querySelector("[data-save]").onclick = save;
  form.onsubmit = (e) => { e.preventDefault(); save(); };
  return m.done;
}

function editUser(u) {
  const self = u.id === state.me.id;
  const m = modal({
    title: `Edit ${u.username}`,
    body: `<form class="form-grid" autocomplete="off">
      <div class="field"><label for="f-display">Full name</label><input class="input" id="f-display" name="display_name" value="${esc(u.display_name)}" maxlength="64"></div>
      ${self ? `<div class="form-note">${icon("info", "sm")}<span>You cannot change your own role or disable your own account.</span></div>` : roleChooser(u.role)}
      ${self ? "" : `<label class="switch"><input type="checkbox" name="active" ${u.active ? "checked" : ""}>Account active (a disabled user is signed out and cannot sign in)</label>`}
      <div class="form-error" hidden></div>
    </form>`,
    foot: `<button class="btn" data-close>Cancel</button><button class="btn btn-primary" data-save>${icon("check", "sm")}Save</button>`,
  });
  const form = m.el.querySelector("form");
  const save = () => busy(m.el.querySelector("[data-save]"), async () => {
    const d = formData(form);
    const body = { display_name: d.display_name };
    if (!self) { body.role = form.querySelector("[name=role]:checked").value; body.active = d.active; }
    try { await api(`/api/users/${u.id}`, { method: "PUT", body }); toast(`${u.username} updated.`); m.close(true); }
    catch (e) { showError(m, e.message); }
  });
  m.el.querySelector("[data-save]").onclick = save;
  form.onsubmit = (e) => { e.preventDefault(); save(); };
  return m.done;
}

function resetPassword(u) {
  const m = modal({
    title: `New password for ${u.username}`,
    subtitle: "They will be signed out everywhere and must use the new password.",
    body: `<form class="form-grid" autocomplete="off">
      ${pwField("password", "New password", { meter: true })}
      <button type="button" class="btn btn-sm btn-ghost" data-gen style="justify-self:start">${icon("key", "sm")}Generate a strong password</button>
      <div class="form-error" hidden></div></form>`,
    foot: `<button class="btn" data-close>Cancel</button><button class="btn btn-primary" data-save>${icon("key", "sm")}Set password</button>`,
  });
  const form = m.el.querySelector("form");
  wirePasswordField(form);
  setTimeout(() => form.password.focus(), 30);
  m.el.querySelector("[data-gen]").onclick = () => {
    form.password.value = genPassword();
    form.password.type = "text";
    form.password.dispatchEvent(new Event("input"));
  };
  const save = () => busy(m.el.querySelector("[data-save]"), async () => {
    try {
      await api(`/api/users/${u.id}/password`, { method: "POST", body: { password: form.password.value } });
      toast(`Password changed for ${u.username}.`);
      m.close(true);
    } catch (e) { showError(m, e.message); }
  });
  m.el.querySelector("[data-save]").onclick = save;
  form.onsubmit = (e) => { e.preventDefault(); save(); };
  return m.done;
}

function syncBanner(a) {
  const ok = a.last_ok && !a.error;
  return `<div class="form-note ${ok ? "" : "warn"}" style="align-items:center">${icon(ok ? "refresh" : "alert", "sm")}
    <span style="flex:1">Accounts are managed on the <b>account site</b> and synced here every minute
      (last sync ${esc(agoEpoch(a.last_ok))}${a.error ? ` - <b>problem:</b> ${esc(a.error)}` : ""}). This list is read-only.</span>
    <a class="btn btn-sm" href="${esc(a.managed_by)}" target="_blank" rel="noopener">${icon("users", "sm")}Open account site</a></div>`;
}

export default {
  title: "Users",
  adminOnly: true,
  render(root) {
    const managed = state.accounts && state.accounts.managed_by ? state.accounts : null;
    root.innerHTML = `
      <div class="page-head">
        <div><h1>Users</h1><p>Who can sign in to the dashboard, and what they can do.</p></div>
        ${managed ? "" : `<button class="btn btn-primary" id="us-add">${icon("plus", "sm")}Add user</button>`}
      </div>
      ${managed ? syncBanner(managed) : ""}
      <article class="card"><div class="table-wrap"><table class="table">
        <thead><tr><th>User</th><th>Role</th><th>Status</th><th>Last sign-in</th><th>Signed in on</th><th>Password changed</th><th></th></tr></thead>
        <tbody id="us-rows">${skeletonRows(4, 7)}</tbody></table></div></article>`;
    const tbody = root.querySelector("#us-rows");
    let rows = [];

    async function load() {
      try { rows = (await api("/api/users")).rows; }
      catch (e) {
        tbody.innerHTML = `<tr><td colspan="7">${errorState(e.message)}</td></tr>`;
        tbody.querySelector("[data-retry]")?.addEventListener("click", load);
        return;
      }
      if (!rows.length) { tbody.innerHTML = `<tr><td colspan="7">${emptyState("No users", "", "users")}</td></tr>`; return; }
      tbody.innerHTML = rows.map((u) => `
        <tr>
          <td><div class="user-cell"><span class="avatar sm">${esc(initials(u.display_name || u.username))}</span>
            <div><b>${esc(u.display_name || u.username)}${u.id === state.me.id ? ' <span class="badge">You</span>' : ""}</b><small>${esc(u.username)}</small></div></div></td>
          <td>${roleBadge(u.role)}</td>
          <td>${u.active ? `<span class="badge good">${icon("check")}Active</span>` : `<span class="badge bad">${icon("lock")}Disabled</span>`}</td>
          <td class="muted">${esc(agoEpoch(u.last_login))}</td>
          <td class="muted">${u.sessions ? `${u.sessions} device${u.sessions > 1 ? "s" : ""}` : "—"}</td>
          <td class="muted">${esc(agoEpoch(u.pw_changed_at))}</td>
          <td class="num">${managed ? "" : `<div class="btn-group" style="justify-content:flex-end;flex-wrap:nowrap">
            <button class="btn btn-ghost btn-sm" data-edit="${u.id}">${icon("edit", "sm")}Edit</button>
            <button class="btn btn-ghost btn-sm" data-pw="${u.id}">${icon("key", "sm")}Password</button>
            ${u.id === state.me.id ? "" : `<button class="btn btn-ghost btn-icon btn-sm" data-del="${u.id}" title="Delete" aria-label="Delete ${esc(u.username)}">${icon("trash", "sm")}</button>`}
          </div>`}</td>
        </tr>`).join("");
      const find = (id) => rows.find((u) => u.id === Number(id));
      tbody.querySelectorAll("[data-edit]").forEach((b) => { b.onclick = async () => { if (await editUser(find(b.dataset.edit))) load(); }; });
      tbody.querySelectorAll("[data-pw]").forEach((b) => { b.onclick = async () => { if (await resetPassword(find(b.dataset.pw))) load(); }; });
      tbody.querySelectorAll("[data-del]").forEach((b) => {
        b.onclick = async () => {
          const u = find(b.dataset.del);
          if (!(await confirmDialog({ title: `Delete ${u.username}?`, message: "They are signed out at once and can no longer sign in. Their past actions stay in the audit log.", confirm: "Delete user", danger: true }))) return;
          try { await api(`/api/users/${u.id}`, { method: "DELETE" }); toast(`${u.username} deleted.`); load(); }
          catch (e) { toastError(e); }
        };
      });
    }
    root.querySelector("#us-add")?.addEventListener("click", async () => { if (await addUser()) load(); });
    load();
  },
};
