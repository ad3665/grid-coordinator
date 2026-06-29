# Publishing this project to GitHub (Windows, step by step)

You said you have a GitHub account but haven't pushed code before. This guide
walks through it the first time. You only need to do **steps 1–3** once on
your computer — every project after this skips straight to step 4.

---

## Step 1 — Install Git for Windows (one-time)

1. Go to <https://git-scm.com/download/win> and download the installer.
2. Run it. On every screen, **just click Next** (the defaults are fine).
3. Open **PowerShell** (Start menu → type "PowerShell" → Enter).
4. Verify the install:
   ```powershell
   git --version
   ```
   You should see something like `git version 2.45.x.windows.1`.

## Step 2 — Tell Git who you are (one-time)

Use the same email you used to sign up for GitHub.

```powershell
git config --global user.name "Abhinanda Dutta"
git config --global user.email "your-github-email@example.com"
```

## Step 3 — Generate a Personal Access Token (one-time)

GitHub no longer accepts your password for `git push`. You'll use a
Personal Access Token (PAT) instead — think of it as a long, one-purpose
password.

1. Go to <https://github.com/settings/tokens?type=beta>.
2. Click **Generate new token** → **Fine-grained tokens**.
3. Token name: `grid-coordinator-laptop`.
4. Expiration: **90 days** (or longer if you prefer).
5. Repository access: **All repositories** (simpler; you can tighten later).
6. Permissions → **Repository permissions**: set **Contents** to
   **Read and write**.
7. Click **Generate token**.
8. **Copy the token immediately and paste it into a password manager** —
   GitHub shows it once and never again.

The first time you `git push`, GitHub will prompt for username + password
in PowerShell. Paste your **GitHub username** as the username and the
**PAT** as the password. Windows will remember it via Credential Manager.

---

## Step 4 — Create the empty repository on GitHub

1. Go to <https://github.com/new>.
2. Repository name: `grid-coordinator`.
3. Description: *LLM-based multi-agent grid coordinator — CMU Agentic AI capstone*.
4. Public or Private — **Public** is what the capstone asks for.
5. **Leave "Initialize this repository with a README" UNCHECKED**. We already
   have one locally and double-initialising causes a merge conflict on
   first push.
6. Leave .gitignore and license as **None** (we have both locally).
7. Click **Create repository**.

GitHub then shows you the URL. Copy it. It looks like:

```
https://github.com/ad3665/grid-coordinator.git
```

---

## Step 5 — Push the project (from this folder)

Open PowerShell, navigate to the project folder, and run:

```powershell
cd "C:\Users\dutta\OneDrive - XRCOMM\Documents - XRCOMM\LLM work\grid-coordinator"

# Initialise git here
git init

# Add everything (.gitignore makes sure we skip venvs / __pycache__ / .env)
git add .

# First commit
git commit -m "Initial commit: grid coordinator capstone MVP"

# Tell git where 'origin' (the GitHub copy) lives — REPLACE with YOUR URL
git remote add origin https://github.com/ad3665/grid-coordinator.git

# Push to GitHub. The first push needs -u to set the upstream.
git branch -M main
git push -u origin main
```

When it prompts for credentials, paste your **GitHub username** and the
**PAT** from Step 3.

Refresh the GitHub page — your code is up.

---

## Step 6 — Verify it's reviewable

Open your repo URL in a browser and check:

- The README renders at the top (it should — that's why we put it in the
  root).
- The directory tree matches the layout in `README.md`.
- Click into `src/grid_coordinator/controller.py` — it should display with
  syntax highlighting.

---

## After the first push: pushing changes later

Once a repo exists on GitHub, this is the whole loop you ever need:

```powershell
git add .
git commit -m "Short description of what you changed"
git push
```

No `-u origin main` needed after the first time. Push as often as you want.

---

## Common first-time pitfalls

- **"fatal: not a git repository"** → you forgot to `cd` into the project
  folder before running `git` commands.
- **"failed to push some refs"** → you initialised the GitHub repo *with* a
  README in step 4. Easiest fix: delete the GitHub repo and re-create it
  unchecked, then re-push. Or run `git pull origin main --rebase` first.
- **Password rejected** → you pasted your GitHub password instead of the PAT.
  Use the PAT from step 3.
- **OneDrive lock warnings** → close any file from the project folder that
  Word / Excel / PowerPoint has open. OneDrive sometimes holds a lock that
  Git can't get past until the app releases it.

---

## A note on what *not* to commit

`.gitignore` already excludes the most common offenders (virtualenvs,
caches, audit logs, `.env`). If you ever paste a real API key into the
project, put it only in `.env` (never `.env.example`). Even so, before
pushing, take a moment to scan:

```powershell
git status
```

If `.env` shows up there for any reason, do not commit it — add it to
`.gitignore` first.

---

## Submitting the link in Canvas

For the capstone 7.1 submission, the report and the presentation both ask
for the repo URL. Use the public URL form:

```
https://github.com/ad3665/grid-coordinator
```

(No `.git` suffix when sharing for review — that's only for `git clone`.)

That URL goes in **§9 of the final report** and on **slide 10** of the
presentation. Replace `[your-username]` in both places with your actual
GitHub handle before you submit.
