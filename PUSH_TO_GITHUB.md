# Pushing this project to GitHub with Antigravity

This folder is a self-contained repository. `.gitignore` already keeps out the
virtual environment (`.venv/`), the price cache (`data/`) and Python caches,
so you can stage everything that remains.

Repository name used below: **`kalman-pairs-trading`**

---

## 0. One-time git setup (only if you have never committed on this PC)

In Antigravity open **Terminal → New Terminal** and run (with your own details):

```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

## 1. Open the folder

**File → Open Folder… → `C:\finance projects\kalman-pairs-trading`**

Open this project folder itself, not `C:\finance projects`. Each project must be
its own repository for its GitHub Pages website to work.

## 2. Create the repository and publish it

1. Open the **Source Control** panel (the branch icon in the left bar, or `Ctrl+Shift+G`).
2. Click **Initialize Repository**.
3. Hover **Changes** and click **+** (Stage All Changes).
4. Write a commit message, e.g. `Kalman-filter hedge ratio study`, and click **Commit**.
5. Click **Publish Branch** and sign in to GitHub if asked.
6. Choose **Publish to GitHub public repository** and name it `kalman-pairs-trading`.

<details>
<summary>Same thing from the terminal</summary>

```bash
git init -b main
git add .
git commit -m "Kalman-filter hedge ratio study"
# create an EMPTY public repo named kalman-pairs-trading on github.com first, then:
git remote add origin https://github.com/<your-username>/kalman-pairs-trading.git
git push -u origin main
```
</details>

## 3. Turn on the website (GitHub Pages, free https)

On github.com open the repository, then go to **Settings → Pages**:
- **Source:** Deploy from a branch
- **Branch:** `main`, folder **`/docs`**, then **Save**

About a minute later the site is live at
`https://<your-username>.github.io/kalman-pairs-trading/`

## 4. Fill in your username and add the GitHub button

1. In `README.md`, replace both `<your-username>` placeholders.
2. Rebuild the site with a link back to the code:
   ```bash
   .venv\Scripts\python run.py --repo-url https://github.com/<your-username>/kalman-pairs-trading
   ```
   No `.venv` yet? Create it first: `python -m venv .venv` then
   `.venv\Scripts\pip install -r requirements.txt`.
3. Commit (`Add repo link`) and **Sync Changes** / push.

## 5. Check
- The **Actions** tab shows the `tests` workflow passing (green tick).
- The website loads and the "View code on GitHub" button works.
- `report/Kalman_Pairs_Trading_Report.pdf` opens in the browser on GitHub.

---

### Prompt for Antigravity's agent

If you would rather let the Antigravity agent do it, paste this:

> This folder is a finished Python research project. Initialise a git repository on
> branch `main`, stage everything allowed by `.gitignore`, commit with the message
> "Kalman-filter hedge ratio study", and publish it to my GitHub account as a
> **public** repository named `kalman-pairs-trading`. Do not add or commit `.venv/`
> or `data/`. Do not change any source files. When done, tell me the repository
> URL and remind me to enable GitHub Pages from `main` → `/docs`.
