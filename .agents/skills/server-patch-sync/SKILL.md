---
name: server-patch-sync
description: >-
  Credential-free workflow for syncing code edits from a shared GPU server back to
  GitHub via the user's local workstation. Use whenever code is modified on a shared
  server without GitHub push credentials, or when the user pastes a server `git diff`
  or `.patch` to apply locally and push to `origin`.
---

# Server ↔ Local Credential-Free Git Sync

Never store personal GitHub PATs, passwords, or multi-repo SSH keys on a shared
server account. Keep GitHub write credentials strictly on the local workstation and
transfer server-side code changes as diffs/patches.

## Workflow

1. **On the Shared Server (Export Patch Only)**
   - Inspect status and stage only clean source/config files (never `outputs/`,
     datasets, checkpoints, or `*.local.json` files).
   - Commit locally on the server or keep staged, then export the diff:
     ```bash
     git diff origin/main..HEAD          # if already committed on server
     # or export as a mailbox patch file:
     git format-patch -1 HEAD --stdout > fix.patch
     ```

2. **On the Local Workstation (Apply, Verify, Push)**
   - Apply the server diff/patch cleanly (`git apply` / `git am` or direct edits).
   - Run relevant unit tests / sanity checks locally.
   - Commit and push from local to GitHub:
     ```bash
     git add -u && git commit -m "<concise summary>" && git push origin main
     ```

3. **Back on the Server (Re-align Without Duplicate Commits)**
   - Pull or reset to `origin/main` once safe:
     ```bash
     git fetch origin
     git reset --hard origin/main   # if server commit is now on origin/main
     # or `git pull --rebase` if server has additional unexported local commits
     ```
