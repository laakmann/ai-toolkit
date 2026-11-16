# Project instructions

## Keep the changelog current

This fork maintains a user-facing changelog at `/changelog`, linked from the sidebar version footer.

After committing a deployable or user-facing change (new feature, behavior change, notable fix, UI or config change), update it before moving on:

1. Add or adjust a highlight in `ui/src/changelog/entries.ts`. Include the date, relevant commit hash(es), config keys, and a “where to find it” pointer.
2. Regenerate the commit appendix:
   ```bash
   python scripts/generate_changelog.py
   ```
3. Verify coverage:
   ```bash
   python scripts/generate_changelog.py --check --strict
   ```
4. Commit the changelog update with the change when practical, or as an immediate follow-up commit.

Notes:

- Do not edit `ui/src/changelog/commits.generated.ts` by hand; regenerate it.
- The generator compares `HEAD` against `upstream/main` (currently v0.13.42 at `4a7f2853`). Pass `--base <commit>` if the upstream remote is unavailable.
- Chores, tests, docs-only changes, and internal refactors do not need a highlight. `--check` enforces coverage for `feat`, `fix`, and `perf` commits.
- Commits scoped `changelog` are ignored so the changelog does not list itself.
- If a `feat`/`fix`/`perf` change is intentionally not user-facing, add a short highlight anyway or update the generator’s ignored set with a comment explaining why.
