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

## Write explanations as Documents articles

Longer explanations — how a feature behaves, why a default is what it is, first-principles background — belong in `ui/src/content/docs/`, which backs the `/docs` tab. The directory is read at request time, so adding or editing an article needs no rebuild in the dev container.

1. Add `<slug>.md`; the file name is the link (`ema.md` → `/docs?a=ema`). Slugs are lowercase letters, digits and dashes. A leading `_` keeps a file out of the list (drafts, templates).
2. Start the file with flat frontmatter:
   ```markdown
   ---
   title: ...
   summary: One or two sentences for the list and search.
   tags: [ema, checkpoints]
   order: 20
   ---
   ```
   `title` and `summary` are optional (they fall back to the first heading and first paragraph), but write them.
3. Link to an article from config help by adding `href: '/docs?a=<slug>'` to a `ConfigDoc` entry in `ui/src/docs.tsx`; the modal then shows a "Read more in Documents" link.
4. Markdown is rendered by the dependency-free parser in `ui/src/utils/markdownDoc.ts`: headings, lists, tables, fenced code, quotes, links. No syntax highlighting and no raw HTML.
5. `testing/docs.test.ts` checks every shipped article parses and has a title and summary, so a malformed file fails the test run instead of breaking the page.
