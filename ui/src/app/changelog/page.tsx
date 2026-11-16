import type { Metadata } from 'next';
import ChangelogView from '@/components/ChangelogView';
import { CHANGELOG_ENTRIES, CHANGELOG_REPO_URL } from '@/changelog/entries';
import { CHANGELOG_BASE, CHANGELOG_COMMITS } from '@/changelog/commits.generated';
import { getAppVersion } from '@/server/appVersion';

export const metadata: Metadata = {
  title: "What's New - Ostris AI-Toolkit",
  description: 'Fork changes since the last upstream sync.',
};

export default function ChangelogPage() {
  return (
    <ChangelogView
      entries={CHANGELOG_ENTRIES}
      commits={CHANGELOG_COMMITS}
      range={CHANGELOG_BASE}
      repoUrl={CHANGELOG_REPO_URL}
      appVersion={getAppVersion()}
    />
  );
}
