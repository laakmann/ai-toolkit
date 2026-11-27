export type ChangelogArea = 'losses' | 'training' | 'datasets' | 'slider' | 'ui' | 'reliability';

export type ChangelogKind = 'feature' | 'improvement' | 'fix' | 'performance';

export type ChangelogCommitType =
  | 'feat'
  | 'fix'
  | 'perf'
  | 'refactor'
  | 'docs'
  | 'test'
  | 'chore'
  | 'build'
  | 'ci'
  | 'style'
  | 'revert'
  | 'merge'
  | 'other';

export interface ChangelogCommit {
  /** Full commit hash. */
  hash: string;
  /** Abbreviated hash used in the UI. */
  shortHash: string;
  /** Commit date in YYYY-MM-DD form. */
  date: string;
  type: ChangelogCommitType;
  scope: string | null;
  subject: string;
}

export interface ChangelogWhere {
  label: string;
  /** Internal route (starts with `/`) or external URL. Omit for a text-only hint. */
  href?: string;
}

export interface ChangelogEntry {
  id: string;
  title: string;
  summary: string;
  bullets?: string[];
  /** First day the feature landed, YYYY-MM-DD. */
  date: string;
  /** Last day for entries that span multiple commits, YYYY-MM-DD. */
  endDate?: string;
  kind: ChangelogKind;
  area: ChangelogArea;
  commits: string[];
  where: ChangelogWhere[];
  configKeys?: string[];
}

export interface ChangelogRange {
  baseCommit: string;
  baseVersion: string;
  headCommit: string;
  branch: string;
  generatedAt: string;
}

export const CHANGELOG_AREA_LABELS: Record<ChangelogArea, string> = {
  losses: 'Losses',
  training: 'Training',
  datasets: 'Datasets',
  slider: 'Slider',
  ui: 'UI',
  reliability: 'Reliability',
};

export const CHANGELOG_KIND_LABELS: Record<ChangelogKind, string> = {
  feature: 'Feature',
  improvement: 'Improvement',
  fix: 'Fix',
  performance: 'Performance',
};
