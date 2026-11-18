import type { Metadata } from 'next';
import DocsView from '@/components/DocsView';
import { readDocs } from '@/server/docs';

// Articles are files an author can edit in place, so they are read per request
// instead of being baked into the build.
export const dynamic = 'force-dynamic';

export const metadata: Metadata = {
  title: 'Documents & FAQ - Ostris AI-Toolkit',
  description: 'Plain-language explanations of how the toolkit behaves, and why.',
};

export default function DocsPage() {
  return <DocsView articles={readDocs()} />;
}
