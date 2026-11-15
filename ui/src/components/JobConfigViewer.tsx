'use client';

import { useMemo, useState } from 'react';
import Editor from '@monaco-editor/react';
import { Job } from '@prisma/client';

import { toYaml } from '@/utils/configYaml';
import JobConfigHistory from '@/components/JobConfigHistory';

interface Props {
  job: Job;
}

type Mode = 'current' | 'history';

export default function JobConfigViewer({ job }: Props) {
  const [mode, setMode] = useState<Mode>('current');

  const editorValue = useMemo(() => {
    if (!job?.job_config) return '';
    try {
      return toYaml(JSON.parse(job.job_config));
    } catch (error) {
      console.error('Error rendering job config:', error);
      return '';
    }
  }, [job]);

  return (
    <div className="flex h-full min-h-0 flex-col">
      <div className="flex shrink-0 items-center gap-1 border-b border-gray-800 px-2 py-1">
        <button
          type="button"
          onClick={() => setMode('current')}
          className={`rounded px-2 py-1 text-xs ${
            mode === 'current' ? 'bg-gray-700 text-white' : 'text-gray-400 hover:bg-gray-800'
          }`}
        >
          Current
        </button>
        <button
          type="button"
          onClick={() => setMode('history')}
          className={`rounded px-2 py-1 text-xs ${
            mode === 'history' ? 'bg-gray-700 text-white' : 'text-gray-400 hover:bg-gray-800'
          }`}
        >
          History
        </button>
      </div>

      <div className="min-h-0 flex-1">
        {mode === 'current' ? (
          <Editor
            height="100%"
            width="100%"
            defaultLanguage="yaml"
            value={editorValue}
            theme="vs-dark"
            options={{
              minimap: { enabled: true },
              scrollBeyondLastLine: false,
              automaticLayout: true,
              readOnly: true,
            }}
          />
        ) : (
          <JobConfigHistory job={job} />
        )}
      </div>
    </div>
  );
}
