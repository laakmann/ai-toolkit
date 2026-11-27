'use client';

import { useState } from 'react';
import { apiClient } from '@/utils/api';
import usePollLoop from '@/hooks/usePollLoop';
import type { JobWithStorage } from '@/types';

export default function useJob(jobID: string, reloadInterval: null | number = null, includeStorage = false) {
  const [job, setJob] = useState<JobWithStorage | null>(null);
  const [status, setStatus] = useState<'idle' | 'loading' | 'success' | 'error'>('idle');

  const refreshJob = () => {
    setStatus('loading');
    const params: Record<string, string> = { id: jobID };
    if (includeStorage) params.include_storage = 'true';
    return apiClient
      .get('/api/jobs', { params })
      .then(res => res.data)
      .then(data => {
        console.log('Job:', data);
        setJob(data);
        setStatus('success');
      })
      .catch(error => {
        console.error('Error fetching datasets:', error);
        setStatus('error');
      });
  };

  usePollLoop(refreshJob, reloadInterval, [jobID, includeStorage]);

  return { job, setJob, status, refreshJob };
}
