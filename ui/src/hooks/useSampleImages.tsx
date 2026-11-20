'use client';

import { useState } from 'react';
import { apiClient } from '@/utils/api';
import usePollLoop from '@/hooks/usePollLoop';
import type { SampleRound } from '@/utils/sampleRounds';

export default function useSampleImages(jobID: string, reloadInterval: null | number = null) {
  const [sampleImages, setSampleImages] = useState<string[]>([]);
  // Round/slot descriptors. Empty for an older API or a job without samples;
  // the grid falls back to positional rows in that case.
  const [rounds, setRounds] = useState<SampleRound[]>([]);
  const [status, setStatus] = useState<'idle' | 'loading' | 'success' | 'error'>('idle');

  const refreshSampleImages = () => {
    setStatus('loading');
    return apiClient
      .get(`/api/jobs/${jobID}/samples`)
      .then(res => res.data)
      .then(data => {
        console.log('Fetched sample images:', data);
        if (data.samples) {
          setSampleImages(data.samples);
        }
        setRounds(Array.isArray(data.rounds) ? data.rounds : []);
        setStatus('success');
      })
      .catch(error => {
        console.error('Error fetching datasets:', error);
        setStatus('error');
      });
  };

  usePollLoop(refreshSampleImages, reloadInterval, [jobID]);

  return { sampleImages, setSampleImages, rounds, status, refreshSampleImages };
}
