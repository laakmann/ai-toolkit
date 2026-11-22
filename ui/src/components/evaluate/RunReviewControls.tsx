'use client';

import { Star } from 'lucide-react';

interface Props {
  starred: boolean;
  rating: number | null;
  onToggleStar: () => void;
  onRate: (rating: number) => void;
  compact?: boolean;
}

/**
 * A small Review control shared by the run strip, history rows, and the
 * Starred/Review list. The star is a flag; the five stars are a 1-5 rating.
 */
export default function RunReviewControls({ starred, rating, onToggleStar, onRate, compact = false }: Props) {
  const icon = compact ? 'w-3 h-3' : 'w-3.5 h-3.5';
  return (
    <div
      className="flex items-center gap-0.5"
      onClick={event => event.stopPropagation()}
      title={rating ? `Rated ${rating}/5` : starred ? 'Starred for review' : 'Star or rate for review'}
    >
      <button
        type="button"
        onClick={onToggleStar}
        className={starred ? 'text-amber-300' : 'text-gray-600 hover:text-amber-300'}
        title={starred ? 'Remove star' : 'Star for review'}
      >
        <Star className={`${icon} ${starred ? 'fill-amber-300' : ''}`} />
      </button>
      {[1, 2, 3, 4, 5].map(value => (
        <button
          key={value}
          type="button"
          onClick={() => onRate(value)}
          className={`text-[10px] leading-none px-0.5 ${
            rating != null && value <= rating ? 'text-amber-300' : 'text-gray-600 hover:text-amber-300'
          }`}
          title={rating === value ? 'Clear rating' : `Rate ${value}/5`}
        >
          ★
        </button>
      ))}
    </div>
  );
}
