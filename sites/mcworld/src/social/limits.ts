// Limits, caps, points and quota answers of the social layer (DESIGN section 3). Pure.

import { ApiError } from '../http.ts';
import { accountStanding, nextResetIso } from '../rules.ts';
import type { SocialAction } from './types.ts';

/** Daily limits per UTC day; index = level - 1. */
export const SOCIAL_DAILY: Readonly<Record<SocialAction, readonly number[]>> = Object.freeze({
  like: Object.freeze([50, 100, 300, 1000, 1000, 1000]),
  save: Object.freeze([50, 100, 300, 1000, 1000, 1000]),
  comment: Object.freeze([10, 30, 100, 300, 500, 500]),
  make: Object.freeze([2, 5, 20, 50, 100, 100]),
  follow: Object.freeze([20, 50, 100, 300, 500, 500]),
});

/** At most this many of an action in any 60 seconds. */
export const SOCIAL_BURST: Readonly<Record<SocialAction, number>> = Object.freeze({
  like: 30,
  save: 30,
  comment: 3,
  make: 1,
  follow: 10,
});

export const BURST_WINDOW_MS = 60_000;
export const SOCIAL_POINTS = { make: 1 } as const;
export const NEW_ACCOUNT_WAIT_MS = 3_600_000;

export const TEXT_LIMITS = {
  comment: 2000,
  commentLinks: 3,
  makeNote: 1000,
  makeTool: 60,
  collectionName: 60,
  collectionDescription: 500,
  reportReason: 500,
  resultLabel: 40,
  resultUnit: 16,
} as const;

export const CAPS = {
  collections: 100,
  collectionItems: 500,
  following: 2000,
  repliesPerThread: 200,
  makeResults: 8,
  makeImageBytes: 2 * 1024 * 1024,
  makeImageSide: 4096,
  makeImageMinSide: 16,
  makeBodyBytes: 3 * 1024 * 1024,
} as const;

export const NOTIFICATIONS_KEPT = 200;
export const NOTIFICATION_MAX_AGE_MS = 90 * 86_400_000;

export const TRENDING = {
  windowDays: 14,
  halfLifeDays: 3,
  refreshMs: 900_000,
  weights: { like: 1, save: 2, download: 1, make: 4 },
} as const;

/** The weight of an event d whole days old, d = 0..13. */
export function decayFactors(): number[] {
  const out: number[] = [];
  for (let d = 0; d < TRENDING.windowDays; d += 1) out.push(0.5 ** (d / TRENDING.halfLifeDays));
  return out;
}

export function dailyLimit(action: SocialAction, points: number): number {
  return SOCIAL_DAILY[action][accountStanding(points).level - 1];
}

const PLURAL: Readonly<Record<SocialAction, string>> = { like: 'likes', save: 'saves', comment: 'comments', make: 'makes', follow: 'follows' };

export function socialQuotaError(action: SocialAction, limit: number, used: number, now: number): ApiError {
  const spent = limit === 1 ? `today's ${action}` : `all ${limit} ${PLURAL[action]} for today`;
  return new ApiError('quota_exceeded', `You have used ${spent}; the limit resets at 00:00 UTC.`, {
    limit,
    used,
    resets_at: nextResetIso(now),
  });
}

export function burstError(limit: number, used: number, now: number): ApiError {
  return new ApiError('quota_exceeded', 'Too many in a minute; wait a moment and try again.', {
    limit,
    used,
    resets_at: new Date(now + BURST_WINDOW_MS).toISOString(),
  });
}
