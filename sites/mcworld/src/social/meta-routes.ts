// GET /api/v1/social/rules (DESIGN 2.1): the social limits, points and text limits, public.

import { json } from '../http.ts';
import { CAPS, NEW_ACCOUNT_WAIT_MS, SOCIAL_DAILY, SOCIAL_POINTS, TEXT_LIMITS } from './limits.ts';
import type { SocialHandler, SocialRoute } from './types.ts';

export function socialRules(): Record<string, unknown> {
  return {
    daily: {
      like: [...SOCIAL_DAILY.like],
      save: [...SOCIAL_DAILY.save],
      comment: [...SOCIAL_DAILY.comment],
      make: [...SOCIAL_DAILY.make],
      follow: [...SOCIAL_DAILY.follow],
    },
    points: { make: SOCIAL_POINTS.make },
    text: {
      comment: TEXT_LIMITS.comment,
      comment_links: TEXT_LIMITS.commentLinks,
      make_note: TEXT_LIMITS.makeNote,
      make_tool: TEXT_LIMITS.makeTool,
      collection_name: TEXT_LIMITS.collectionName,
      collection_description: TEXT_LIMITS.collectionDescription,
      report_reason: TEXT_LIMITS.reportReason,
    },
    caps: {
      collections: CAPS.collections,
      collection_items: CAPS.collectionItems,
      following: CAPS.following,
      make_results: CAPS.makeResults,
      make_image_bytes: CAPS.makeImageBytes,
      make_image_side: CAPS.makeImageSide,
    },
    new_account_wait_ms: NEW_ACCOUNT_WAIT_MS,
  };
}

const getRules: SocialHandler = async () => json(socialRules());

export const META_ROUTES: readonly SocialRoute[] = [{ pattern: /^\/api\/v1\/social\/rules$/, methods: { GET: getRules } }];
