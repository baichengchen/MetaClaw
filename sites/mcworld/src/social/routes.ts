// All social routes of MCWorld (docs/architecture/mcworld.md section 13), mounted by
// src/worker.ts after the existing routes. Each package owns its own route module; no two
// modules share a path pattern.

import { COLLECTION_ROUTES } from './collections-routes.ts';
import { DISCUSSION_ROUTES } from './discussion-routes.ts';
import { META_ROUTES } from './meta-routes.ts';
import { PEOPLE_ROUTES } from './people-routes.ts';
import type { SocialRoute } from './types.ts';
import { VIEWER_ROUTES } from './viewer-routes.ts';

export const SOCIAL_ROUTES: readonly SocialRoute[] = [
  ...META_ROUTES,
  ...COLLECTION_ROUTES,
  ...DISCUSSION_ROUTES,
  ...PEOPLE_ROUTES,
  ...VIEWER_ROUTES,
];
