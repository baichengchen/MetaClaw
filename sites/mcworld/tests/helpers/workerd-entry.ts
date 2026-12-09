// TEST-ONLY Worker entry for tests/workerd.test.ts. Never deployed and never under src/.
// It runs the real createWorker in workerd with its keys taken from the test-only binding
// TEST_JWKS (a JSON key set the test generated), so the test signs its own tokens exactly
// as tests/helpers/tokens.ts does. Clock and random source are workerd's own.

import { createWorker } from '../../src/worker.ts';
import type { Env, WorkerContext } from '../../src/worker.ts';
import type { KeySet, PublicJwk } from '../../src/auth.ts';

type TestEnv = Env & { TEST_JWKS: string };

let worker: ReturnType<typeof createWorker> | null = null;

export default {
  fetch(request: Request, env: TestEnv, ctx: WorkerContext): Promise<Response> {
    worker ??= createWorker({
      fetchKeys: async (): Promise<KeySet> => ({ keys: (JSON.parse(env.TEST_JWKS) as { keys: PublicJwk[] }).keys, maxAgeSeconds: 3600 }),
    });
    return worker.fetch(request, env, ctx);
  },
};
