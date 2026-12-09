/* Entry of the MCWorld web app (docs/architecture/mcworld.md, section 7): mounts McWorldApp. Built by
 * ../build.mjs into ../dist; the app's source lives in the MetaHz site tree. */
import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import { McWorldApp } from '@/components/mcworld/mcworld-app';

const container = document.getElementById('root');
if (container) createRoot(container).render(<StrictMode><McWorldApp /></StrictMode>);
