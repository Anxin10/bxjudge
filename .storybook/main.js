import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

/** Storybook for the local workbench pages. Synthetic fixtures only: no run data, frames or videos. */
const local = fileURLToPath(new URL('../storybook/local', import.meta.url));
// Real runs and videos (storybook/build_local.py) are served by the dev server only;
// `storybook build` never sees them, so a static build stays synthetic.
const dev = process.argv.includes('dev');

const config = {
  framework: { name: '@storybook/html-vite', options: {} },
  stories: ['../storybook/stories/**/*.stories.js'],
  staticDirs: dev && existsSync(local) ? [{ from: '../storybook/local', to: '/local' }] : [],
  core: { disableTelemetry: true },
};
export default config;
