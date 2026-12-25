import { defineConfig } from 'vitest/config';

export default defineConfig({
  // Relative paths, so the build works at username.github.io/any-repo-name/
  base: './',
  worker: { format: 'es' },
  test: { setupFiles: 'tests/seed.ts' },
});
