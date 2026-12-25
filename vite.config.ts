import { defineConfig } from 'vite';

export default defineConfig({
  // Relative paths, so the build works at username.github.io/any-repo-name/
  base: './',
  worker: { format: 'es' },
});
