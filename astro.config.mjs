// @ts-check
import { defineConfig } from 'astro/config';

export default defineConfig({
  site: 'https://purnasai.github.io',
  // Old Jekyll pages that moved. Each becomes a small page that forwards to the new address.
  redirects: {
    '/about': '/',
    '/cv': '/paper-notes',
    '/talks': '/paper-notes',
    '/portfolio': '/paper-notes',
    '/year-archive': '/writing',
    '/tags': '/writing',
    '/categories': '/writing',
    '/sitemap': '/',
    '/collection-archive': '/writing',
    '/page-archive': '/writing',
  },
  markdown: {
    shikiConfig: {
      themes: { light: 'github-light', dark: 'github-dark' },
      wrap: false,
    },
  },
});
