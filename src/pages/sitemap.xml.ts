import { getNotesNewestFirst, getPostsNewestFirst, noteUrl, postUrl } from '../lib/content';
import { site } from '../lib/site';

const fixedPages = ['/', '/writing/', '/work/', '/projects/', '/paper-notes/', '/resume/'];

export async function GET() {
  const posts = await getPostsNewestFirst();
  const notes = await getNotesNewestFirst();
  const entries = [
    ...fixedPages.map((path) => ({ path, updated: undefined as Date | undefined })),
    ...posts.map((post) => ({ path: postUrl(post), updated: post.data.date })),
    ...notes.map((note) => ({ path: noteUrl(note), updated: note.data.date })),
  ];
  const urlElements = entries
    .map(({ path, updated }) => {
      const location = new URL(encodeURI(path), site.url).href.replace(/&/g, '&amp;');
      const lastModified = updated ? `<lastmod>${updated.toISOString().slice(0, 10)}</lastmod>` : '';
      return `  <url><loc>${location}</loc>${lastModified}</url>`;
    })
    .join('\n');
  const body = `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${urlElements}\n</urlset>\n`;
  return new Response(body, { headers: { 'Content-Type': 'application/xml' } });
}
