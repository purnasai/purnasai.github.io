import { getCollection, type CollectionEntry } from 'astro:content';

export type Post = CollectionEntry<'posts'>;
export type Note = CollectionEntry<'notes'>;

export async function getPostsNewestFirst(): Promise<Post[]> {
  const posts = await getCollection('posts');
  return posts.sort((first, second) => second.data.date.valueOf() - first.data.date.valueOf());
}

export async function getSeriesParts(): Promise<Post[]> {
  const posts = await getCollection('posts', (post) => Boolean(post.data.series));
  return posts.sort((first, second) => (first.data.series?.part ?? 0) - (second.data.series?.part ?? 0));
}

export async function getNotesNewestFirst(): Promise<Note[]> {
  const notes = await getCollection('notes');
  return notes.sort((first, second) => second.data.date.valueOf() - first.data.date.valueOf());
}

export function postUrl(post: Post): string {
  return `/${post.id}/`;
}

export function noteUrl(note: Note): string {
  return `/talks/${note.id}/`;
}

export function formatDate(date: Date): string {
  return date.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'Asia/Kolkata' });
}

export function readingMinutes(markdownBody: string | undefined): number {
  const wordCount = (markdownBody ?? '').replace(/```[\s\S]*?```/g, ' ').split(/\s+/).filter(Boolean).length;
  return Math.max(1, Math.round(wordCount / 230));
}

// Short titles: the series titles carry a subtitle after a colon or a question mark.
export function shortTitle(title: string): string {
  const subtitleStart = title.search(/:\s|\?\s/);
  if (subtitleStart === -1) return title;
  return title[subtitleStart] === '?' ? title.slice(0, subtitleStart + 1) : title.slice(0, subtitleStart);
}
