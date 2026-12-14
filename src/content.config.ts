import { defineCollection } from 'astro:content';
import { glob } from 'astro/loaders';
import { z } from 'astro/zod';

// The file name is the URL, kept exactly as Jekyll served it (case and commas included).
const fileNameAsId = ({ entry }: { entry: string }) => entry.replace(/\.md$/, '');

const posts = defineCollection({
  loader: glob({ pattern: '*.md', base: './src/content/posts', generateId: fileNameAsId }),
  schema: z.object({
    title: z.string(),
    date: z.coerce.date(),
    description: z.string(),
    image: z.string().optional(),
    tags: z.array(z.string()).default([]),
    series: z
      .object({
        name: z.string(),
        part: z.number().int().positive(),
      })
      .optional(),
  }),
});

const notes = defineCollection({
  loader: glob({ pattern: '*.md', base: './src/content/notes', generateId: fileNameAsId }),
  schema: z.object({
    title: z.string(),
    date: z.coerce.date(),
    description: z.string(),
    image: z.string().optional(),
  }),
});

export const collections = { posts, notes };
