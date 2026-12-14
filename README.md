# purnasai.github.io

My personal site: writing, work, projects and paper notes. Built with [Astro](https://astro.build) and deployed to GitHub Pages by GitHub Actions.

## Run it locally

```bash
npm install
npm run dev        # http://localhost:4321, reloads as you edit
npm run build      # writes the finished site to dist/
```

## Where things live

| What | Where |
|---|---|
| Blog posts | `src/content/posts/<url>.md`. The file name is the post's URL. |
| Paper notes | `src/content/notes/<name>.md`, served at `/talks/<name>/` |
| Work, Projects, Resume | `src/pages/work.md`, `projects.md`, `resume.md` |
| Home page | `src/pages/index.astro` |
| Name, links, menu | `src/lib/site.ts` |
| Images and files | `public/` (for example `public/assets/images/...` is served at `/assets/images/...`) |
| Colours and fonts | `src/styles/global.css` |

## Writing a new post

Create `src/content/posts/my-new-post.md`:

```markdown
---
title: "My new post"
date: 2027-01-15
description: "One or two sentences for the post list and link previews."
image: "/assets/images/my-new-post/banner.png"   # optional, used for link previews
tags:
  - LLM
---

The post, in Markdown.
```

It will appear at `/my-new-post/`, on the Writing page, in the RSS feed and in the sitemap.

## Deploying

Pushing to `main` runs `.github/workflows/deploy.yml`, which builds the site and publishes it. In the repository's **Settings → Pages**, the source must be **GitHub Actions**.
