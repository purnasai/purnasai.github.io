---
title: "Where Does This Value Live? Breaking a Web Page Into Chunks Before Reading It"
date: 2026-12-14 14:02:00 +0530
excerpt: |
  <img src="/assets/images/machines_that_read_the_web/02/banner.png" alt="Machines That Read the Web, part 2 of 7: Where Does This Value Live? Breaking a Web Page Into Chunks Before Reading It. A track of the seven parts: extraction (Learn, Chunk, Trust), self-healing (Notice, Heal, Check) and web agent (Agent), with part 2 highlighted." width="100%">

  **Part 2 of 7 · Machines That Read the Web.** In this post, I am going to explore how my system decides *where* on a page to look before it decides *what* to extract.
header:
  og_image: "/assets/images/machines_that_read_the_web/02/banner.png"
tags:
  - Web Scraping
  - Data Extraction
  - Machine Learning
  - LLM
  - Python
---

<img src="/assets/images/machines_that_read_the_web/02/banner.png" alt="Machines That Read the Web, part 2 of 7: Where Does This Value Live? Breaking a Web Page Into Chunks Before Reading It. A track of the seven parts: extraction (Learn, Chunk, Trust), self-healing (Notice, Heal, Check) and web agent (Agent), with part 2 highlighted." width="100%">

*Part 2 of 7 in "Machines That Read the Web"*

---

In this post, I am going to explore how my system decides *where* on a page to look before it decides *what* to extract.

If you haven't read it yet, I suggest you read [Part 1: Compile Once, Read Forever](/compile-once-read-forever/) first. In short: a language model helps my system *learn* rules for a website once, and then plain rules read every page with no model calls. Part 1 also made one claim that this post has to back up: **before the system decides what a value is, it decides where on the page to look.**

In this post, I will cover:

- Why a web page is a collage, not a document
- Why the HTML alone does not tell you which part is which
- The three questions my system answers about every page
- How much smaller the search gets
- A controlled comparison: does it actually help?
- Why knowing "where" matters beyond accuracy
- What surprised me, and the limitations

## Why is "where" a problem at all?

Let's say Priya is looking at a job listing on a job site. She wants to know which company is hiring.

Now count how many times a company name appears on that page:

- In the job title area: "Senior Data Engineer, Acme Analytics".
- In the "About the company" box.
- In a "Similar jobs" strip, where another Acme job is listed.
- In the footer, under "Featured employers".

Priya finds the right one in a second. To a program reading the HTML, all four are just text inside tags.

## A page is a collage, not a document

You see a web page as one thing. It is really a collage of parts, and each part does its own job:

- a **header** with the logo, search box and account links
- **navigation** menus
- the **main content**: the job, the book, the player, the product
- **related items**: "similar jobs", "customers also bought", "other players from this team"
- **ads** and promotions
- a **footer** with links, legal text and contact details

![A synthetic job listing page split into chunks: header, navigation, job details, about the company, similar jobs, an ad and a footer. The company name appears in four of them.](/assets/images/machines_that_read_the_web/02/chunks_on_a_page.png)

Your eyes split a page into these parts without any effort, using position, size, borders and white space. The HTML does not do it for you. Here is a simplified piece of HTML, the kind you find on real sites:

```html
<div class="col-8">
  <div class="card">
    <h1 class="title">Senior Data Engineer</h1>
    <a class="name" href="/company/acme">Acme Analytics</a>
  </div>
</div>
<div class="col-4">
  <div class="card">
    <h3 class="title">Data Engineer II</h3>
    <a class="name" href="/company/northwind">Northwind Labs</a>
  </div>
</div>
```

Both blocks use the same classes: `card`, `title`, `name`. One is the job you are reading about. The other is a recommendation in a side column. Nothing in the tags says which is which. **The only thing that tells them apart is where they sit on the page, and what the parts around them are for.**

A selector like "the first link with class `name`" happens to work here. It stops working the day a redesign puts the side column first in the HTML.

## What does my system ask about every page?

To turn "where" into something a program can use, my system answers three questions about every page layout it learns. I will not go into how each answer is computed. That part stays private. But the questions themselves are worth understanding, because they apply to any extraction system.

**1. What are the chunks on this page?**

The system breaks each page into chunks: pieces that each do one job, like the parts in the list above. A chunk can be big (the whole main content area) or small (a single box of details).

On the SWDE sites in this series, I found that a typical page layout had **about 58 kinds of chunk**, ranging from 11 to 123. That is a lot more structure than "header, body, footer".

**2. Which chunks are the same across pages?**

One page alone is ambiguous. But a site has thousands of pages built from the same template.

Ex: the "Similar jobs" strip on one listing and the one on the next listing hold completely different jobs. But they are the same *kind* of chunk, in the same place in the template.

So the system matches chunks across several pages of a site. Comparing pages shows structure that you cannot see on any single page.

![Two synthetic job listing pages from the same site, side by side. Their job details chunks hold different jobs, and their similar jobs chunks hold different recommendations, but lines connect the matching chunks: same role, different content.](/assets/images/machines_that_read_the_web/02/matching_across_pages.png)

**3. What is each chunk for?**

Once chunks are matched across pages, the system names what each one is for: navigation, header, main details, related items, ads, footer and so on. Here is what that looked like across the SWDE layouts:

![Bar chart of the kinds of chunk on 20 SWDE sites, 1,158 chunk kinds in total. Other: 356. Navigation: 165. Item details: 143. Header: 124. Footer: 88. Unclear: 82. Related items: 67. Ads: 40. Title: 36. Main content: 31. Media: 26.](/assets/images/machines_that_read_the_web/02/chunk_roles.png)

Few key points from this chart:

- Navigation, headers, footers, ads and related items together make up 484 of the 1,158 chunk kinds, about 42%. These are the parts of a page you *don't* want to extract from.
- Chunks named as the item's details, its title or the main content add up to only 210, about 18%.
- The largest group is "other": real parts of the page that don't fit a neat name. That is an honest picture of how messy page layouts are.

Like in Part 1, the pseudocode in this post is simplified to show the idea, not my actual code. Here are the three questions together:

```python
def map_layout(example_pages):
    # 1. What are the chunks on each page?
    chunks_per_page = [break_into_chunks(page) for page in example_pages]

    # 2. Which chunks are the same across pages?
    chunk_kinds = match_across_pages(chunks_per_page)   # same role, different content

    # 3. What is each chunk for?
    for kind in chunk_kinds:
        kind.role = name_the_role(kind)   # navigation, item details, related items, footer...
    return chunk_kinds
```

## How much smaller does the search get?

This is why "where" matters so much. On the SWDE pages, the chunk that owns a field held, at the median, **1.4% of the page's text**. That is about 52 tokens, out of roughly 4,100 tokens for the whole page.

![Two squares drawn to scale. The large square is the whole page, about 4,100 tokens. The tiny square inside it is the chunk that owns a field, about 52 tokens, 1.4% of the page.](/assets/images/machines_that_read_the_web/02/haystack.png)

Think of it like finding a needle in a haystack:

- Searching the whole page means looking for one value among everything else on it, including every price in a carousel and every company name in a footer.
- Searching the owning chunk means looking at about one-seventieth of the page, and that small part is *about* the item.

That changes every step that follows. A rule learned inside the right chunk only has to tell apart the few values in that chunk. It doesn't need to know that the right price is "the first one, unless there's a banner, unless it's on sale". And when the model helps during learning, it sees a small, relevant piece of the page instead of thousands of tokens of menus.

**Most of a page is somebody else's content. Find the part that is yours first.**

## Does it actually help?

To check, I ran the system twice on the same 19 SWDE sites, with everything else kept the same. The two runs differed in only one step:

- **First match:** take the first chunk on the page that contains a plausible value for the field.
- **Region first:** consider every chunk that could own the field. When they offer different values, decide which chunk is about *this* page's item before writing the rule.

```python
# First match
owner = first(chunk for chunk in page_chunks if has_plausible_value(chunk, field))

# Region first
candidates = [chunk for chunk in page_chunks if has_plausible_value(chunk, field)]
if values_disagree(candidates, field):
    owner = choose_chunk_about_this_item(candidates)   # not the "Similar jobs" strip
else:
    owner = candidates[0]
rule = write_rule(field, owner)
```

This comparison used an earlier version of the system than the one scored in Part 1, so all its numbers are lower. What matters here is the difference between the two runs.

![Bar chart comparing first match with region first on 19 SWDE sites, drafts included. Precision 89.2% versus 91.1%. Coverage 68.5% versus 72.4%. Wrong rate 8.0% versus 6.6%.](/assets/images/machines_that_read_the_web/02/first_match_vs_region_first.png)

I found that, with drafts included, region first:

- raised coverage from 68.5% to 72.4%,
- raised precision from 89.2% to 91.1%,
- and cut the wrong rate from 8.0% to 6.6%.

With trusted rules only, coverage rose from 36.1% to 39.3% and precision from 93.3% to 94.2%. The wrong rate stayed the same, at 2.8%.

The averages hide the more interesting part, which is the individual fields that changed:

- **Three fields went from nothing to perfect.** A book title on one site, a restaurant name on another and a camera price on a third had all been lost: first match could not produce a rule. With region first, all three became trusted rules that were right on every test page that had the field.
- **One field went from wrong to silent.** On one camera site, first match produced a draft "model" rule that was wrong on all 82 test pages that had the field. With region first, the system found no chunk it could trust for that field and returned nothing. Coverage didn't change, but 82 wrong values became 82 honest gaps.
- **Choosing really happened.** Across all 20 sites, in 28 cases two different chunks offered different values for the same field. The system kept the first chunk 18 times and switched to another one 10 times.

There is one more example that I can't count in the averages. I developed this step on a car site from SWDE, so it is left out of the comparison above. On that site, first match took the car's model name from the wrong chunk on all 100 test pages. Region first got it right on all 100.

## Why does "where" matter to me beyond accuracy?

The numbers above are about getting more values right. But there is a bigger reason I care about "where".

When a model reads a whole page and answers "Acme Analytics", you get a value. You don't get where it came from. Was it the job header, the "About the company" box, or the "Similar jobs" strip? You can't tell. So you can't check it, you can't fix it, and you can't notice when it changes.

My system answers with both: the value, and its place on the page.

Ex: company = "Acme Analytics", read from the item details chunk, by this rule.

That gives me three things I care about:

- **Visibility:** every value can be traced to a named chunk and an element on the page. A person can look at it and say "yes, that is the right place", or "no, that is the similar-jobs strip".
- **Control:** if a field comes from the wrong chunk, you change where it looks. You don't retrain anything.
- **Targeted extraction:** once the chunks have names, you don't have to read the whole page. If you only want the item's details, the system can go straight to that chunk and skip the menus, ads, related items and footer. That is about 1.4% of the page instead of all of it.

I think this last point matters beyond extracting fields. A system that knows which part of a page is which can be pointed at exactly the part you care about, on a site it has never seen. Part 7 comes back to this.

## What surprised me?

**1. "Where" depends on what you mean.**

One field got clearly worse: a basketball player's team, on one site, fell from 91 correct pages to 19.

When I looked into it, the system was not confused about the page. My field definition said "team" meant every team the player had played for. The benchmark's labels contain only the current team. Region first followed my definition and picked the chunk with the career history.

**A field's definition decides which chunk owns it.** Vague definitions produce confident wrong answers.

**2. Some values don't have a home of their own.**

Across the 20 sites, 26 of 94 field-and-layout pairs could not be tied to a chunk the system had named. For 24 of them, it found the value with a wider search. 2 it never found. A common reason looks like this:

```html
<div class="info">Company: Acme Analytics<br>Location: Pune</div>
```

The value "Acme Analytics" is not wrapped in its own element. It is loose text that follows a label inside a shared parent. Chunks are built from elements, so text like this needs extra handling. One early version of my system returned the label `Company:` instead of the value.

**3. Boilerplate is the majority.**

I expected menus and footers to be a noticeable share of each page. I did not expect them to outnumber the item's own kinds of chunk by more than two to one.

## Limitations

- **HTML only.** My system works from the HTML structure and never renders the page. It does not see colours, sizes or positions on screen, which are exactly the cues people use. Pages where those cues are the only signal are harder for it.
- **Few sites, and familiar ones.** The comparison covers 19 sites that I also used while building the system. Gains of a few points on 19 sites are real, but they are small enough that a handful of fields can move them.
- **Templates are assumed.** Matching chunks across pages only works when pages share a layout. A one-off page has nothing to compare against.

## What's next?

Finding the right chunk gives the system a good place to look. It does not give it a rule it can trust. A rule that is right on the few pages it learned from can still be wrong on the next one. Part 1 showed a camera site where using the rules would have meant one wrong value in three.

Part 3 is about the step between "found it" and "trust it": testing rules on pages they have never seen, deciding which ones to trust, and why refusing is often the best answer.

Next: [Part 3: A Rule That Works Once Isn't a Rule](/a-rule-that-works-once/)

## References

- Qiang Hao, Rui Cai, Yanwei Pang and Lei Zhang. "From One Tree to a Forest: a Unified Solution for Structured Web Data Extraction". SIGIR 2011. (The SWDE benchmark.)
- Thijs Vogels, Octavian-Eugen Ganea and Carsten Eickhoff. "Web2Text: Deep Structured Boilerplate Removal". arXiv:1801.02607, 2018. (Separating a page's main content from its boilerplate, using only the DOM and text.)
- Andrey Kravchenko. "Large-scale holistic approach to Web block classification: assembling the jigsaws of a Web page puzzle". World Wide Web 22, 2019. (Classifying page blocks such as headers, menus and adverts.)
- Johannes Kiesel et al. "Web Page Segmentation Revisited: Evaluation Framework and Dataset". CIKM 2020. (Webis-WebSeg-20: how to evaluate page segmentation; people agree on what belongs together and disagree mostly on how fine to split.)
- Mohammad Bajammal and Ali Mesbah. "Page Segmentation using Visual Adjacency Analysis". arXiv:2112.11975, 2021. (Segmenting a page from what is visually next to what: the visual cues my system does not use.)
- Jason Carpenter, Faaiq Bilal, Eman Ramadan and Zhi-Li Zhang. "Examining DOM Coordinate Effectiveness For Page Segmentation". arXiv:2601.09543, 2026. (How much element coordinates help page segmentation.)
- Donguk Kwon et al. "Region4Web: Rethinking Observation Space Granularity for Web Agents". arXiv:2605.07134, 2026. (Web agents that see the page as regions with a purpose, instead of individual elements.)
- Anubhav Shrimal, Aryan Jain, Soumyajit Chowdhury and Promod Yenigalla. "PARSE: LLM Driven Schema Optimization for Reliable Entity Extraction". arXiv:2510.08623, 2025. (How the definition of a field changes what gets extracted.)

Thank you for being here.

Comment down your views. If you find any mistakes, I will update the blog. Do follow and share.

---

**Machines That Read the Web, the full series:**

1. [Compile Once, Read Forever: Teaching a System to Pull Data From Websites It Has Never Seen](/compile-once-read-forever/)
2. **Where Does This Value Live? Breaking a Web Page Into Chunks Before Reading It** (you are here)
3. [A Rule That Works Once Isn't a Rule: Testing, Trusting and Refusing](/a-rule-that-works-once/)
4. [Websites Change: Noticing When a Rule Has Quietly Broken](/websites-change/)
5. [Finding It Again: How Rules Heal Themselves After a Redesign](/finding-it-again/)
6. [Trust, but Check: Measuring Healing Honestly, and Keeping a Person in the Loop](/measuring-healing-honestly/)
7. [From Extractor to Web Agent: Understanding Any Website](/from-extractor-to-web-agent/)
