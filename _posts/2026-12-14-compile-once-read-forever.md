---
title: "Compile Once, Read Forever: Teaching a System to Pull Data From Websites It Has Never Seen"
date: 2026-12-14 14:01:00 +0530
excerpt: |
  <img src="/assets/images/machines_that_read_the_web/01/banner.png" alt="Machines That Read the Web, part 1 of 7: Compile Once, Read Forever: Teaching a System to Pull Data From Websites It Has Never Seen. A track of the seven parts: extraction (Learn, Chunk, Trust), self-healing (Notice, Heal, Check) and web agent (Agent), with part 1 highlighted." width="100%">

  **Part 1 of 7 · Machines That Read the Web.** For the past year, I have been building a system that reads websites it has never seen before.
header:
  og_image: "/assets/images/machines_that_read_the_web/01/banner.png"
tags:
  - Web Scraping
  - LLM
  - Artificial Intelligence
  - Data Engineering
  - Python
---

<img src="/assets/images/machines_that_read_the_web/01/banner.png" alt="Machines That Read the Web, part 1 of 7: Compile Once, Read Forever: Teaching a System to Pull Data From Websites It Has Never Seen. A track of the seven parts: extraction (Learn, Chunk, Trust), self-healing (Notice, Heal, Check) and web agent (Agent), with part 1 highlighted." width="100%">

*Part 1 of 7 in "Machines That Read the Web"*

---

For the past year, I have been building a system that reads websites it has never seen before.

You give it a website and a list of fields you want: a job's title and location, a book's author, a basketball player's height, a product's price. The system learns how to read that site on its own. It checks what it learned on pages it did not learn from. After that, it reads thousands of pages without asking a language model anything.

This is a 7-part series about how it works, how well it scores, and where it still fails. Three parts are about learning to extract. Three are about staying correct when websites change. The last one is about pointing the same system at *any* website.

In this post, I will cover:

- Why reading websites is harder than it looks
- The two common ways to do it, and why both hurt
- The idea behind my system: use the model as a compiler
- What I believe matters more than a bigger model
- What "learning a site" looks like
- Why "where" comes before "what"
- How I measured it, and the results on the SWDE benchmark
- What surprised me, and the limitations

## Why is reading a website hard?

Let's say Ravi runs a price tracker. Every night, his script visits a few thousand product pages and writes down the price.

One week, the site moves its "Similar products" strip higher up the page. Ravi's script was written to pick the first price it finds. Now the first price on the page belongs to a different product.

The script does not crash. It does not show an error. Ravi's dashboard looks perfectly fine. The numbers in it are just wrong.

This is the problem my system tries to solve: getting the right value from a page, and staying right when the page changes.

## What are the two common ways to do it?

**1. Write the rules by hand.**

Someone opens the page, inspects the HTML, and writes a selector for every field. Ex: "the price is the text inside this element, under that element".

- It is fast and costs nothing per page.
- But someone has to write rules for every site, often for every layout on that site.
- The rules break the day the site changes. Worse, they rarely break loudly. They keep returning *something*, like Ravi's script.

**2. Ask a model on every page.**

Send each page to a large language model with the question "What is the price?".

- There are no rules to write, and none to break.
- But every page now costs a model call. For a hundred pages, that is nothing. For a few million pages a day, it is a real budget line, and a real wait.
- A model reading each page fresh can answer differently on two near-identical pages. One page gives "₹799", the next gives "799.00", and once in a while you get the price of the product in the carousel.

![Three ways to read a website. Hand-written rules are cheap to run but must be written per site and break silently. A model on every page needs no rules, but costs a call per page and can vary. Learning once and running rules pays the model cost once per site, runs with no model, and checks rules before use.](/assets/images/machines_that_read_the_web/01/three_ways.png)

## What is the third way?

I use the model as a **compiler**, not as an interpreter.

A compiler does the hard thinking once, and the program it produces runs fast after that. An interpreter does the thinking again every single time.

In my system, the language model works only while the system is *learning* a site. What it produces is not an answer. It is a **rule**: an ordinary selector that you can read, and that a plain program can run. Once the rules are learned and checked, reading a page needs no model at all.

I will use a few pieces of pseudocode in this post. They are simplified to show the idea, not my actual code. Here is the difference in a few lines:

```python
# Interpreter: the model reads every page
for page in all_pages:
    price = ask_model(page, "What is the price?")    # one model call per page
    save(price)

# Compiler: the model writes the reader, once
rules = learn_rules(example_pages, fields=["price"])  # model calls happen here, once per layout
for page in all_pages:
    price = run_rule(rules["price"], page)            # plain code, no model call
    save(price)
```

![Line chart of model calls needed to read one site against the number of pages read. Calling a model on every page rises in a straight line. Learning once stays flat at about 23 calls. The lines cross at 23 pages.](/assets/images/machines_that_read_the_web/01/calls_vs_pages.png)

Across the 20 benchmark sites in the results below, learning took between 13 and 62 model calls per site, about 23 on average. After that, every page of the site was read with zero model calls. Compared with one model call per page, learning pays for itself, in number of calls, by about the 23rd page. Every page after that is free.

There is a second benefit, and for me it matters even more than cost: **a rule does the same thing on every page.** If it is right on one page with a given layout, it is right on the next one too. And when it is wrong, you can open it, see exactly why, and fix it.

In short: the model's job is not to read the pages. Its job is to write the reader.

## What do I believe?

There is a popular answer to all of this: build a better model. Train a bigger one, fine-tune one on web pages, or use reinforcement learning so that a model learns to extract by trial and error. There is good research in this direction, and I cite some of it below.

But I don't believe that is the way to the solution. A better model makes the reader better. It does not change what kind of reader it is. When it gets a price wrong, you still can't see where on the page it looked. You can't fix that one mistake without training again. And you can't watch it go wrong before your users do.

What I believe matters more is a system that gives you three things:

- **Control.** You decide which fields to read, which rules are trusted, and which fixes go live. Nothing changes just because a model answered differently today.
- **Visibility.** For every value, you can see what was read and where exactly on the page it came from: which chunk, which element, which rule.
- **Observability.** You can watch the system while it runs: which rules are healthy, which broke, which were refused, and why.

Ex: In my system, a value never travels alone. It always carries where it came from:

```python
{
    "field":  "price",
    "value":  "₹799",
    "page":   "kurta-1043.html",
    "chunk":  "item details",              # which part of the page
    "rule":   "div.pdp-price > strong",    # which rule read it
    "status": "trusted",                   # trusted, draft or lost (Part 3)
}
```

A model's answer gives you only the value.

A model is still useful. In my system, it helps write the rules. But it sits inside a system that you can see and steer. It is not the system.

One more idea grows out of this. If the system knows where every value lives on a page, it does not have to read the whole page. It can go straight to the part that matters and read only what you asked for. That is **targeted extraction**, and the chunking in Part 2 is what makes it possible.

I will come back to these three things, control, visibility and observability, in every part of this series.

## What does "learning a site" look like?

![The seven steps of learning a site: look at the pages, find the templates, break pages into chunks, find where each field lives, write a rule, test it on unseen pages, then trust it or hold it back as a draft. A model helps during learning. Running the trusted rules needs no model.](/assets/images/machines_that_read_the_web/01/learning_a_site.png)

I will not go into how each step is built in this series. But here is what the system does with a new website:

1. **Look before touching anything.** Is this real HTML, or an error page dressed up as one? Is the content in the page, or loaded later by JavaScript? Does the site already publish some of its data in a machine-readable form?
2. **Find the templates.** A site with 50,000 pages usually has only a handful of layouts: product pages, listing pages, and a few variants of each. Rules are learned per layout, from a few example pages.
3. **Break each page into chunks.** A page is made of a header, menus, a main content area, side panels, recommendations and a footer. The system splits each page into chunks like these. Then it works out which chunks play the same role on different pages of the site.
4. **Decide where a field lives before deciding what it is.** For each field, the system first finds the chunk that owns it. Only then does it look for the value inside that chunk.
5. **Write a rule.** Candidate rules are proposed for each field and run on the example pages.
6. **Test on pages it never learned from.** A rule that works on its example pages has proven nothing yet. Each rule is run on fresh pages with the same layout and checked there.
7. **Trust it or hold it back.** Rules that pass are trusted and used. Rules that don't pass stay as drafts. A person can still see a draft, but the system never uses it to produce data on its own.

The same seven steps, as pseudocode:

```python
def learn_site(pages, fields):
    pages = keep_real_html(pages)                        # step 1: look before touching
    for layout in group_by_template(pages):              # step 2: a few layouts per site
        examples, unseen = hold_some_pages_back(layout.pages)
        chunks = break_into_chunks(examples)             # step 3: header, menus, item, footer...
        for field in fields:
            owner = find_owning_chunk(field, chunks)     # step 4: where, before what
            rule = write_rule(field, owner, examples)    # step 5: a model helps here
            if rule.works_on(unseen):                    # step 6: test on pages it never saw
                trust(rule)                              # step 7: used to produce data
            else:
                keep_as_draft(rule, reasons=rule.failures)  # visible, but never used alone
```

Parts 2 and 3 open up steps 3 to 7.

## Why does "where" come before "what"?

Look at this simplified product page, of the kind you see on fashion sites like Myntra or Meesho.

![A synthetic fashion product page. The main block shows a selling price of ₹799 and a struck-through original price of ₹1,599. Below it, a "Similar products" strip shows four more prices: ₹649, ₹899, ₹1,099 and ₹749. Only ₹799 answers "what is this product's price?"](/assets/images/machines_that_read_the_web/01/where_before_what.png)

Ask "What is the price on this page?" and there are six possible answers. There is the selling price and the struck-through original price. Then there are four more prices in the "Similar products" strip. Nothing in the text "₹649" says it belongs to a different product. Only its *place on the page* says that.

This is where both of the old ways fail quietly:

- A hand-written selector that takes "the first price on the page" is correct until a redesign moves the carousel up.
- A model asked on every page usually gets it right, until it reaches a page where the carousel stands out more than the main block.

So my system answers a different question first: *which part of this page is about this item?* Once it has the right chunk, "find the price" becomes an easy question.

In pseudocode, the difference is one line:

```python
# What first: Ravi's script
price = page.find_first(looks_like_price)        # ₹649 once the carousel moves up

# Where before what
item_chunk = page.chunk_about_this_item()        # skip menus, carousels, footer
price = item_chunk.find(looks_like_price)        # ₹799, wherever the carousel goes
```

**Many of the worst extraction errors are not misreadings. They are the right kind of value, taken from the wrong part of the page.**

Part 2 explains how I break a page into chunks and decide which chunk owns a value.

## What data did I use?

To keep the results checkable, every number in this series comes from **SWDE** (Structured Web Data Extraction), a public benchmark released in 2011.

Few key points about SWDE:

- About 124,000 pages from 80 websites.
- 8 domains: cars, books, cameras, jobs, movies, NBA players, restaurants and universities.
- Each page comes with human-labelled values for a few fields of its domain. Ex: a book's title, author and publisher, or a job's title, company, location and posting date.

That spread matters. SWDE is not an e-commerce benchmark. A university page and an NBA player page have almost nothing in common, except that both sites build their pages from templates. That is the only thing my system assumes about a site.

For this post, I used 20 SWDE sites covering all 8 domains. For each site, the system learned its rules from a few pages and was then scored on pages it had not learned from: 1,960 pages in all.

## How did I score it?

I use three numbers. Each is computed per field, then averaged over sites, so every site counts the same:

- **Precision:** of the values I returned, the share that were right.
- **Coverage:** of the pages that have the field, the share where I returned the right value.
- **Wrong rate:** of the pages that have the field, the share where I returned a wrong value.

Differences in spacing, letter case, number formatting and date formats don't count as errors.

For one field on one site, it works like this:

```python
right = wrong = missed = 0
for page in test_pages_that_have_the_field:
    value = run_rule(rule, page)
    if value is None:
        missed += 1                                # an honest gap
    elif same_after_normalising(value, page.true_value):
        right += 1                                 # "₹ 799" and "₹799" both count
    else:
        wrong += 1                                 # the failure that matters

precision  = right / (right + wrong)               # of what I returned, how much was right
coverage   = right / (right + wrong + missed)      # of the pages with the field
wrong_rate = wrong / (right + wrong + missed)
```

Then each number is averaged over fields, and over sites.

One design choice drives everything else: **returning nothing is allowed, returning something wrong is the failure.** A missing price shows up in a report. A wrong price gets used.

## Results

I scored the system twice. First with only the rules it trusted ("trusted rules"), then with its drafts added back in ("with drafts").

![Bar chart comparing trusted rules with trusted rules plus drafts on 20 SWDE sites. Precision is 95.6% versus 90.7%, coverage 62.5% versus 75.4%, wrong rate 3.3% versus 7.9%.](/assets/images/machines_that_read_the_web/01/trusted_vs_drafts.png)

- **Trusted rules only:** 95.6% precision, 62.5% coverage and a 3.3% wrong rate.
- **With drafts added:** coverage rises to 75.4%, but precision falls to 90.7% and the wrong rate more than doubles, to 7.9%.

The drafts are not junk. Many of them are right. But the system held them back for a reason, and on average the reason was a good one.

![Horizontal bar chart of precision and coverage with trusted rules, by SWDE domain. Precision is 100% for cameras, jobs and restaurants, 99.9% for books, 97.3% for NBA players, 94.5% for movies, 88.9% for cars and 83.3% for universities. Coverage ranges from 33.3% for cameras to 82.2% for universities.](/assets/images/machines_that_read_the_web/01/by_domain.png)

By domain, I found that precision with trusted rules is 100% for cameras, jobs and restaurants, and above 94% for books, movies and NBA players. Coverage varies much more, from 33% for cameras to 82% for universities.

## What surprised me?

**1. The best decision was a refusal.**

On one camera site, the system trusted none of its rules, so it returned no values at all. That pulls down the camera domain's coverage, and it looks bad in a chart. But if its drafts had been used, only 62% of the returned values would have been right, and the wrong rate would have been 37.8%. More than one value in three would have been wrong. Leaving that site blank was the correct call.

**2. Some trusted rules were still wrong.**

On two sites, one for cars and one for universities, precision was 66.7%. In both, a rule passed every check during learning and still returned wrong values on the test pages. Checks lower the risk. They don't remove it. That is a big part of why Parts 4 to 6 exist.

**3. Coverage, not precision, is the open problem.**

When the system is unsure, it says so. That keeps precision high but leaves gaps. Many of the gaps are drafts that are actually right but could not prove it. The biggest gain still available is turning correct drafts into trusted rules, safely.

## Limitations

- **These are not unseen sites.** I used these 20 SWDE sites while building the system. The scored pages were held out, but the sites themselves were not. This post has no numbers on sites kept away from development entirely.
- **SWDE is old.** Its pages are from around 2011 and are simple, server-rendered HTML. Many modern sites load their content with JavaScript. My system does not render pages, so something else has to fetch the rendered HTML first.
- **Templates are required.** The system learns rules for a layout. A one-off page with no sibling pages gives it nothing to learn from.
- **20 sites is a small sample.** A single site can move these averages by a few points, as the camera site shows.

## What's next in the series?

1. **Compile once, read forever** (this post): why the model writes the reader instead of being the reader.
2. **Where does this value live?** Breaking a page into chunks before reading it.
3. **A rule that works once isn't a rule:** testing, trusting and refusing.
4. **Websites change:** noticing when a rule has quietly broken.
5. **Finding it again:** how rules heal themselves after a redesign.
6. **Measuring healing honestly,** and keeping a person in the loop.
7. **From extractor to web agent:** using the same control, visibility and targeted extraction to understand any website.

Next: [Part 2: Where Does This Value Live? Breaking a Page Into Chunks Before Reading It](/where-does-this-value-live/)

## References

- Qiang Hao, Rui Cai, Yanwei Pang and Lei Zhang. "From One Tree to a Forest: a Unified Solution for Structured Web Data Extraction". SIGIR 2011. (The SWDE benchmark.)
- Jagadeesh Chundru. "Agentic Compilation: Mitigating the LLM Rerun Crisis for Minimized-Inference-Cost Web Automation". arXiv:2604.09718, 2026. (The same compile-once idea for web agents: one model call produces a plan, and a runtime replays it without the model.)
- Wenhao Huang et al. "AutoScraper: A Progressive Understanding Web Agent for Web Scraper Generation". arXiv:2404.12753, 2024. (An LLM agent that writes reusable scrapers instead of reading every page.)
- Yu Li and Bryce Wang. "XPath Agent: An Efficient XPath Programming Agent Based on LLM for Web Crawler". arXiv:2502.15688, 2024. (Argues that per-page LLM inference is the wrong unit of work; generates XPaths and evaluates on SWDE.)
- Jing Huang and Jie Song. "Automatic XPath generation agents for vertical websites by LLMs". Journal of King Saud University Computer and Information Sciences 37:74, 2025. (LLM agents that turn a few seed pages into reusable XPaths.)
- Shicheng Liu et al. "SCRIBES: Web-Scale Script-Based Semi-Structured Data Extraction with Reinforcement Learning". arXiv:2510.01832, 2025. (One extraction script per group of similar pages instead of a model call per page.)
- Bill Yuchen Lin et al. "FreeDOM: A Transferable Neural Architecture for Structured Information Extraction on Web Documents". KDD 2020. (A trained neural model for SWDE-style extraction: the "learn a model" alternative to writing rules.)
- Yichao Zhou et al. "Simplified DOM Trees for Transferable Attribute Extraction from the Web". The Web Conference (WWW) 2021. (SimpDOM: another neural approach evaluated on SWDE.)

Thank you for being here.

Comment down your views. If you find any mistakes, I will update the blog. Do follow and share.

---

**Machines That Read the Web, the full series:**

1. **Compile Once, Read Forever: Teaching a System to Pull Data From Websites It Has Never Seen** (you are here)
2. [Where Does This Value Live? Breaking a Web Page Into Chunks Before Reading It](/where-does-this-value-live/)
3. [A Rule That Works Once Isn't a Rule: Testing, Trusting and Refusing](/a-rule-that-works-once/)
4. [Websites Change: Noticing When a Rule Has Quietly Broken](/websites-change/)
5. [Finding It Again: How Rules Heal Themselves After a Redesign](/finding-it-again/)
6. [Trust, but Check: Measuring Healing Honestly, and Keeping a Person in the Loop](/measuring-healing-honestly/)
7. [From Extractor to Web Agent: Understanding Any Website](/from-extractor-to-web-agent/)
