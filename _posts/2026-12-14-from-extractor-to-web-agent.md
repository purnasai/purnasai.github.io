---
title: "From Extractor to Web Agent: Understanding Any Website"
date: 2026-12-14 14:07:00 +0530
excerpt: |
  <img src="/assets/images/machines_that_read_the_web/07/banner.png" alt="Machines That Read the Web, part 7 of 7: From Extractor to Web Agent: Understanding Any Website. A track of the seven parts: extraction (Learn, Chunk, Trust), self-healing (Notice, Heal, Check) and web agent (Agent), with part 7 highlighted." width="100%">

  **Part 7 of 7 · Machines That Read the Web.** In this post, I am going to explore where all of this leads: from a system that reads a few fields from pages that look alike, to an agent that understands any website it lands on.
header:
  og_image: "/assets/images/machines_that_read_the_web/07/banner.png"
tags:
  - AI Agents
  - LLM
  - Generative AI
  - Artificial Intelligence
  - Web Scraping
---

<img src="/assets/images/machines_that_read_the_web/07/banner.png" alt="Machines That Read the Web, part 7 of 7: From Extractor to Web Agent: Understanding Any Website. A track of the seven parts: extraction (Learn, Chunk, Trust), self-healing (Notice, Heal, Check) and web agent (Agent), with part 7 highlighted." width="100%">

*Part 7 of 7 in "Machines That Read the Web"*

---

In this post, I am going to explore where all of this leads: from a system that reads a few fields from pages that look alike, to an agent that understands any website it lands on.

If you haven't read them yet, I suggest you read Parts 1 to 6 first ([Part 1](/compile-once-read-forever/), [Part 2](/where-does-this-value-live/), [Part 3](/a-rule-that-works-once/), [Part 4](/websites-change/), [Part 5](/finding-it-again/), [Part 6](/measuring-healing-honestly/)). In short: my system learns rules for a website once, decides where on the page each value lives, trusts only the rules that pass its checks, notices when a redesign breaks them, finds the field again, and lets a person approve every fix.

This post is different from the others. Parts 1 to 6 reported measurements on SWDE. This one is about direction: what I believe, what I have started building, and what I don't know yet. I will be clear about which is which.

In this post, I will cover:

- What an agent needs to understand about a page
- How most web agents work today, and what that costs
- Why I don't think a bigger model, or more reinforcement learning, is the answer
- What carries over from the extractor
- Targeted extraction: reading only the part that answers
- Acting on a page, safely
- Compile once, for agents too
- What I have built, what I haven't, and the open questions

## What does an agent need to understand about a page?

Let's say Ananya asks an assistant: "Is this kurta available in size L, and how many days do I have to return it?"

To answer, the assistant has to open the product page and work out a few things. Not just read text, but understand the page:

![A synthetic product page with its parts outlined: navigation, this item, delivery and returns, other products, and footer. Beside it, five questions. What is this page? A product page. Which part is which? This item, delivery and returns, other products, navigation, footer. Where does each value come from? ₹799 is from this item, ₹649 is from other products. What can be done here? Picking a size is safe to try; adding to bag needs a person. What changes when you do it? Picking L changes the stock line, which is evidence that the size controls it.](/assets/images/machines_that_read_the_web/07/page_as_a_world.png)

1. **What is this page?** A product page, one of a few layouts this site uses.
2. **Which part is which?** This item, its delivery and returns, other products, the menus and the footer.
3. **Where does each value come from?** ₹799 comes from this item. ₹649 comes from a similar product. Only one of them is the answer.
4. **What can be done here?** Picking a size is harmless. Adding to the bag is not.
5. **What changes when you do it?** Pick L, and the stock line changes to "Only 2 left". So the size controls the stock.

Questions 2 and 3 are exactly what Parts 1 to 6 were about. Questions 4 and 5 are new: an agent doesn't only read, it acts.

## How do most web agents work today?

Most web agents today work like the second approach in Part 1: a model reads the page on every step.

The agent takes a screenshot or the page's HTML, sends it to a large model, and asks "what should I do next?". The model picks an action, the agent does it, and the loop repeats. WebVoyager, in the references, is a well-known example of this design.

It works surprisingly well. But it has the same costs I described for extraction, made bigger:

- **It reads everything, every step.** A real page's HTML can run from about 10,000 to 100,000 tokens, as the Prune4Web authors point out. Most of that is menus, ads and other products.
- **It shows you very little.** You get an action, like "click this button". You don't get a map of the page, or a record of why that button.
- **It starts fresh every time.** Visit the same kind of page a thousand times, and the model works it out a thousand times. That is the "rerun" problem the Agentic Compilation paper describes.

## Why not a bigger model?

The popular answer to these costs is a better model: a bigger one, one that sees screenshots better, or one trained with reinforcement learning to ground its actions more reliably on the page. There is a lot of good research in that direction.

But I don't believe that is the way to the solution. A better model makes each step better. It does not change what kind of system it is: one that reads everything, shows little, and forgets.

I think an agent needs the same three things I argued for in every part of this series:

- **Control.** You decide what the agent may do on its own and what needs a person. Picking a size is fine. Paying is not.
- **Visibility.** For every answer and every action, you can see exactly which part of the page it came from, and which element it used.
- **Observability.** You can watch every step, replay it, and see when and why it stopped working.

I am not alone in this. CI4A, in the references, makes a similar point from another angle. Instead of training agents to cope with interfaces built for people, it builds interfaces made for agents.

A model still has a job. It helps understand a layout the first time, and it helps when something new comes up. But it sits inside a system that you can see and steer.

## What carries over from the extractor?

When I started, I thought of extraction and web agents as different problems. The more I built, the more the pieces looked the same.

![A two-column figure. Built for extraction, on the left, and used by an agent, on the right. Part 1, templates: know what kind of page this is. Part 2, chunks and their roles: a map of the page, so the agent looks only in the part that answers the task. Part 3, testing and trust: trusted plans, tested on other pages first. Part 4, watching rules: watching plans and noticing when a step stops working. Part 5, healing: finding the button again, and repairing only the step that broke. Part 6, a person approves: anything that changes state waits for a person.](/assets/images/machines_that_read_the_web/07/carryover.png)

Few key points:

- **A page map is the foundation.** Chunks with roles, from Part 2, tell the agent which part of the page is which, before any model is asked anything.
- **Plans can be learned like rules.** On a layout the agent has seen before, "where is the size picker" and "where is the return policy" have the same answer on every page. That answer can be written down once, tested, and trusted, just like a rule.
- **Plans break like rules.** When a site is redesigned, a step in the plan stops working. Watching and healing, from Parts 4 and 5, apply to buttons as much as to prices.

## What is targeted extraction?

This is the idea from Part 2 that I am most excited about.

If the system knows which part of the page is which, it doesn't have to read the whole page to answer a question. It can go straight to the part whose role answers it, and read only that.

![Two page maps for the question "What is the return window for this kurta?". On the left, every chunk is read: navigation, this item, delivery and returns, other products, reviews, ads and footer. On the right, only the delivery and returns chunk is read, and the rest are skipped. On SWDE pages, the chunk that owns a field held about 1.4% of the page's text.](/assets/images/machines_that_read_the_web/07/targeted_reading.png)

Ex: For "how many days can I return it?", the answer lives in the delivery and returns part. For "is size L available?", it lives in this item's size picker. Neither needs the menus, the similar products, the reviews or the footer.

Like in the earlier parts, the pseudocode in this post is simplified to show the idea, not my actual code. Targeted extraction looks like this:

```python
def answer(question, page):
    page_map = map_page(page)                       # chunks and their roles (Part 2)
    chunk = page_map.chunk_whose_role_answers(question)
    found = read(chunk, question)
    if found is None:
        found = read(page_map.wider_area_around(chunk), question)   # widen, don't guess
    return found, chunk                             # the answer, and where it came from
```

On the SWDE pages in Part 2, the chunk that owned a field held about 1.4% of the page's text. That number is for extraction fields, not for agent tasks, so take it as a direction, not a result. But it shows how much of a page is not about the question being asked.

Targeted extraction gives you more than a smaller input:

- **Visibility:** the answer comes with its place on the page. "14-day returns, from the delivery and returns part" is something a person can check.
- **Control:** if the agent looks in the wrong part, you fix where it looks. You don't retrain anything.
- **Cost:** a model, when one is needed at all, sees a small and relevant piece of the page.

There is an honest counterpoint here, and it matters. The "Read More, Think More" paper found that strong models did better on its tasks when they were given the full HTML instead of a cut-down version: up to 17.5 points better. Cutting a page down can throw away exactly what the agent needed.

So targeted extraction has to be measured, not assumed. A follow-up paper from the same group suggests the right test: does what you kept still contain everything the task needs? That is the same question as Part 2's "does the owning chunk contain the value?". And when the answer is no, the system must be able to widen its search, as it did in Part 2 for fields that had no chunk of their own.

## How should an agent act on a page safely?

Reading a page is safe. Acting on it is not.

I find it useful to split actions into two kinds:

- **Actions that only look:** open a tab, pick a size to see the price, expand "Delivery & returns". These change nothing outside the page.
- **Actions that change something:** add to bag, buy, submit a form, send a message. These have consequences.

An agent can try the first kind on its own. The second kind should wait for a person, the same way repaired rules waited for Kavya in Part 6.

Trying things also gives better evidence than looking.

Ex: The stock line "Only 2 left" sits right next to the size picker. That might mean the size controls it, or it might be a coincidence of layout. Pick L, and watch the stock line change. Now you know. **A value that changes when you act is much stronger evidence than a value that happens to sit nearby.**

As pseudocode:

```python
def act(agent, action):
    if action.only_looks:                           # pick a size, open a tab
        before = agent.snapshot()
        agent.do(action)
        changes = agent.snapshot().diff(before)     # what changed, as evidence
        return changes
    return ask_person_to_approve(action)            # add to bag, buy, submit, send
```

Two more habits from earlier parts apply here too:

- **Every claim points back to its evidence.** "Size controls stock" should point to the action taken and the change seen, not just to a model's say-so.
- **"I don't know" is a real answer.** "I tested it and it is false" and "I did not test it enough to say" are different claims. An agent should keep them apart, the same way my extractor keeps drafts apart from trusted rules.

## Can an agent compile once, too?

Yes, and I think this is where the biggest savings are.

The first time an agent meets a layout, it uses the model to understand it: the page map, where the answers live, which controls matter. Then it writes that down as a plan: plain steps that a program can run, with no model. The next thousand pages of that layout reuse the plan.

```python
plan = plans.get(page.layout)
if plan is None:
    plan = learn_plan(task, example_pages)          # the model helps here, once per layout
    if not plan.works_on(other_pages):
        return ask_person_to_review(plan)           # a draft plan, like a draft rule
    plans[page.layout] = plan                       # trusted, like a rule in Part 3

result = run_plan(plan, page)                       # plain steps, no model
if result.failed:
    watch_and_heal(plan)                            # Parts 4 to 6: notice, repair, approve
```

That is Part 1's idea, the model as a compiler, applied to agents. Others are moving in the same direction:

- **Agentic Compilation** compiles a task into a plan once, and brings the model back only when the plan fails.
- **Skim** profiles each site ahead of time, and uses that profile at run time to make the agent much faster.

And when a compiled plan breaks after a redesign, the machinery from Parts 4 to 6 is already there: notice it, find the button again, and let a person approve the fix.

## What have I built, and what haven't I?

I want to be precise here, because this post is about direction.

**Built and measured on SWDE (Parts 1 to 6):**

- Learning rules once per layout, and reading pages with no model calls.
- Breaking pages into chunks, naming their roles, and deciding where a value lives.
- Testing rules, trusting some and holding others back as drafts.
- Noticing broken rules after simulated redesigns, finding fields again, rebuilding rules, and a person approving every fix.

**Started, not measured:**

- An early prototype that builds a model of a single page: what its parts mean, where values come from, which controls exist, and what changes when a safe control is tried. I have run it on only two pages: one test page I built myself, and one public demo shop. That is not enough to report numbers, so I won't.

**Not built yet:**

- An agent that plans tasks on top of the page map.
- Learning plans per layout and reusing them across pages.
- Pages that need JavaScript to render. My system reads static HTML today (Part 1).
- Any measurement of all this on real tasks.

## What are the open questions?

- **How much can you cut?** Targeted extraction only helps if what you keep still contains the answer. I need to measure that on agent tasks, not just extraction fields.
- **Do roles travel?** "Delivery and returns" looks very different on a fashion site, a bookshop and a hotel site. How well do chunk roles carry across very different sites?
- **What should a person see?** For extraction, Part 6's approval card works. For an agent's plan, which may span several pages and actions, I don't know yet what a person needs to see to approve it quickly and safely.
- **How do you measure understanding?** Public benchmarks test pieces: segmentation, extraction, task success. Almost none ask "which part of the page did this answer come from, and why?". That is the question I care about most.

## Limitations

- **This post reports no new measurements.** The only number in it, 1.4%, is from Part 2's SWDE extraction work, not from agents.
- **The page-understanding prototype is early,** and has only been run on two pages.
- **Everything measured in this series** was on 20 SWDE sites that I also used while building the system, with simulated redesigns for Parts 4 to 6.

## Wrapping up the series

Seven parts ago, I started with Ravi's price tracker, which quietly picked up the wrong price. Everything since has come from one belief: the way to read the web reliably is not a bigger model, but a system you can see into and steer.

- **The model writes the reader;** it doesn't have to be the reader (Part 1).
- **Decide where before what** (Part 2).
- **Trust has to be earned,** and refusing is a feature (Part 3).
- **Watch the rules,** not just the page (Part 4).
- **Fix what broke,** cheapest first (Part 5).
- **Measure honestly,** and keep a person in the loop (Part 6).
- **Understand the page,** read only what you need, and act carefully (Part 7).

Control, visibility and observability. That is what I want from a system that reads the web, whether it is extracting a price or helping someone decide what to buy.

## References

- Hongliang He et al. "WebVoyager: Building an End-to-End Web Agent with Large Multimodal Models". arXiv:2401.13919, 2024. (A well-known agent where a large multimodal model reads a screenshot of the page and chooses the next action, step by step.)
- Jiayuan Zhang et al. "Prune4Web: DOM Tree Pruning Programming for Web Agent". arXiv:2511.21398, 2025. (Points out that real pages run to 10,000–100,000 tokens of HTML, and has the model write a small program to filter the page instead of reading all of it.)
- Donguk Kwon et al. "Region4Web: Rethinking Observation Space Granularity for Web Agents". arXiv:2605.07134, 2026. (Agents that see the page as regions with a purpose, instead of individual elements.)
- Zhi Qiu, Jiazheng Sun, Chenxiao Xia, Jun Zheng and Xin Peng. "CI4A: Semantic Component Interfaces for Agents Empowering Web Automation". arXiv:2601.14790, 2026. (Builds interfaces made for agents, instead of training agents, for example with reinforcement learning, to cope with interfaces made for people.)
- Masafumi Enomoto, Ryoma Obara, Haochen Zhang and Masafumi Oyamada. "Read More, Think More: Revisiting Observation Reduction for Web Agents". arXiv:2604.01535, 2026. (The counterpoint: strong models can do better with the full HTML than with a cut-down page.)
- Masafumi Enomoto, Ryoma Obara, Haochen Zhang and Masafumi Oyamada. "Revisiting Observation Reduction for Web Agents: Comprehensive Evaluation with a Lightweight Framework". arXiv:2605.29397, 2026. (Judges a cut-down page by whether it still keeps what the task needs.)
- Jagadeesh Chundru. "Agentic Compilation: Mitigating the LLM Rerun Crisis for Minimized-Inference-Cost Web Automation". arXiv:2604.09718, 2026. (Compiles a task into a plan once, and brings the model back only when the plan fails.)
- Mike Wong, Kevin Hsieh and Suman Nath. "Skim: Speculative Execution for Fast and Efficient Web Agents". arXiv:2605.16565, 2026. (Profiles each site ahead of time and uses that profile to make agents faster at run time.)
- Bo Chen. "Making Failure Safe: A Constrained, Verifiable Agent Framework for Open-Web Data Collection". arXiv:2607.00035, 2026. (A constrained agent whose every result is checked before it is accepted.)
- Qiang Hao, Rui Cai, Yanwei Pang and Lei Zhang. "From One Tree to a Forest: a Unified Solution for Structured Web Data Extraction". SIGIR 2011. (The SWDE benchmark.)

Thank you for being here, and for reading the whole series.

Comment down your views. If you find any mistakes, I will update the blog. Do follow and share.

---

**Machines That Read the Web, the full series:**

1. [Compile Once, Read Forever: Teaching a System to Pull Data From Websites It Has Never Seen](/compile-once-read-forever/)
2. [Where Does This Value Live? Breaking a Web Page Into Chunks Before Reading It](/where-does-this-value-live/)
3. [A Rule That Works Once Isn't a Rule: Testing, Trusting and Refusing](/a-rule-that-works-once/)
4. [Websites Change: Noticing When a Rule Has Quietly Broken](/websites-change/)
5. [Finding It Again: How Rules Heal Themselves After a Redesign](/finding-it-again/)
6. [Trust, but Check: Measuring Healing Honestly, and Keeping a Person in the Loop](/measuring-healing-honestly/)
7. **From Extractor to Web Agent: Understanding Any Website** (you are here)
