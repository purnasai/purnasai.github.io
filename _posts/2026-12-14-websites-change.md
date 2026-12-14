---
title: "Websites Change: Noticing When a Rule Has Quietly Broken"
date: 2026-12-14 14:04:00 +0530
excerpt: |
  <img src="/assets/images/machines_that_read_the_web/04/banner.png" alt="Machines That Read the Web, part 4 of 7: Websites Change: Noticing When a Rule Has Quietly Broken. A track of the seven parts: extraction (Learn, Chunk, Trust), self-healing (Notice, Heal, Check) and web agent (Agent), with part 4 highlighted." width="100%">

  **Part 4 of 7 · Machines That Read the Web.** In this post, I am going to explore what happens after the rules are learned: the website changes, and some rules stop working.
header:
  og_image: "/assets/images/machines_that_read_the_web/04/banner.png"
tags:
  - Observability
  - Web Scraping
  - Data Engineering
  - MLOps
  - Artificial Intelligence
---

<img src="/assets/images/machines_that_read_the_web/04/banner.png" alt="Machines That Read the Web, part 4 of 7: Websites Change: Noticing When a Rule Has Quietly Broken. A track of the seven parts: extraction (Learn, Chunk, Trust), self-healing (Notice, Heal, Check) and web agent (Agent), with part 4 highlighted." width="100%">

*Part 4 of 7 in "Machines That Read the Web"*

---

In this post, I am going to explore what happens after the rules are learned: the website changes, and some rules stop working.

If you haven't read them yet, I suggest you read Parts 1 to 3 first ([Part 1](/compile-once-read-forever/), [Part 2](/where-does-this-value-live/), [Part 3](/a-rule-that-works-once/)). In short: my system learns rules for a website once, decides where on the page each field lives, and trusts only the rules that pass its checks.

All of that happens on the day the rules are learned. Websites don't stand still after that. This post is about noticing, quickly and reliably, when a rule has broken.

In this post, I will cover:

- Why rules break, even when nobody changes the content
- The three ways a rule can break
- The obvious idea: compare today's page with yesterday's
- Why that idea fails, measured on simulated redesigns of SWDE sites
- What works better: watch the rules, not just the page
- Why this is only possible because there are rules to watch
- What surprised me, and the limitations

## Why do rules break?

Let's say Sneha's company runs a job site. On Friday, her front-end team ships a small redesign. They move the "Apply" button, wrap the job details in a new card, and upgrade their CSS build tool.

Nobody changed a single job. The titles, companies and locations are exactly the same. But to a program that reads the HTML, the page is different:

```html
<!-- before -->
<div class="job-header">
  <span class="company-name">Acme Analytics</span>
</div>

<!-- after -->
<section class="card sc-8f2k1">
  <div class="sc-3m9x7">
    <span class="sc-q41zd">Acme Analytics</span>
  </div>
</section>
```

The class `company-name` became `sc-q41zd`. Modern CSS tools often generate class names like this, and they can change on every build. Any rule that relied on `company-name` now finds nothing.

Few common reasons rules break:

- **Renamed classes**, often generated automatically.
- **Extra wrapper elements**, like the new `section` above.
- **Changed tags**: a `div` becomes a `section`, a `span` becomes a `p`.
- **Moved or reordered sections**: the reviews move above the description.
- **A/B tests and seasonal banners** that show up on some pages and not others.

## What are the three ways a rule can break?

Not every change breaks a rule, and not every break looks the same:

![Three synthetic cases. A loud break: the rule returns nothing after a redesign. A quiet break: the rule returns a value that looks fine but belongs to something else. A false alarm: the page changed a lot, but the rule still returns the right value.](/assets/images/machines_that_read_the_web/04/three_kinds_of_break.png)

1. **Loud break.** The rule returns nothing, or something that is clearly not the right kind of value. Easy to notice, if you are looking.
2. **Quiet break.** The rule returns a value that looks perfectly fine, but it belongs to something else. Like Ravi's price tracker in Part 1, picking up a carousel price. This is the dangerous one.
3. **False alarm.** The page changed a lot, but the rule still works. If you raise an alarm here, people learn to ignore your alarms.

A good monitor catches the first two and stays quiet on the third.

## What is the obvious idea?

The obvious idea is to compare today's page with yesterday's. If the page changed a lot, maybe something broke.

But pages change *all the time*, even when nothing is redesigned: prices, stock levels, review counts, ads, timestamps, recommendations. Nearly every pair of snapshots differs somewhere. So you have to pick a cut-off: "alarm if the page is less than X% similar to yesterday."

Like in the earlier parts, the pseudocode in this post is simplified to show the idea, not my actual code. The obvious idea is one line:

```python
if similarity(yesterday_page, today_page) < cut_off:
    raise_alarm(site)      # but which cut-off? and which rule actually broke?
```

The question is whether any cut-off works. To find out, I measured it.

## How did I measure it?

I took the 20 SWDE sites from the earlier parts: 23 page layouts and 1,942 pages. Then I simulated redesigns on every page, at two strengths:

- **Medium redesign:** about half of the class names renamed, the main heading's tag changed, and an extra wrapper added around price values.
- **Heavy redesign:** the same, but with about 80% of the class names renamed, plus some sections reordered.

For each page, I kept the original and the redesigned copy. Then I ran every live rule (82 in total, trusted rules and drafts) on both copies.

In this measurement, a rule counts as **broken** on a page when it returned a proper value on the original, and returns nothing, or not even the right kind of value, on the redesigned copy. So this measures loud breaks. I come back to quiet breaks in the limitations.

No model was called, and no benchmark labels were used.

## What did I find?

Here is every layout, at both redesign strengths. Each dot is one layout. Across, how similar the whole page stayed. Up, what share of its rules broke.

![Scatter plot of 46 points, one per SWDE layout at each redesign strength. Horizontal axis: whole-page similarity after the redesign. Vertical axis: share of rules that broke. Medium redesigns sit between 82% and 98% similarity, yet many have half or all of their rules broken. Heavy redesigns sit between 13% and 88% similarity, and some of them have no broken rules at all.](/assets/images/machines_that_read_the_web/04/similarity_vs_breakage.png)

**Medium redesign:**

- The whole page stayed **93% similar** to the original (median across layouts).
- Yet **39 of 82 rules broke**. That is 2,972 of 6,728 page-field values lost.
- A whole-page alarm set at a sensible cut-off fired on **0 of 23 layouts**. It missed every one of the 17 layouts that had a broken rule.

Ex: on one job site, the page stayed 97.6% similar, and 3 of its 4 rules broke. On one book site, the page stayed 85.7% similar, and all 4 rules broke.

**Heavy redesign:**

- The whole page fell to **48% similar** (median).
- **50 of 82 rules broke.**
- The whole-page alarm fired on 19 of 23 layouts. But it raised **3 false alarms**, on layouts where no rule broke. Another book site stayed only 46% similar, and all 5 of its rules still worked. And it **missed 3 layouts** that did have broken rules. On one restaurant site, the page stayed 87.6% similar, and 3 of its 4 rules broke.

So the whole-page number fails in both directions. A small change can break most rules. A big change can break none.

**How much a page changed and whether your rules broke are two different questions.**

## What works better?

Watch the rules, not just the page.

The page-level number is still useful as context. But the main evidence comes from the rules themselves, for every field on every page:

- **Did the rule return a value at all?** A rule that suddenly returns nothing is the clearest sign.
- **Does the value still look like the right kind of thing?** A price that turns into "Add to cart" is a break, even though the rule returned something.
- **Does the field still look normal across pages?** If a field that used to vary suddenly has the same value on every page, or goes empty on a large share of pages, something has changed.

![A per-field health check. For each field, the system asks three questions about the rule's output: did it return a value, does the value look like the right kind of thing, and does the field still look normal across pages. Together with how much the page changed, the answers decide whether the field is healthy, should be watched, or needs repair.](/assets/images/machines_that_read_the_web/04/field_health_check.png)

For one field, the health check looks like this:

```python
def check_field(rule, pages_before, pages_after, field_kind):
    evidence = {}
    pairs = [(before, after) for before, after in zip(pages_before, pages_after)
             if is_valid(run_rule(rule, before), field_kind)]   # only pages where it worked before

    evidence["returned_nothing"] = share(pairs, lambda before, after: run_rule(rule, after) is None)
    evidence["wrong_kind"]       = share(pairs, lambda before, after: not is_valid(run_rule(rule, after), field_kind))
    evidence["looks_abnormal"]   = field_looks_abnormal_across_pages(rule, pages_after)
    evidence["page_changed"]     = how_much_the_page_changed(pages_before, pages_after)   # context only

    return combine(evidence)     # "healthy", "watch it" or "needs repair"; how stays private
```

The system combines this evidence and gives every field a verdict: **healthy**, **watch it**, or **needs repair**. I will not go into exactly how the evidence is combined. That part stays private.

I found that, on the simulated redesigns:

- **Medium redesign:** all 39 broken rules were flagged, and none of the 43 working rules were. But all 39 went to the "watch it" list, not to "needs repair". The system wants more than one kind of evidence before it acts, and here the page itself barely changed. That is a deliberate choice to be cautious, and in this case it was too cautious.
- **Heavy redesign:** all 50 broken rules were flagged, 40 of them for repair. 26 working rules were also put on the watch list, because their pages changed a lot. Watching a working rule costs little. Repairing it would not.

## Why can my system watch its rules at all?

All of this works only because there are rules to watch.

If a model reads every page, there is nothing between the page and the answer that you can check. When a redesign confuses it, you find out the same way Ravi did in Part 1: when someone notices that the numbers look odd.

With rules, every field on every page leaves a trace: which rule ran, what it returned, and whether that looks like the right kind of value. That is **observability**. You can see the health of every field, every day, with no labels and no model calls.

You can't fix what you didn't notice. And you can't notice what you can't see.

## What surprised me?

**1. 93% similar, 39 rules broken.**

I expected a medium redesign to break a few rules. Almost half of them broke, while the page looked nearly the same by any whole-page measure.

**2. Some rules survived even heavy redesigns.**

On a few layouts, the page changed more than half its structure and every rule still worked. Rules that are tied to the meaning of an element, and not to its exact position, survive redesigns much better. That connects back to Part 3.

**3. Being cautious has a cost too.**

My system put every broken rule from the medium redesign on a watch list, instead of repairing it straight away. Nothing wrong was used, which is good. But for a while, those fields would have returned nothing. Caution is not free; it just fails in a safer direction.

## Limitations

- **These are simulated redesigns.** Real redesigns are messier. Simulation lets me measure on many sites at once, with no labels, but it is not the real thing.
- **This measures loud breaks only.** A rule that returns a plausible but wrong value counts as working here. Quiet breaks are the most dangerous kind, and this measurement does not count them.
- **The simulation never renames element ids.** Real redesigns sometimes do, and that would make things harder.
- **Familiar sites.** These are the same 20 SWDE sites I used while building the system.

## What's next?

Noticing a broken rule is half the job. The other half is fixing it, ideally without a person rewriting rules by hand, and without the model reading every page again.

Part 5 is about healing: how the system finds the same field again on a redesigned page, how often it gets it right, and when it refuses to guess.

Next: [Part 5: Finding It Again: How Rules Heal Themselves After a Redesign](/finding-it-again/)

## References

- Kasun Kanaththage, Luigi Libero Lucio Starace, Matteo Biagiola, Paolo Tonella and Andrea Stocco. "Neural Embeddings for Web Testing". arXiv:2306.07400, 2026. (Detecting near-duplicate web pages: the same problem as telling a real change from noise.)
- Renjith Nelson Joseph. "Beyond LLM-Based Test Automation: A Zero-Cost Self-Healing Approach Using DOM Accessibility Tree Extraction". arXiv:2603.20358, 2026. (Brittle locators in test automation, and re-discovering only the selector that broke.)
- Jagadeesh Chundru. "Agentic Compilation: Mitigating the LLM Rerun Crisis for Minimized-Inference-Cost Web Automation". arXiv:2604.09718, 2026. (Brings the model back only as an exception handler when a compiled plan stops working.)
- Seungbin Yang et al. "LiveWeb-IE: A Benchmark For Online Web Information Extraction". ICLR 2026. (Argues that frozen benchmark snapshots miss how the live web keeps changing.)
- Bo Chen. "Making Failure Safe: A Constrained, Verifiable Agent Framework for Open-Web Data Collection". arXiv:2607.00035, 2026. (Controlled, explicit failure over silent success.)
- Qiang Hao, Rui Cai, Yanwei Pang and Lei Zhang. "From One Tree to a Forest: a Unified Solution for Structured Web Data Extraction". SIGIR 2011. (The SWDE benchmark.)

Thank you for being here.

Comment down your views. If you find any mistakes, I will update the blog. Do follow and share.

---

**Machines That Read the Web, the full series:**

1. [Compile Once, Read Forever: Teaching a System to Pull Data From Websites It Has Never Seen](/compile-once-read-forever/)
2. [Where Does This Value Live? Breaking a Web Page Into Chunks Before Reading It](/where-does-this-value-live/)
3. [A Rule That Works Once Isn't a Rule: Testing, Trusting and Refusing](/a-rule-that-works-once/)
4. **Websites Change: Noticing When a Rule Has Quietly Broken** (you are here)
5. [Finding It Again: How Rules Heal Themselves After a Redesign](/finding-it-again/)
6. [Trust, but Check: Measuring Healing Honestly, and Keeping a Person in the Loop](/measuring-healing-honestly/)
7. [From Extractor to Web Agent: Understanding Any Website](/from-extractor-to-web-agent/)
