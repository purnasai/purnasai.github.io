---
title: "A Rule That Works Once Isn't a Rule: Testing, Trusting and Refusing"
date: 2026-12-14 14:03:00 +0530
excerpt: |
  <img src="/assets/images/machines_that_read_the_web/03/banner.png" alt="Machines That Read the Web, part 3 of 7: A Rule That Works Once Isn't a Rule: Testing, Trusting and Refusing. A track of the seven parts: extraction (Learn, Chunk, Trust), self-healing (Notice, Heal, Check) and web agent (Agent), with part 3 highlighted." width="100%">

  **Part 3 of 7 · Machines That Read the Web.** In this post, I am going to explore the step between "the system found the value" and "the system trusts the rule".
header:
  og_image: "/assets/images/machines_that_read_the_web/03/banner.png"
tags:
  - Data Engineering
  - LLM
  - Machine Learning
  - Software Engineering
  - Web Scraping
---

<img src="/assets/images/machines_that_read_the_web/03/banner.png" alt="Machines That Read the Web, part 3 of 7: A Rule That Works Once Isn't a Rule: Testing, Trusting and Refusing. A track of the seven parts: extraction (Learn, Chunk, Trust), self-healing (Notice, Heal, Check) and web agent (Agent), with part 3 highlighted." width="100%">

*Part 3 of 7 in "Machines That Read the Web"*

---

In this post, I am going to explore the step between "the system found the value" and "the system trusts the rule".

If you haven't read them yet, I suggest you read [Part 1: Compile Once, Read Forever](/compile-once-read-forever/) and [Part 2: Where Does This Value Live?](/where-does-this-value-live/) first. In short: my system learns rules for a website once, and it decides *where* on the page a field lives before it writes a rule for it.

Finding the right place is not enough, though. A rule can be correct on every page it learned from and still be wrong on the next page. This post is about how I decide which rules to trust.

In this post, I will cover:

- Why "it worked on my page" means very little
- What makes a rule trustworthy
- The three things that can happen to a field: trusted, draft or lost
- Why rules stayed drafts on SWDE
- A real example: the author rule that also picked up the narrator
- Same rules, better judgement: what changed when I improved the trust decision
- Why every decision comes with a reason you can read
- What surprised me, and the limitations

## Why is "it worked" not enough?

Let's say Arjun writes a rule for the price on a shopping site. He opens one product page, finds the price, and copies the element's path:

```
/html/body/div[3]/div[2]/span[1]
```

He runs it on the page, and it returns "₹799". It works. He ships it.

The next product is on sale. That page has an extra "Sale ends tonight!" banner just above the price. The price moves down by one position. Now `div[3]` is the banner, and the rule returns "Sale ends tonight!" instead of the price.

![Two synthetic product pages with the same layout. On the second page, a sale banner above the price pushes it down by one position. A rule tied to the element's position returns ₹799 on the first page but "Sale ends tonight!" on the second. A rule tied to the meaning of the element returns the price on both.](/assets/images/machines_that_read_the_web/03/position_vs_meaning.png)

The rule was never really about the price. It was about "the first span in the second div in the third div". On one page, those two things happened to be the same.

**A rule that works once is a coincidence. A rule is only a rule when it works on pages it has never seen.**

## What makes a rule trustworthy?

I will not share the exact checks or their thresholds. That part stays private. But the questions behind them are simple, and they are worth asking about any extraction rule, whoever writes it:

1. **Does it work on pages it did not learn from?** This is the most important one. A rule learned on a few example pages is run on fresh pages with the same layout.
2. **Does it return exactly one value?** A price rule that returns three prices on some pages is not sure what it is pointing at.
3. **Does the value look like the right kind of thing?** A date should look like a date. A price should look like a price. A person's name should not look like a paragraph.
4. **Does the value change from page to page?** If a "title" rule returns the same text on every page, it is probably reading the site's header, not the item's title.
5. **Does it come from the chunk that owns the field?** If a rule only works by reaching into a recommendation strip or a footer, it is suspicious, even when the values look fine.
6. **Do the values make sense when you actually look at them?** Some wrong rules pass every structural test. So the system also takes a careful second look at sample values before trusting a rule.

Like in Part 1, the pseudocode in this post is simplified to show the idea, not my actual code. The six questions, and the three outcomes, look like this:

```python
def decide(field, rule, unseen_pages, owning_chunk):
    if rule is None:
        return "lost", ["no rule could be written"]

    reasons = []
    values = [run_rule(rule, page) for page in unseen_pages]
    if not works_on_most(values):                  reasons.append("did not hold up on other pages")
    if returns_several_values(values):             reasons.append("several values per page")
    if not right_kind(values, field.kind):         reasons.append("wrong kind of value")
    if barely_changes(values):                     reasons.append("value barely changed")
    if not inside(rule, owning_chunk):             reasons.append("not in the owning chunk")
    if not makes_sense_on_closer_look(values):     reasons.append("sample values looked wrong")

    if reasons:
        return "draft", reasons      # kept and visible, never used on its own
    return "trusted", []
```

Every draft keeps its list of reasons. That list is what a person reads when they decide whether to approve it.

![A rule goes through six questions: does it work on unseen pages, does it return exactly one value, does the value look like the right kind of thing, does it change between pages, does it come from the owning chunk, and do sample values make sense on a closer look. Pass all of them and the rule is trusted. Fail any and it stays a draft. If no rule could be written, the field is lost.](/assets/images/machines_that_read_the_web/03/trust_checks.png)

## What can happen to a field?

Every field ends up in one of three states:

- **Trusted:** the rule passed the checks. It runs on every page of that layout, with no model calls.
- **Draft:** a rule exists, but it did not pass. It is kept, so a person can look at it, but the system never uses it to produce data on its own.
- **Lost:** the system could not write any rule for the field.

On the 20 SWDE sites from Part 1, there were 94 field-and-layout pairs in total. Here is where they ended up:

![A grid of 94 squares, one per field-and-layout pair on 20 SWDE sites. 59 are trusted, 23 are drafts and 12 are lost.](/assets/images/machines_that_read_the_web/03/field_outcomes.png)

- **59 trusted** (63%)
- **23 drafts** (24%)
- **12 lost** (13%)

So about one rule in four was held back. Let's see why.

## Why did rules stay drafts?

For each of the 23 drafts, the system records why it was not trusted. One draft can have more than one reason. I grouped the reasons into plain categories:

![Bar chart of reasons why 23 rules stayed drafts on 20 SWDE sites. Sample values looked wrong when checked: 19. Did not hold up on other example pages: 13. Returned several values, or the wrong kind: 5. Too few pages to test on: 4. Not inside the chunk that owns the field: 4. Value barely changed between pages: 1.](/assets/images/machines_that_read_the_web/03/draft_reasons.png)

Few key points from this chart:

- The most common reason, by far, was that **sample values looked wrong when checked** (19 of 23). These are rules that looked fine structurally, but whose values did not hold up on a closer look.
- The second most common was that the rule **did not hold up on other example pages** (13 of 23). It worked on some pages and failed or became ambiguous on others.
- 12 of the 23 drafts had more than one reason. Bad rules are usually bad in more than one way.

## A real example: the author and the narrator

Here is a real case from one of the SWDE book sites. I have changed the names in the snippet, but the structure is the same:

```html
<div id="contributors">
  <span>Author:</span> <a>Meera Iyer</a>
  <span>Narrator:</span> <a>Rahul Menon</a>
</div>
```

The rule the system wrote for "author" was roughly: *take the links after the "Author:" label.*

On most book pages, there is only an author, so the rule returns exactly the right name. But on audiobook pages, there is also a narrator. The rule takes every link after "Author:", so it returns "Meera Iyer | Rahul Menon".

The system did not trust this rule. When it checked the sample values, it found extra text in some of them, and it could not repair the rule. So the author field stayed a draft.

I checked what would have happened if I had used it anyway: it would have been **right on 76 pages and wrong on 24**. Meanwhile, the other four fields on that site (title, ISBN, publisher and publication date) were all trusted, and they were right on all 100 test pages.

This is exactly the kind of rule that is dangerous: right most of the time, so nobody notices, and wrong often enough to matter.

## Same rules, better judgement

This is the result I am most happy with in this post.

I ran the system twice on the same 20 SWDE sites. Both runs wrote **exactly the same rules**. The only thing I changed was how the system decides which rules to trust.

How do I know the rules were the same? With drafts included, both runs scored exactly the same: 90.7% precision, 75.4% coverage and a 7.9% wrong rate. Only the split between "trusted" and "draft" changed.

![Bar chart comparing the earlier trust decision with the improved one, trusted rules only, on 20 SWDE sites. Precision 94.5% versus 95.6%. Coverage 41.1% versus 62.5%. Wrong rate 2.7% versus 3.3%. With drafts included, both runs score the same: 90.7% precision and 75.4% coverage.](/assets/images/machines_that_read_the_web/03/same_rules_better_judgement.png)

I found that, with trusted rules only:

- **Coverage rose from 41.1% to 62.5%.** Many correct rules that the earlier version had held back were now trusted.
- **Precision rose slightly, from 94.5% to 95.6%.**
- **The wrong rate rose a little, from 2.7% to 3.3%.**

Precision is averaged over the sites that returned at least one value: 16 sites with the earlier decision and 19 with the improved one.

That last point matters. Trusting more rules made the system more useful, but it was not free: a few more wrong values got through. There is always a trade-off between coverage and wrong values, and I would rather show it than hide it.

**Better judgement turned 21 points of coverage from "held back" into "used", using the same rules.**

## Why does every decision come with a reason?

Every field ends up trusted, draft or lost, and every draft comes with the reasons it was held back. That is not decoration. It is the point.

A trained model can also be made more careful. You can train it to say "I don't know" more often, or use reinforcement learning to reward it for agreeing with itself across pages. There is good research doing exactly that, and SCRIBES in the references is one example. But when a model holds back a value, you usually can't see why. And you can't change that one decision without training again.

In my system, the decision is out in the open:

- **You can read the rule.** It is a selector, not a set of weights.
- **You can read the reason.** "Did not hold up on other example pages" tells a person exactly what to look at.
- **A person has the last word.** A draft goes live only if a person checks it and approves it, and every trusted rule can be opened and inspected.

That is what I mean by control. The system is careful by default, and a person can always see what it decided, and why.

## What surprised me?

**1. The checks mostly catch "almost right" rules.**

I expected drafts to be obviously broken rules. Most of them were not. They were rules like the author rule above: right on most pages, wrong on some. These are the hardest rules to catch by hand, because they pass a quick look.

**2. Small layouts are hard to trust.**

4 drafts were held back because there were too few pages of that layout to test on. A rule can be perfectly fine and still not have enough evidence behind it. For a small group of pages, "I don't know yet" is the honest answer.

**3. Refusing is a feature.**

In Part 1, one camera site returned no values at all, because the system trusted none of its rules. Had those rules been used, more than one value in three would have been wrong. A system that can say "I am not sure" is more useful than one that always answers.

## Limitations

- **The checks are not perfect.** Part 1 showed two sites where a trusted rule was still wrong on the test pages. Checks lower the risk. They do not remove it.
- **These are familiar sites.** I used these 20 SWDE sites while building the system, so these numbers are not from sites the system has never seen.
- **Drafts need a person.** Turning a good draft into a trusted rule still needs someone to review it. With 23 drafts across 20 sites, that is manageable. At thousands of sites, it is real work.
- **Trust is measured once.** All of this happens when the rules are learned. Websites change after that. A rule that was trustworthy last month may not be today.

## What's next?

That last limitation is where the second half of this series starts.

Parts 1 to 3 were about learning rules and deciding which ones to trust. But websites change: redesigns, A/B tests, new banners, moved sections. A trusted rule can quietly break the day after it was learned.

Part 4 is about noticing when that happens: how to tell that a rule has stopped working, even when it is still returning *something*.

Next: [Part 4: Websites Change: Noticing When a Rule Has Quietly Broken](/websites-change/)

## References

- Wenhao Huang et al. "AutoScraper: A Progressive Understanding Web Agent for Web Scraper Generation". arXiv:2404.12753, 2024. (Judges a generated scraper by whether it works across a whole website, not just one page.)
- Yu Li and Bryce Wang. "XPath Agent: An Efficient XPath Programming Agent Based on LLM for Web Crawler". arXiv:2502.15688, 2024. (Runs generated XPaths on example pages and feeds missing or extra values back to improve them; evaluated on SWDE.)
- Shicheng Liu et al. "SCRIBES: Web-Scale Script-Based Semi-Structured Data Extraction with Reinforcement Learning". arXiv:2510.01832, 2025. (Rewards a generated script by how well it agrees across pages, and shows that judging it only on its own page hurts generalisation.)
- Bo Chen. "Making Failure Safe: A Constrained, Verifiable Agent Framework for Open-Web Data Collection". arXiv:2607.00035, 2026. (Argues that controlled, explicit failure beats silent success, and uses a rule-based quality gate.)
- Anubhav Shrimal, Aryan Jain, Soumyajit Chowdhury and Promod Yenigalla. "PARSE: LLM Driven Schema Optimization for Reliable Entity Extraction". arXiv:2510.08623, 2025. (Validation guardrails, and how field definitions affect reliable extraction.)
- Soyeon Kim et al. "NEXT-EVAL: Next Evaluation of Traditional and LLM Web Data Record Extraction". arXiv:2505.17125, 2025. (Treats hallucinated values as a first-class metric when evaluating web extraction.)
- Qiang Hao, Rui Cai, Yanwei Pang and Lei Zhang. "From One Tree to a Forest: a Unified Solution for Structured Web Data Extraction". SIGIR 2011. (The SWDE benchmark.)

Thank you for being here.

Comment down your views. If you find any mistakes, I will update the blog. Do follow and share.

---

**Machines That Read the Web, the full series:**

1. [Compile Once, Read Forever: Teaching a System to Pull Data From Websites It Has Never Seen](/compile-once-read-forever/)
2. [Where Does This Value Live? Breaking a Web Page Into Chunks Before Reading It](/where-does-this-value-live/)
3. **A Rule That Works Once Isn't a Rule: Testing, Trusting and Refusing** (you are here)
4. [Websites Change: Noticing When a Rule Has Quietly Broken](/websites-change/)
5. [Finding It Again: How Rules Heal Themselves After a Redesign](/finding-it-again/)
6. [Trust, but Check: Measuring Healing Honestly, and Keeping a Person in the Loop](/measuring-healing-honestly/)
7. [From Extractor to Web Agent: Understanding Any Website](/from-extractor-to-web-agent/)
