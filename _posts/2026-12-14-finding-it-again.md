---
title: "Finding It Again: How Rules Heal Themselves After a Redesign"
date: 2026-12-14 14:05:00 +0530
excerpt: |
  <img src="/assets/images/machines_that_read_the_web/05/banner.png" alt="Machines That Read the Web, part 5 of 7: Finding It Again: How Rules Heal Themselves After a Redesign. A track of the seven parts: extraction (Learn, Chunk, Trust), self-healing (Notice, Heal, Check) and web agent (Agent), with part 5 highlighted." width="100%">

  **Part 5 of 7 · Machines That Read the Web.** In this post, I am going to explore what my system does after it notices that a rule has broken: how it finds the same field again on a redesigned page, how often it gets that right, and when it refuses to guess.
header:
  og_image: "/assets/images/machines_that_read_the_web/05/banner.png"
tags:
  - Self Healing
  - Web Scraping
  - LLM
  - Automation
  - Machine Learning
---

<img src="/assets/images/machines_that_read_the_web/05/banner.png" alt="Machines That Read the Web, part 5 of 7: Finding It Again: How Rules Heal Themselves After a Redesign. A track of the seven parts: extraction (Learn, Chunk, Trust), self-healing (Notice, Heal, Check) and web agent (Agent), with part 5 highlighted." width="100%">

*Part 5 of 7 in "Machines That Read the Web"*

---

In this post, I am going to explore what my system does after it notices that a rule has broken: how it finds the same field again on a redesigned page, how often it gets that right, and when it refuses to guess.

If you haven't read them yet, I suggest you read Parts 1 to 4 first ([Part 1](/compile-once-read-forever/), [Part 2](/where-does-this-value-live/), [Part 3](/a-rule-that-works-once/), [Part 4](/websites-change/)). In short: my system learns rules for a website once, trusts only the rules that pass its checks, and watches every rule's output to notice when a redesign breaks it.

Part 4 ended with Sneha's job site. A Friday redesign renamed the class `company-name` to `sc-q41zd`, and the rule that read the company name started returning nothing. This post is about getting that value back.

In this post, I will cover:

- Why not just ask the model to learn the site again?
- How do you find a field you can no longer point to?
- The three steps, cheapest first
- How often it found the field again, on simulated redesigns of SWDE sites
- When it refused, and why that is a feature
- Why I fix the rule instead of retraining a model
- What surprised me, and the limitations

## Why not just ask the model again?

The easiest fix is to learn the whole site again. In Part 1, learning a site took about 23 model calls on average. That is cheap once, but it is not the right tool here, for three reasons:

- **Most rules did not break.** In Part 4's medium redesign, 39 of 82 rules broke, and 43 still worked. Learning again throws the working ones away and asks them to earn trust again.
- **The answer is already known.** On the pages the system read before the redesign, it knows exactly what the company name was. A fix should use that.
- **Redesigns keep coming.** If every redesign means learning the site again, the model is back to being an interpreter, not a compiler.

Ex: You don't rewrite a whole book because one page has a typo. You fix the page.

So the idea is simple: fix only what broke, and start with the cheapest tool.

## How do you find a field you can no longer point to?

Think about how you find things at home. Let's say someone moves your coffee mug. You don't look for "the third item on the second shelf", because that is an address, and the address has changed. You look for a white mug with a chipped handle, usually somewhere near the kettle. That is a description, and it still works after things move.

Rules work like addresses: `span.company-name` says where to go. A redesign changes the address.

So, while a rule is working, my system also keeps a short description of what the field looked like on each page: things like what kind of value it held and what was written near it. When the rule breaks, the system looks at the new page and asks: which element here best fits that description?

![A synthetic job page before and after a redesign. Before, the rule span.company-name returns "Acme Analytics". After, the class has changed and the same rule returns nothing. The system remembers that the field was a short name that came right after the label "Company", near the job title. Among the candidates on the new page, "Acme Analytics" fits; "Bengaluru" and "Senior Data Analyst" do not.](/assets/images/machines_that_read_the_web/05/finding_it_again.png)

Few key points:

- **Each page is compared with its own earlier copy.** The company name on job page 1 is looked for using what job page 1 looked like before, not some other page.
- **The value must still look like the right kind of thing.** If the best candidate holds a date where a company name should be, it is not used.
- **If no candidate clearly fits, the system returns nothing for that page.**

The pseudocode in this post is simplified to show the idea, not my actual code. For one page, finding the field again looks like this:

```python
def find_again(field, page_before, page_after):
    description = describe(field.element_on(page_before))   # from this page's own earlier copy
    candidates = page_after.all_elements()
    best = best_fit(candidates, description)
    if best is None or not clearly_fits(best, description):
        return None                          # refuse: no value is better than a wrong one
    value = read_like_the_old_rule(best)
    if not is_valid(value, field.kind):
        return None                          # a date where a company name should be
    return value
```

I will not go into exactly what goes into the description, or how candidates are compared. That part stays private.

## What are the three steps?

Finding the field again on each page is the first step, but it is not enough on its own:

![Three steps after a field is flagged as broken. Step 1, with no model: find it again page by page. New pages have no earlier copy, so step 2, with no model: rebuild one rule from the elements found, test it on other pages, and keep it only if it gives back the old values. Step 3, only for fields the first two steps could not fix: ask the model to write a new rule, which faces the same test. Any proposed fix waits for a person to approve it. At every step, if the system is not sure, it refuses.](/assets/images/machines_that_read_the_web/05/healing_steps.png)

1. **Find it again, page by page.** No model. This works only for pages the system has already read, because it needs the "before" copy. A job posted tomorrow has no before.
2. **Rebuild the rule.** No model. From the elements found in step 1, the system writes one new rule. Then it tests that rule on other pages: it must give back the values the old rule gave there before the redesign. If it doesn't, the new rule is refused.
3. **Ask the model.** Only for fields the first two steps could not fix. The model writes a new rule, and that rule faces the same test.

Ex: For Sneha's site, step 1 finds "Acme Analytics" on every job page the system read before. Step 2 turns those finds into one new rule for the company name, and checks that it gives back the right company on other job pages. Only then is it proposed.

The three steps, for one broken field:

```python
def heal(field, old_rule, page_pairs):
    # Step 1: find it again, page by page (no model)
    found = {pair: find_again(field, pair.before, pair.after) for pair in page_pairs}

    # Step 2: rebuild one rule from what was found, and test it (no model)
    new_rule = rebuild_rule(field, found)
    if new_rule and gives_back_old_values(new_rule, other_pages, old_rule):
        return propose(new_rule)             # waits for a person

    # Step 3: only now, ask the model
    model_rule = ask_model_for_rule(field, page_pairs)
    if model_rule and gives_back_old_values(model_rule, other_pages, old_rule):
        return propose(model_rule)           # same test, same approval

    return keep_watching(field)              # refuse rather than guess
```

One more thing: **nothing goes live on its own.** A rebuilt rule is a proposal. A person approves it before it replaces the old one. That is Part 6.

## How did I measure it?

I used the same simulated redesigns as Part 4: the 20 SWDE sites, 23 page layouts, 1,942 pages and 82 rules, at two strengths:

- **Medium redesign:** about half of the class names renamed, the main heading's tag changed, and an extra wrapper added around price values.
- **Heavy redesign:** about 80% of the class names renamed, plus some sections reordered.

I ran the healing steps on every broken rule. Steps 1 and 2 use no model, so this measurement made no model calls. I did not run step 3 here, so I don't report any numbers for it.

How do I know if a value found again is right, without labels? In the simulation, the redesign changes only the structure of each page, not its text. So the right answer after the redesign is whatever the rule returned on the same page before it. I compared against that.

That is an important caveat: it checks the healing against the old rule, not against the true answer. If the old rule was wrong on a page, healing that copies its value is counted as right.

## How often did it find the field again?

![Stacked bars for step 1. Medium redesign, 2,972 broken values: 2,884 found again (97.0%), 64 refused (2.2%) and 24 with several values (0.8%). Heavy redesign, 3,703 broken values: 3,331 found again (90.0%), 343 refused (9.3%) and 29 with several values (0.8%).](/assets/images/machines_that_read_the_web/05/broken_values_outcome.png)

I found that:

- **Medium redesign:** 2,884 of 2,972 broken values were found again (97.0%). The system refused 64, and left 24 for a later step.
- **Heavy redesign:** 3,331 of 3,703 were found again (90.0%). It refused 343, and left 29 for a later step.
- **Every value it found again matched what the rule returned before:** 2,884 of 2,884, and 3,331 of 3,331. It found nothing wrong.

The "several values" pages are fields like a book's authors, where one page lists more than one. Step 1 looks for one element, so it leaves these alone instead of returning half the list.

Let's look at two examples.

**A job site.** One of the SWDE job sites behaves a lot like Sneha's. After the medium redesign, three of its four rules broke: company, location and job title. Step 1 found all three again on all 100 pages. After the heavy redesign, it found the company on 99 of 100 pages and the location on 100 of 100, but the job title on only 37. On the other 63 pages, it refused. On most of them, the best candidate it could find did not even look like a job title.

**A restaurant site.** After the heavy redesign, the system found the phone number again on all 100 pages, and the restaurant's name on none. It refused all 100. On 26 of those pages, the best candidate did not even look like a restaurant name. 100 missing names is a problem a person notices on the first day. 100 wrong names might not be noticed at all.

## Could it rebuild the rules?

Finding a field on pages it has already seen is half the job. New pages need a new rule.

![Stacked bars for step 2. Medium redesign, 39 broken rules: 21 rebuilt rules proposed, 5 refused, 13 not attempted. Heavy redesign, 50 broken rules: 25 proposed, 8 refused, 17 not attempted.](/assets/images/machines_that_read_the_web/05/rebuilt_rules.png)

- **Medium redesign:** of 39 broken rules, 21 rebuilt rules passed the test and were proposed, 5 were refused, and 13 were not attempted.
- **Heavy redesign:** of 50 broken rules, 25 were proposed, 8 refused, and 17 not attempted.
- **Not attempted** means fields that hold several values, and layouts with too few pages to test a new rule on.
- **Left for the model:** 7 fields after the medium redesign, and 13 after the heavy one, were ones step 1 could not fully fix.

The refusals were the interesting part.

Ex: On an NBA player site, step 1 found the player's height and weight again on all 68 pages. But the one rule rebuilt from those finds gave back the right old values on only about 37% of the other pages. So it was refused. A movie site's rating field went the same way: found on every page, but the rebuilt rule agreed on fewer than half of the other pages.

Finding a field on each page, one at a time, is much easier than writing one rule that finds it on every page. For fields like these, the pages the system has already seen are healed, and new pages wait for the next step or for a person.

## Why fix the rule instead of retraining a model?

A common answer to "websites change" is to train a model that is robust to change: show it many versions of many sites, and hope the next redesign looks like something it has seen. I don't believe that is the way, for three reasons:

- **You can't see what it learned.** When it fails on a redesign, there is no single thing to open and fix.
- **Retraining changes everything at once.** One broken field means another round of training, and a new model that has to earn trust again on every field, including the ones that never broke.
- **You can't ask it where it looked.** It gives you a value, not a place on the page.

Healing in my system is the opposite. It is small, visible and controlled:

- **Small:** it touches only the fields that broke.
- **Visible:** for every page it heals, you can see which element it found and what it matched.
- **Controlled:** the repaired rule is a selector you can read, and it goes live only when a person approves it (Part 6).

## What surprised me?

**1. Nothing found again was wrong, and I don't fully trust that.**

6,215 values found again, and every one matched. But in my simulation, the text on each page stayed exactly the same, and only the structure changed. On a real site, a price can change on the same day as the redesign. That makes finding the field again harder, and I expect real numbers to be lower.

**2. Refusing is a big part of the job.**

After the heavy redesign, the system refused 343 values. Each one is a missing value that someone can see. That fits Part 3: a field that says "I don't know" is worth more than a field that is confidently wrong.

**3. Finding is easier than generalising.**

Before measuring, I thought the hard part would be finding the field again. It wasn't. The hard part was turning those finds into one rule that works on pages the system has never seen.

## Limitations

- **These are simulated redesigns,** and the text on each page never changes. Real redesigns are messier.
- **"Right" means it matches the old rule,** not the true answer. If the old rule was wrong, healing copies the mistake.
- **I did not measure the model step** here.
- **The simulation never renames element ids,** and real redesigns sometimes do.
- **Familiar sites.** These are the same 20 SWDE sites I used while building the system.
- **Nothing goes live without a person.** That is a choice I made on purpose, but it means a delay before a healed field is back in use.

## What's next?

A proposed fix waits for a person. What does that person see, and how do they decide? And how do you measure healing without fooling yourself? I made that mistake once myself.

Part 6 is about measuring healing honestly, and keeping a person in the loop.

Next: [Part 6: Trust, but Check: Measuring Healing Honestly, and Keeping a Person in the Loop](/measuring-healing-honestly/)

## References

- Renjith Nelson Joseph. "Beyond LLM-Based Test Automation: A Zero-Cost Self-Healing Approach Using DOM Accessibility Tree Extraction". arXiv:2603.20358, 2026. (Re-discovers only the locator that broke, without a model call, instead of asking a model to repair every failure.)
- Jagadeesh Chundru. "Agentic Compilation: Mitigating the LLM Rerun Crisis for Minimized-Inference-Cost Web Automation". arXiv:2604.09718, 2026. (Brings the model back only as an exception handler when a compiled plan stops working.)
- Yu Li and Bryce Wang. "XPath Agent: An Efficient XPath Programming Agent Based on LLM for Web Crawler". arXiv:2502.15688, 2024. (Checks a generated XPath on several pages and feeds what it got wrong back, instead of trusting it from one page.)
- Shicheng Liu et al. "SCRIBES: Web-Scale Script-Based Semi-Structured Data Extraction with Reinforcement Learning". arXiv:2510.01832, 2025. (Judges an extraction script by how well it agrees across pages: the same test a rebuilt rule must pass.)
- Wenhao Huang et al. "AutoScraper: A Progressive Understanding Web Agent for Web Scraper Generation". arXiv:2404.12753, 2024. (Judges a generated scraper by whether it works across a whole website, not just one page.)
- Bo Chen. "Making Failure Safe: A Constrained, Verifiable Agent Framework for Open-Web Data Collection". arXiv:2607.00035, 2026. (Argues that controlled, explicit failure beats silent success.)
- Qiang Hao, Rui Cai, Yanwei Pang and Lei Zhang. "From One Tree to a Forest: a Unified Solution for Structured Web Data Extraction". SIGIR 2011. (The SWDE benchmark.)

Thank you for being here.

Comment down your views. If you find any mistakes, I will update the blog. Do follow and share.

---

**Machines That Read the Web, the full series:**

1. [Compile Once, Read Forever: Teaching a System to Pull Data From Websites It Has Never Seen](/compile-once-read-forever/)
2. [Where Does This Value Live? Breaking a Web Page Into Chunks Before Reading It](/where-does-this-value-live/)
3. [A Rule That Works Once Isn't a Rule: Testing, Trusting and Refusing](/a-rule-that-works-once/)
4. [Websites Change: Noticing When a Rule Has Quietly Broken](/websites-change/)
5. **Finding It Again: How Rules Heal Themselves After a Redesign** (you are here)
6. [Trust, but Check: Measuring Healing Honestly, and Keeping a Person in the Loop](/measuring-healing-honestly/)
7. [From Extractor to Web Agent: Understanding Any Website](/from-extractor-to-web-agent/)
