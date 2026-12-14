---
title: "Trust, but Check: Measuring Healing Honestly, and Keeping a Person in the Loop"
date: 2026-12-14 14:06:00 +0530
excerpt: |
  <img src="/assets/images/machines_that_read_the_web/06/banner.png" alt="Machines That Read the Web, part 6 of 7: Trust, but Check: Measuring Healing Honestly, and Keeping a Person in the Loop. A track of the seven parts: extraction (Learn, Chunk, Trust), self-healing (Notice, Heal, Check) and web agent (Agent), with part 6 highlighted." width="100%">

  **Part 6 of 7 · Machines That Read the Web.** In this post, I am going to explore two things: how to measure self-healing without fooling yourself, and why every fix my system proposes still waits for a person.
header:
  og_image: "/assets/images/machines_that_read_the_web/06/banner.png"
tags:
  - MLOps
  - Machine Learning
  - Data Science
  - LLM
  - Artificial Intelligence
---

<img src="/assets/images/machines_that_read_the_web/06/banner.png" alt="Machines That Read the Web, part 6 of 7: Trust, but Check: Measuring Healing Honestly, and Keeping a Person in the Loop. A track of the seven parts: extraction (Learn, Chunk, Trust), self-healing (Notice, Heal, Check) and web agent (Agent), with part 6 highlighted." width="100%">

*Part 6 of 7 in "Machines That Read the Web"*

---

In this post, I am going to explore two things: how to measure self-healing without fooling yourself, and why every fix my system proposes still waits for a person.

If you haven't read them yet, I suggest you read Parts 1 to 5 first ([Part 1](/compile-once-read-forever/), [Part 2](/where-does-this-value-live/), [Part 3](/a-rule-that-works-once/), [Part 4](/websites-change/), [Part 5](/finding-it-again/)). In short: my system learns rules for a website once, notices when a redesign breaks one, finds the field again, and proposes a repaired rule.

Part 5 ended with a very good number: thousands of values found again, and not one of them wrong. This post is about why I don't take that number at face value, the mistakes I made while getting there, and who gets the final say.

In this post, I will cover:

- Why healing numbers are easy to get wrong
- Three questions to ask of any healing number
- Five mistakes I made, and what each one taught me
- Why a person approves every fix
- What that person sees, and how much of their time it takes
- Why all of this comes back to control, visibility and observability
- What surprised me, and the limitations

## Why are healing numbers easy to get wrong?

Healing grades its own homework.

After a real redesign, nobody has labelled the new pages. There is no answer key. So to measure healing, you have to compare it against something else: the old rule, a simulated redesign, a few pages you checked by hand. Whatever you choose shapes the number.

Ex: A student who marks their own exam can get 100%. That doesn't mean they know the subject. It depends on whose answers they marked it against.

Few things make this worse:

- **Wrong answers look like right answers.** A healed price of "₹1,599" looks just as good as "₹799", even when it belongs to a different field.
- **Refusals hide.** A system that refuses often can show very few wrong values.
- **None of these mistakes raise an error.** The code runs, the report looks clean, and the number is wrong.

## What should you ask of any healing number?

Before I trust a healing score, mine or anyone else's, I ask three questions:

![Three questions to ask of any healing number. One: what counts as broken? My answer: a page counts only if the rule gave a valid value there before the redesign, and none after it. Two: right compared to what? My answer: what the old rule said, so a healed copy of the old rule's mistake still counts as right. Three: what did refusing cost? My answer: 343 values refused after the heavy redesign, 9.3% of the broken values.](/assets/images/machines_that_read_the_web/06/three_questions.png)

1. **What counts as broken?** This decides how many values there are to heal. Count the wrong things and the score moves, even though the system did not change.
2. **Right compared to what?** The true answer and the old rule's answer are not the same thing. Part 5 compared with the old rule.
3. **What did refusing cost?** Every refusal is a value nobody gets. A score should say how many.

The pseudocode in this post is simplified to show the idea, not my actual code. The three questions, written as a measurement:

```python
broken = found_right = found_wrong = refused = 0
for page, field in page_field_pairs:
    old_value = run_rule(field.rule, page.before)
    if not is_valid(old_value, field.kind):
        continue                              # Q1: never had a value, so it cannot break
    if is_valid(run_rule(field.rule, page.after), field.kind):
        continue                              # still works, nothing to heal
    broken += 1

    healed = find_again(field, page.before, page.after)
    if healed is None:
        refused += 1                          # Q3: count what refusing cost
    elif healed == old_value:                 # Q2: right compared to the OLD RULE,
        found_right += 1                      #     not to the true answer
    else:
        found_wrong += 1
```

I learned each of these the hard way. Here is how.

## What mistakes did I make?

### 1. I counted fields that were never there

Some fields are optional. A job page may or may not show a salary. A car page may or may not show a discount.

In an early version of my measurement, a rule that returned nothing before the redesign and nothing after it was counted as broken. But nothing had broken. The field was simply not on that page.

On the 20 SWDE sites, that added **298 page-field pairs** that were reported as broken, and none of them had ever had a value.

**The fix:** a page counts as broken only if the rule gave a valid value there before the redesign. That is my answer to question 1.

### 2. I borrowed another page's "before"

To find a field again, the system needs a description of what it looked like before (Part 5). An early version took that description from one sample page and used it for every page of the layout.

That sounds harmless. Pages of the same layout look alike. But they are not identical, and on the other pages, a different field sometimes fitted the borrowed description better.

![Five synthetic pages of a car site. In the earlier version, every page is compared with page 1's description, and on pages 2 to 5 the system picks the wrong field. Now each page is compared with its own earlier copy, and all five pick the market price. In the real result on an SWDE car site, the earlier version picked the wrong field on 4 of 5 pages.](/assets/images/machines_that_read_the_web/06/borrowed_before.png)

On an SWDE car site, the earlier version picked the wrong field on **4 of 5 pages**. On one page, there was no market price at all, and it still returned one.

The part that taught me the most: a second approach, written separately and scored differently, made the very same wrong pick. So the problem was not how I scored candidates. It was what I compared them with.

**The fix:** each page is compared with its own earlier copy. A page that had no value before is not healed at all.

### 3. I found the right element and read the wrong value

On a book page, healing found exactly the right element for the ISBN. Then it read all of the element's text, and returned:

```
ISBN9781845966546
```

The rule had always returned `9781845966546`. If you score healing by "did it find the right element?", this counts as a success. The value is still wrong.

**The fix:** after finding the element, read the value the same way the old rule read it. And score values, not elements.

### 4. I trusted shaky matches

In an earlier version, after the heavy redesign, some values came from one particular kind of low-confidence match. There were 98 of them. 25 were wrong. And every wrong value in that whole run came from this one kind.

![Two stacked bars. Before: 98 shaky matches were used, 73 right and 25 wrong. After: the same 98 are refused. Refusing them gave up 73 right values to remove 25 wrong ones.](/assets/images/machines_that_read_the_web/06/shaky_matches.png)

**The fix:** refuse that kind of match. That gave up 73 right values to remove 25 wrong ones. I think that is the right trade: a missing value is noticed on the first day, and a wrong one might never be.

But be careful with what this means. The "zero wrong" result in Part 5 was measured **after** this fix, on the **same 20 sites** where I found the problem. That is not an independent test. It tells you the fix worked where I looked. It does not tell you how it will do on sites I have never seen.

### 5. I built a clever step that made things worse

At one point, I added an extra step. When a page could not be healed, the system borrowed the best match found on any other page of the site, and applied it across the site.

It sounded like a good idea. So I tested it on its own, against the true answers, on about 300 real SWDE car pages:

- It rescued **0** pages that the earlier steps had got wrong.
- It broke **1** page that the earlier steps had got right.
- Worse, it could take a page the system had honestly marked "not sure", and turn it into a confident wrong answer. On one car site, it mixed up two prices that sit close together: the MSRP and the invoice price.

**The fix:** I removed it. Removing a step is a perfectly good result of measuring it.

One more trap is worth knowing, for rules written by a model. A rule that contains the answer itself, something like "find the text ₹799", works perfectly on the page it was written from and fails on every other page. If you test it only on that page, it looks perfect. My system rejects such rules before it tests them at all.

## Why does a person approve every fix?

My system never changes a live rule by itself. Every repaired rule is a proposal, and it goes live only when a person approves it.

That is a deliberate choice, for three reasons:

- **The tests check against the old rule.** If the old rule was quietly wrong, every test passes and the mistake carries on. A person can catch what the old rule never knew.
- **A rule affects every future page.** One bad approval puts wrong values on thousands of pages. That is worth a few seconds of a person's time.
- **It is one decision per field, not per page.** That keeps the person's job small.

Let's say Kavya looks after the data from Sneha's job site. On Monday morning, after Friday's redesign, she opens the approval queue:

![A synthetic approval queue entry for the company field on Sneha's job site. The old rule span.company-name returns nothing. The proposed rule span.sc-q41zd was rebuilt from the elements found again, with no model. Tested on other pages, it gave back the old value on 47 of 48. Four sample pages show the value before the redesign and the proposed rule's value after: three match, one returns nothing. Buttons: Approve or Reject. If rejected, the old rule stays and the field stays on the watch list.](/assets/images/machines_that_read_the_web/06/approval_card.png)

For each proposed fix, she sees:

- **Which field broke**, and on which layout.
- **The old rule and the proposed rule**, and whether the new one was rebuilt with no model or written by the model.
- **How it was tested:** on how many other pages it gave back the old value.
- **A few sample pages,** with the value before the redesign next to the proposed rule's value after it.

Then she approves or rejects it. If she rejects it, nothing changes: the old rule stays, and the field stays on the watch list.

In pseudocode, the rule that matters is that only a person's decision changes what is live:

```python
def what_goes_live(field, current_rule, proposal, decision_by_person):
    if proposal is None:
        return current_rule
    if decision_by_person == "approve":
        return proposal.rule                  # the old rule is kept beside it, for the record
    return current_rule                       # rejected or not decided yet: nothing changes
```

There is no branch where the code approves something by itself.

Ex: The new rule above points at `sc-q41zd`, a generated class name. Kavya might notice that it could change again on the next build. She can still approve it, knowing that if it breaks, the same cycle runs again.

How much of her time does this take? On the simulated redesigns from Parts 4 and 5:

- **Medium redesign:** 2,972 broken values, across 39 broken rules, came down to **21 proposals** to review.
- **Heavy redesign:** 3,703 broken values, across 50 broken rules, came down to **25 proposals**.

That is for all 20 sites together. These are rebuilt rules only: I did not run the model step here, so fields it would handle could add a few more. Still, nobody looks at thousands of values. They look at a couple of dozen decisions.

## Why is any of this possible?

Every mistake in this post was found the same way: by looking at a value, on a page, and asking where it came from. That is only possible because the system shows its work. Every value has a rule, every rule has a place on the page, and every decision has a reason.

That is the thread through this whole series. I don't think the answer to reading the web is a bigger model, or a model trained with more reinforcement learning. I think it is a system that gives you:

- **Control:** you decide what is trusted, what is fixed, and what goes live.
- **Visibility:** you can see exactly what was read, and where on the page it came from.
- **Observability:** you can watch every field, every day, and see when and why something changes.

A model is part of that system. It helps write rules and repair them. But it is not the system.

## What surprised me?

**1. My mistakes were quiet.**

Not one of them crashed or raised an error. Each one produced a clean report with a believable number. That is why I read examples, page by page, and not just the summary numbers.

**2. Two different approaches made the same mistake.**

When the second approach picked the same wrong field as the first, I knew the problem was in the setup, not the code. It is a cheap and useful test: build it twice, differently, and see whether both are wrong in the same way.

**3. Taking things out helped.**

The step that borrowed answers from other pages sounded clever. It made things worse. Some of the best changes I made were removals.

## Limitations

- **Most of this evidence comes from the same 20 SWDE sites,** and I found and fixed the mistakes on those same sites. The results after the fixes are not an independent test.
- **I have not measured the approval step with real people.** How long a review takes, and how often a person would reject a proposal, is not measured here.
- **The redesigns are simulated,** and the model step was not measured (Part 5).
- **The person can only judge what they are shown.** If the sample pages all look fine, a rare wrong value can still slip through.

## What's next?

So far, my system does one job: read the same fields from pages that look alike, and keep reading them as the site changes.

But the pieces underneath are more general than that. Breaking a page into chunks, naming what each chunk is for, knowing exactly where every value lives, and keeping a person in control: together, they are a way to do targeted extraction on almost any page, reading only the part you care about.

In the last part, I will step back. What would it take to go from an extractor that reads fields to an agent that understands any website: what a page is for, what you can do on it, and where everything is?

Next: [Part 7: From Extractor to Web Agent: Understanding Any Website](/from-extractor-to-web-agent/)

## References

- Bo Chen. "Making Failure Safe: A Constrained, Verifiable Agent Framework for Open-Web Data Collection". arXiv:2607.00035, 2026. (Argues that controlled, explicit failure beats silent success, and checks every result before accepting it.)
- Soyeon Kim et al. "NEXT-EVAL: Next Evaluation of Traditional and LLM Web Data Record Extraction". arXiv:2505.17125, 2025. (Treats hallucinated values as their own metric when evaluating web extraction, instead of hiding them inside one score.)
- Seungbin Yang et al. "LiveWeb-IE: A Benchmark For Online Web Information Extraction". ICLR 2026. (Shows that results on frozen benchmark snapshots can overstate how well a system does on the live web.)
- Shicheng Liu et al. "SCRIBES: Web-Scale Script-Based Semi-Structured Data Extraction with Reinforcement Learning". arXiv:2510.01832, 2025. (Faces the same problem of judging extraction without human labels, and uses agreement across pages as the signal.)
- Renjith Nelson Joseph. "Beyond LLM-Based Test Automation: A Zero-Cost Self-Healing Approach Using DOM Accessibility Tree Extraction". arXiv:2603.20358, 2026. (Demonstrates self-healing on deliberately injected broken locators: the same simulate-then-measure approach, with the same limits.)
- Qiang Hao, Rui Cai, Yanwei Pang and Lei Zhang. "From One Tree to a Forest: a Unified Solution for Structured Web Data Extraction". SIGIR 2011. (The SWDE benchmark.)

Thank you for being here.

Comment down your views. If you find any mistakes, I will update the blog. Do follow and share.

---

**Machines That Read the Web, the full series:**

1. [Compile Once, Read Forever: Teaching a System to Pull Data From Websites It Has Never Seen](/compile-once-read-forever/)
2. [Where Does This Value Live? Breaking a Web Page Into Chunks Before Reading It](/where-does-this-value-live/)
3. [A Rule That Works Once Isn't a Rule: Testing, Trusting and Refusing](/a-rule-that-works-once/)
4. [Websites Change: Noticing When a Rule Has Quietly Broken](/websites-change/)
5. [Finding It Again: How Rules Heal Themselves After a Redesign](/finding-it-again/)
6. **Trust, but Check: Measuring Healing Honestly, and Keeping a Person in the Loop** (you are here)
7. [From Extractor to Web Agent: Understanding Any Website](/from-extractor-to-web-agent/)
