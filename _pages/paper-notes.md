---
layout: archive
title: "Paper notes"
permalink: /paper-notes/
excerpt: "Short summaries of research papers I have read: CLIP, DINOv2, MarkupLM, ImageBind, TryOnDiffusion and more."
author_profile: true
redirect_from:
  - /cv/
  - /talks/
  - /portfolio/
---

Short notes on papers I read in 2023, mostly on vision and multimodal models.

{% include base_path %}

<ul>{% assign sorted_talks = site.talks | sort: 'date' | reverse %}
  {% for post in sorted_talks %}
    {% include archive-single-talk-cv.html %}
    <p>{{ post.excerpt | markdownify }}</p>
    {% if post.image %}
      <img src="{{ post.image }}" alt="Image for {{ post.title }}" style="max-width: 200px;">
    {% endif %}
  {% endfor %}
</ul>
