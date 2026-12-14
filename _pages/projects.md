---
permalink: /projects/
title: "Projects"
excerpt: "Open-source work: graph memory for browser agents, toxic-flow detection for multi-agent MCP setups, DINOv2 and CLIP image retrieval."
author_profile: true
redirect_from:
  - /projects
---

Things I have built in the open. Work I did for employers and clients is on the [Work](/work/) page.

## Agents

### [PathMemory](https://github.com/purnasai/pathmemory) · 2026
Browser agents that remember how to navigate, and find another route when a link disappears. Learned browser steps are stored as a graph in FalkorDB; when a familiar link is missing, PathMemory joins steps from separate past runs into a new route and checks each landing page during replay. Remembered navigation runs without extra model calls.
[Code](https://github.com/purnasai/pathmemory) · [3-minute demo](https://youtu.be/H7FJTGAeLQ4) · [Build story](https://purnasaigudikandula.medium.com/the-day-my-browser-agent-lost-a-link-and-a-graph-found-another-way-49c22b8b8b69)

### [ToxicFlow](https://github.com/purnasai/toxicflow) · 2026
Finds where a multi-agent MCP setup lets untrusted content steer one agent into reading private data and another into sending it out. It then searches for the least disruptive configuration change that closes every such path, and when no safe change exists, a runtime gate blocks the calls that would complete a leak. Built for the WeMakeDevs × FalkorDB Graph Hacks.
[Code](https://github.com/purnasai/toxicflow)

## Computer vision

### [DINOv2: classification, retrieval and visualisation](https://github.com/purnasai/Dino_V2) · 2023 · ★ 200+
DINOv2 features used for image classification (compared with ResNets), PCA feature visualisation as in the paper, and image search with FAISS.
[Code](https://github.com/purnasai/Dino_V2) · [Write-up](/DinoV2-Image-Classification,-Retrieval,-Visualization,-and-Paper-Review/)

### [CLIP image retrieval](https://github.com/purnasai/CLIP_Image_Retrieval) · 2023
Image search with CLIP, using an image or a text query, plus a script that sorts unorganised images into folders.
[Code](https://github.com/purnasai/CLIP_Image_Retrieval)

### [Image copy detection with contextual hash embedding](https://github.com/purnasai/Image-Copy-Detection-with-Contextual-Hash-Embedding) · 2020
An unofficial implementation of a paper on detecting copied images on the web, using ORB features in place of the patented SURF.
[Code](https://github.com/purnasai/Image-Copy-Detection-with-Contextual-Hash-Embedding)

## Notes and learning

- [Paper notes](/paper-notes/): short summaries of papers I have read, such as CLIP, DINOv2, MarkupLM and ImageBind.
- [sAI Vault](https://purnasai.github.io/sAI_Vault/): my learning notes in one place.
