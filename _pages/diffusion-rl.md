---
layout: research-post
title: 'Understanding Policy Optimization in Continuous-Space Generative Processes:
  Phenomena, Insights, and Recipes'
title_zh: 理解连续空间生成过程中的策略优化：现象、洞察与配方
title_en: 'Understanding Policy Optimization in Continuous-Space Generative Processes:
  Phenomena, Insights, and Recipes'
description: 'From output-space forces to shared-parameter updates: understanding
  the efficiency and stability of diffusion RL.'
permalink: "/blog/diffusion-rl/"
lang: en
bilingual: true
draft: false
math: true
byline_suffix: " and his collaborators at Kling AI"
license_url: https://creativecommons.org/licenses/by/4.0/
authors:
- name: Zhenglin Wan
  url: "/"
toc:
- id: target
  title: 核心心智模型
  title_en: A shared mental model
- id: reverse
  title: 理解 Reverse RL
  title_en: Understanding reverse RL
- id: forward
  title: 理解 Forward RL
  title_en: Understanding forward RL
- id: recipes
  title: 调参案例
  title_en: Tuning case studies
unlisted: false
sitemap: true
date: '2026-12-15 12:00:00 +0800'
doi: '10.5281/zenodo.25273319'
description_en: 'From output-space forces to shared-parameter updates: understanding
  the efficiency and stability of diffusion RL.'
image: "/assets/blog/diffusion-rl/force_overview.png"
bibtex: |
  @misc{wan2026continuousgenerativepolicy,
    author = {Zhenglin Wan},
    title = {Understanding Policy Optimization in Continuous-Time Generative Processes: Phenomena, Insights, and Recipes},
    year = {2026},
    publisher = {Zenodo},
    version = {1.0},
    doi = {10.5281/zenodo.25273319},
    url = {https://vanzll.github.io/blog/diffusion-rl/}
  }
---
<div data-language-panel="zh" lang="zh-CN" hidden>
{% capture chinese %}{% include research-notes/diffusion-rl.zh.md %}{% endcapture %}
{{ chinese | markdownify }}
</div>
<div data-language-panel="en" lang="en">
{% capture english %}{% include research-notes/diffusion-rl.en.md %}{% endcapture %}
{{ english | markdownify }}
</div>
