---
layout: research-post
title: "Scaling Diffusion Reinforcement Learning: Observations, Insights, and Recipes"
title_zh: "Scaling Diffusion Reinforcement Learning: Observations, Insights, and Recipes"
title_en: "Scaling Diffusion Reinforcement Learning: Observations, Insights, and Recipes"
description: Observations, insights, and recipes for scaling diffusion reinforcement learning.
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
date: '2026-12-16 12:00:00 +0800'
doi: '10.5281/zenodo.25287949'
description_en: Observations, insights, and recipes for scaling diffusion reinforcement learning.
image: "/assets/blog/diffusion-rl/force_overview.png"
bibtex: |
  @misc{wan2026scalingdiffusionrl,
    author = {Zhenglin Wan},
    title = {Scaling Diffusion Reinforcement Learning: Observations, Insights, and Recipes},
    year = {2026},
    publisher = {Zenodo},
    version = {1.1},
    doi = {10.5281/zenodo.25287949},
    url = {https://vanzll.github.io/blog/diffusion-rl/}
  }
paper_arxiv: "2612.26994"
paper_bibtex: |
  @misc{wan2026superchargingvisualgenerationobservations,
    title={Supercharging Visual Generation: Observations, Insights, and Recipes for Scaling Diffusion Reinforcement Learning},
    author={Zhenglin Wan and Jiayu Chen and Weijia Mao and Pengfei Zhou and Wangbo Zhao and Fangyuan Kong and Pengfei Wan and Kun Gai and Yang You},
    year={2026},
    eprint={2612.26994},
    archivePrefix={arXiv},
    primaryClass={cs.LG},
    url={https://arxiv.org/abs/2612.26994},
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
