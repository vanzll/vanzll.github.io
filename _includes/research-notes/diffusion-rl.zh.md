<p><em>这篇 blog 和我们的论文《<a href="https://arxiv.org/abs/2612.26994">Supercharging Visual Generation: Observations, Insights, and Recipes for Scaling Diffusion Reinforcement Learning</a>》讲的是同一组实验和洞见。这里我们侧重讲实验背后的直觉，以及这些直觉在实践中怎么用。更详细的公式推导和实验设置可以看论文。</em></p>

<p>这篇 blog 关注 diffusion / flow-matching models：以视觉生成为场景，理解这类连续时间生成模型的策略优化，探索高效、稳定的训练配方 （下文把这类基于奖励的优化统称为 <strong>Diffusion RL）</strong>。从奖励信号怎样变成模型更新出发，常见方法可以分成三类：</p>

<ol><li><strong>基于反向过程的 RL</strong>，如 <a href="https://arxiv.org/abs/2505.05470">Flow-GRPO</a>：把去噪过程看成一串 action，用生成结果的 reward 来指导这些 action 的策略更新。</li><li><strong>基于前向过程的 RL</strong>，如 <a href="https://arxiv.org/abs/2509.16117">DiffusionNFT</a>：给生成结果打分，再对它们加噪，把奖励反馈转成前向过程上的回归训练。</li><li><strong>通过奖励模型反传梯度</strong>，如 <a href="https://arxiv.org/abs/2304.05977">ReFL</a>：让奖励梯度穿过生成过程，直接指导模型更新。</li></ol>

<p>前两类通常只需要奖励模型给出分数，不要求它可微，可适用于更多场景（比如Gemini 3.1 Pro这种API reward model）；第三类需要沿奖励计算路径反传梯度 （只适用于自己训练的或者开源的reward model）。<strong><span>本文聚焦前两类问题，以及结合前向和反向范式的范式（如<a href="https://arxiv.org/abs/2610.12572">DiffusionART</a>，也就是我之前的工作），洞悉它们的精神，以及局限。</span> 在全文开始之前， 先精炼总结一下本文旨在传达的洞见， 希望能够启发未来的学术研究或者业界落地应用：</strong></p>

<div hidden="hidden" data-box-start="takeaways"></div>

<blockquote id="zh-takeaways"><strong>核心 Insight 一览</strong></blockquote>

<p><strong>一、连续空间策略优化的心智模型</strong></p>

<ol start="1">
<li>Signed MSE 是连续空间策略优化的通用训练接口：MSE target 提供的是一股力，而非真正希望拟合到达的终点。这股力的作用只有提供梯度的方向和尺度。 <a href="#zh-target">§1</a></li>
<li>单样本梯度响应率最能体现不同算法产生的力之间的差异。 <a href="#zh-three-layer-probe">§4.2</a></li>
<li>力和梯度都是矢量，既可以相加，也可以分解。这对分析算法行为有很大帮助。 <a href="#zh-detail-1">§1.1</a></li>
<li>相对尺度决定了不同力如何竞争，也决定了合力的方向，而影响算法行为的关键是合力的方向，而非大小。 <a href="#zh-detail-2">§1.2</a></li>
<li>调节相互竞争的力（比如调 KL 系数）时，应该比较它们各自的聚合梯度，而不是力的大小或 Loss 数值。因为不同方向的力激起的梯度可以差几个量级。这是连续空间 RL 区别于离散空间 RL的特点。 <a href="#zh-kl-match">§4.2</a></li>
</ol>

<p><strong>二、Reverse RL：信用分配与 Timestep Selection</strong></p>

<ol start="6">
<li>去噪 MDP 是一个特殊的 MDP：去噪时间步能够为我们提供关于 Prompt-group Baseline 估计误差的先验，而这个误差直接影响信用分配的准确性。 <a href="#zh-detail-5">§2.3</a></li>
<li>得益于参数共享，只训练少数时间步，也可以让其他所有时间步受益。 <a href="#zh-gate-transfer">§2.4</a></li>
<li>Flow-GRPO-Fast 利用这一先验，在 Action Credit 更明确的位置训练，让 Reward-improving Gradient 在聚合梯度中占据更大的份额，并通过参数共享将训练收益传递到所有时间步，从而系统性地提高训练效率。 <a href="#zh-detail-7">§2.5</a></li>
<li>Flow-GRPO-Fast 对训练时间步的选择非常敏感，尤其是在视频任务中。如果不手动调参，Reward 往往不会上升。 <a href="#zh-video-window">§2.5</a></li>
</ol>

<p><strong>三、Forward RL：Endpoint Regression、双分支与恢复力</strong></p>

<ol start="10">
<li>Forward RL 将预训练 Loss 与重要性采样相结合，来拟合经过 Reward Tilt 的 Endpoint 分布。 <a href="#zh-detail-8">§3.1</a></li>
<li>这一目标不可避免地引入了一个前向–反向一致性力（Consistency Force），在 post-train 场景下，仅这一股力就可以导致 Reward 崩溃。 <a href="#zh-nft-demystifying">§3.2</a></li>
<li>DiffusionNFT 的正负双分支和 Reward Centering 有助于在跨样本聚合时抵消这股力，但由于每个 state 下重要性采样的归一化因子很难估计，我们很难在每个 state 上将这股力完全抵消。 <a href="#zh-detail-9">§3.2.1</a>、<a href="#zh-nft-centering">§3.2.2</a></li>
<li>线性重新加噪可能导致训练和推理时的 state 分布不一致。 <a href="#zh-state-mismatch">§3.3.3</a></li>
<li>在合理的 Loss 设计下，连续空间中 Off-policy 和 On-policy RL 最本质的区别是恢复力（Restoration），即将模型拉回 Old Policy 的力。 <a href="#zh-nft-restoration-role">§3.2.3</a></li>
<li>恢复力既会抵消危险梯度，也会抵消 Reward-improving Gradient，因此它可以稳定训练，却也可能减慢学习速度。 <a href="#zh-force-competition-role">§4.1</a></li>
</ol>

<p><strong>四、Mixed Forward-Reverse RL</strong></p>

<ol start="16">
<li>DiffusionART 在梯度聚合之前就消除了一致性力，代价是在 guidance 中引入了条件分布与边际分布之间的偏差（Conditional–Marginal Bias）。 <a href="#zh-nft-art-tradeoff">§3.3.3</a></li>
<li>每轮 Rollout 进行两次更新，可以引入一股在单样本梯度响应率和模型漂移（Drift）两方面都能自适应的恢复力，从而在无需调节 EMA 恢复强度的情况下，显著减弱这一偏差的影响。 <a href="#zh-restoration-rescue">§3.3.2</a></li>
<li>模型越偏离线性重新加噪所要求的前向一致性，Forward RL 就越可能破坏模型已有的能力。少步蒸馏后的模型就是一个很重要的例子。 <a href="#zh-few-step">§3.3.3</a></li>
</ol>

<div hidden="hidden" data-box-end="takeaways"></div>

<h2 id="zh-target" data-section-key="target">1. 连续生成过程 RL 的核心心智模型</h2>

<p><strong>所有前向与反向 Diffusion RL算法， 其训练接口都是带符号的MSE loss</strong>。一个 MSE 项的一头是 policy 的输出（通常是去噪速度场 <span class="math">\(v_\theta\)</span>），另一头是无梯度的目标速度场 target <span class="math">\(v_{\rm tgt}\)</span>。设D是输出元素数量（维度），带Diffusion RL 算法的 loss 与它提供的力可以表示为 <span class="math" data-equation="force">\(\ell=\frac{\lambda}{D}\|v_\theta-v_{\rm tgt}\|^2\); \(f=-\nabla_{v_\theta}\ell=\frac{2\lambda}{D}(v_{\rm tgt}-v_\theta)\)</span>。λ是算法决定的带正负符号的系数，λ &gt; 0 把输出拉向 target，λ &lt; 0 把输出推离 target。我们称这个 <span class="math">\(f\)</span> 为输出空间的力，这里的“力”就是 loss 对速度场的<strong>负梯度</strong>；不同Diffusion RL算法， 本质上是在三处的定义不同：1. <span class="math">\(v_\theta\)</span>所作用的状态s 2.  <span class="math">\(v_{\rm tgt}\)</span> 3. λ的值和符号。但相同的地方是：训练可以理解为各个中间 state 上力的聚合作用。</p>

<p><strong>Target 是梯度提供器，不是目的地。</strong> Flow matching 已经给过我们一个例子：同一个含噪 state 对应多个经过它的前向速度场，MSE 的最优预测是它们的条件均值（<a href="https://arxiv.org/abs/2210.02747">Flow Matching</a>），不可能同时到达每个 target。Post-training 构造的 target 也不必是我们最终想要的速度场；它只负责提供改善 reward 的“力”的大小和方向， 并体现在梯度上。</p>

<blockquote><strong>Insight：MSE 是 Diffusion RL 的通用训练接口，MSE target 提供梯度的大小和方向。</strong> 分析训练时，看 target 提供了什么力（方向和大小），而不是把拟合它当成最终任务。</blockquote>

<details class="derivation">
<summary>Flow-GRPO 和 DiffusionNFT 的 MSE target 分别是什么？</summary>
<p><strong>Flow-GRPO：</strong>提高一个 action 的采样概率，怎么就变成了回归 velocity？在更新前，<a href="https://arxiv.org/abs/1707.06347">PPO</a> 的单步梯度和下面这个 signed MSE 的梯度相同：</p>
<div class="math">
\[
\left.\nabla_\theta\ell^{\rm PPO}_{i,k}\right|_{\theta_{\rm old}}
=\left.\nabla_\theta\!\left[
 A_iw_k\left\|v_\theta(s_{i,k})-
 \underbrace{\left(v_{\rm old}(s_{i,k})+
 \frac{a_{i,k}-\mu_{\rm old}(s_{i,k})}{\delta_k b_{t_k}}\right)}_{\text{target}}\right\|^2\right]\right|_{\theta_{\rm old}}.
\]
</div>
<p>从 old 的预测出发，把采样 action 偏离均值的那一截换算回 velocity，就得到了 target。<span class="math">\(A_i\)</span> 的正负决定拉近还是推远，<a href="#eq-zh-reverse-mse">时步权重</a> <span class="math">\(w_k=\delta_k b_{t_k}^2/(2\sigma_{t_k}^2)\)</span> 决定这一步有多大分量。</p>
<p><strong>DiffusionNFT：</strong>把正负两个分支合起来，还是一个 MSE。这次 reward 直接参与构造 target：</p>
<div class="math">
\[
\ell_{\rm NFT}=\beta^2\left\|v_\theta-
\underbrace{\left(v_{\rm old}+\frac{2r-1}{\beta}(u-v_{\rm old})\right)}_{\text{target}}\right\|^2+C.
\]
</div>
<p>这里 <span class="math">\(u=x_0-\epsilon\)</span> 是预训练用的 target，<span class="math">\(r\)</span> 是由 reward 得到的 goodness，<span class="math">\(C\)</span> 与模型参数无关。具体怎么算，留到<a href="#zh-nft-objective-equivalence">前向 RL</a> 再看。</p>
</details>

<h3 id="zh-detail-1">1.1 从各个 state 的力，到共享参数的合力： 三量两率心智模型</h3>

<p>从各个state的力到共享参数的合力，中间有三层：<strong>输出力 → 单样本参数梯度 → 跨 state 梯度聚合</strong>。固定模型与训练状态 <span class="math">\(s_i\)</span>（包括 prompt、latent 和 timestep），记 <span class="math">\(J_i\)</span> 为输出对参数的 Jacobian，<span class="math">\(f_i\)</span> 为输出空间的力，<span class="math">\(g_i\)</span> 为参数空间的梯度：</p>

<div class="math" data-equation="chain">
\[
\begin{aligned}
J_i &= \frac{\partial v_\theta(s_i)}{\partial\theta},\\
f_i\;&\longrightarrow\;g_i=J_i^\top f_i
\;\longrightarrow\;\bar g=\frac{1}{N}\sum_{i=1}^{N}g_i.
\end{aligned}
\]
</div>

<p>N 是样本数。在同一模型和同一批状态上，梯度 <span class="math">\(g\)</span> 的聚合可以被理解为 <strong>向量和， 同理，也可以使用向量分解的心智模型，把一个力分解成多个component， 来分析多个力聚合的时候，有哪些成分（component）会抵消， 哪些成分不会相互抵消</strong>。</p>

<p>同时，一个state上很大的输出力，经过 Jacobian 可能只留下很小的参数梯度（对应单样本响应率）；各样本的参数梯度聚合的时候， 模长不能直接相加， 因为它们有不同的方向，方向差异大的梯度可能抵消作用强（对应聚合保留率）（<a href="#zh-force-overview">图 1 上</a>）。</p>

<p>后面的实验会用到这三个“量”带来的两个“率”，从直觉上：单个 state 的响应率是它自己的梯度模长除以输出力模长，衡量作用到这个state上的力的梯度敏感度。聚合保留率衡量不同state上的同一个源头的力的梯度经过聚合求平均之后， 剩下了多少。</p>

<figure id="zh-force-overview" class="figure-compact" data-figure="force_overview"><img src="/assets/blog/diffusion-rl/force_overview.png" alt="图1：梯度映射、聚合与相对尺度" loading="lazy" width="2400" height="864"><figcaption>图1：梯度映射、聚合与相对尺度。上：输出力经 Jacobian 映射，再跨 state 聚合。下：整体缩放保持合力方向，相对加权改变方向；<span class="math">\(s=g_1+g_2\)</span>。分项力的相对尺度决定合力代表谁。</figcaption></figure>

<h3 id="zh-detail-2">1.2 相对尺度比绝对尺度更重要，因为它不会被优化器抹去</h3>

<p><strong>优化器和梯度裁剪处理的是聚合后的合力</strong>。合力的所有分项一起乘同一个正数，合力方向不变；只放大其中一项，通常会改变合力方向（<a href="#zh-force-overview">图 1 下</a>）。常用的现代优化器，如<a href="https://arxiv.org/abs/1711.05101">AdamW</a>和<a href="https://kellerjordan.github.io/posts/muon/">Muon</a>， 对整体尺度都近似不敏感， 所以如果给每一个分项 loss 都乘以同一个正数， 不会显著影响训练，但是梯度聚合前所有分项的相对尺度会通过改变合力方向，直接显著影响训练。</p>

<details class="derivation">
<summary>Adam / AdamW 的整体尺度近似不变性</summary>

<p>记第 n 次更新的聚合 loss 梯度为 <span class="math">\(h_n\)</span>。<a href="https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html">AdamW</a> 用它的一阶、二阶移动平均构造更新（所有乘除与平方都逐元素进行）：</p>

<div class="math" data-equation="adamw">
\[
\begin{aligned}
m_n&=\beta_1m_{n-1}+(1-\beta_1)h_n,\\
q_n&=\beta_2q_{n-1}+(1-\beta_2)h_n^2,\\
\theta_{n+1}&=(1-\eta_n\lambda_w)\theta_n
-\eta_n\frac{\widehat m_n}{\sqrt{\widehat q_n}+\epsilon}.
\end{aligned}
\]
</div>

<p>其中 <span class="math">\(\widehat m_n=m_n/(1-\beta_1^n)\)</span>、<span class="math">\(\widehat q_n=q_n/(1-\beta_2^n)\)</span> 是偏差修正，<span class="math">\(\eta_n\)</span> 是学习率，<span class="math">\(\lambda_w\)</span> 是独立的 weight decay。若整段梯度历史都乘同一个正数 c，一阶矩乘 c，二阶矩乘 c²，更新中的 <span class="math">\(c/\sqrt{c^2}\)</span> 就抵消了。这直觉上解释了整体尺度的近似不敏感；但 <span class="math">\(h_n\)</span> 是聚合后的梯度，而内部的梯度成分的占比是 AdamW 无法看到的。</p>

<p>具体地，从零矩状态出发，递推得到 <span class="math">\(m'_n=c m_n\)</span>、<span class="math">\(q'_n=c^2q_n\)</span>；偏差修正也保留这个关系。于是缩放后的更新比值为 <span class="math">\(\widehat m'_n/(\sqrt{\widehat q'_n}+\epsilon)=\widehat m_n/(\sqrt{\widehat q_n}+\epsilon/c)\)</span>。忽略 ε 时严格抵消；保留 ε 时近似成立。</p>

<p>Muon 对矩阵更新方向做近似正交化，也有类似的整体尺度不敏感性。</p>

</details>

<p>因此，<strong>参与 loss 的不同力，对总梯度的影响往往不同</strong>。许多强而不相关的方向，还会稀释一个有用方向在合力中的占比。</p>

<blockquote><strong>Insight：并不是每个力都对 reward 有用，而有用的力必须在合力中活下来，并且尽量在总梯度中占据主导。</strong> 分析 Diffusion RL，可以使用“向量分解与向量和”的心智模型，要看各个 state 上的 action 被怎样推拉、这些力怎样映射到参数，以及聚合之后谁主导、什么力成分被抵消。这是后文理解 Reverse RL、Forward RL、混合 Reverse-Forward RL 以及 ReFL 的共同起点。</blockquote>

<h2 id="zh-reverse" data-section-key="reverse">2. Reverse RL：为什么训练更少的 action，反而会系统性地学得更好？</h2>

<h3 id="zh-detail-3">2.1 Preliminary：Reverse-Process RL</h3>

<p><a href="https://arxiv.org/abs/2305.13301">DDPO</a> 把每一步去噪都看成一次决策，用终点 reward 更新整条轨迹上的策略。<a href="https://arxiv.org/abs/2305.16381">DPOK</a> 在策略梯度之外加上 KL 约束。后来，<a href="https://arxiv.org/abs/2505.05470">Flow-GRPO</a> 和 <a href="https://arxiv.org/abs/2505.07818">DanceGRPO</a> 把组内相对奖励引入生成过程，后者还用在了视频生成上。下面以 Flow-GRPO 为例。</p>

<p><strong>从确定的去噪，到可计算概率的 action。</strong> 全文规定 t=1 是噪声端，t=0 是数据端，去噪从 1 走向 0。为与前文“拉向生成目标”的方向一致，这里 <span class="math">\(v_\theta\)</span> 表示生成方向的速度；它与 <a href="https://arxiv.org/html/2505.05470v1#S4.SS2">Flow-GRPO 原文</a>沿加噪时间定义的速度差一个负号。令 r=1−t 为向前增长的生成时间。原来的 ODE 是确定的；Flow-GRPO 加入随机探索，同时修正漂移：</p>

<div class="math" data-equation="reverse-sde">
\[
\begin{aligned}
\mathrm d x_r^{\rm ODE}&=v_\theta(x_r,t,c)\,\mathrm d r,\\
\mathrm d x_r^{\rm SDE}&=\left[b_t v_\theta(x_r,t,c)-\frac{\sigma_t^2}{2t}x_r\right]\mathrm d r
+\sigma_t\,\mathrm d W_r,\\
b_t&=1+\frac{\sigma_t^2(1-t)}{2t}.
\end{aligned}
\]
</div>

<p>c 是 prompt，<span class="math">\(W_r\)</span> 是 Wiener 过程，<span class="math">\(\sigma_t\)</span> 控制探索强度；精确速度场下，这个连续时间 SDE 与 ODE 的边缘分布一致。第 k 个转移的噪声时间为 <span class="math">\(t_k\)</span>，步长 <span class="math">\(\delta_k=t_k-t_{k+1}>0\)</span>。Euler–Maruyama 离散化后，state <span class="math">\(s_{i,k}=(c,t_k,x_{i,k})\)</span> 的 action <span class="math">\(a_{i,k}=x_{i,k+1}\)</span> 就有高斯概率密度：</p>

<div class="math" data-equation="reverse-transition">
\[
\begin{aligned}
a_{i,k}&=\mu_\theta(s_{i,k})+\sigma_{t_k}\sqrt{\delta_k}\,\xi_{i,k},
\quad \xi_{i,k}\sim\mathcal N(0,I),\\
\mu_\theta(s_{i,k})&=x_{i,k}+\delta_k
\left[b_{t_k}v_\theta(s_{i,k})-\frac{\sigma_{t_k}^2}{2t_k}x_{i,k}\right],\\
\pi_\theta(a_{i,k}\mid s_{i,k})&=\mathcal N\!\left(\mu_\theta(s_{i,k}),\sigma_{t_k}^2\delta_k I\right).
\end{aligned}
\]
</div>

<p>以下只讨论 <span class="math">\(0&lt;t_k&lt;1\)</span>、<span class="math">\(\sigma_t>0\)</span> 的随机转移；确定性端点不能直接代入这个密度。固定采样出来的 state 和 action，对 D 维 action，log density 是：</p>

<div class="math" data-equation="reverse-density">
\[
\log\pi_\theta(a_{i,k}\mid s_{i,k})
=-\frac{D}{2}\log(2\pi\sigma_{t_k}^2\delta_k)
-\frac{\|a_{i,k}-\mu_\theta(s_{i,k})\|^2}{2\sigma_{t_k}^2\delta_k}.
\]
</div>

<p><strong>终点 reward 怎样训练每个 action？</strong> 同一 prompt 采样 G 条轨迹。终点 reward 在<a href="https://arxiv.org/abs/2402.03300">组内减均值、除标准差</a>，得到固定的 advantage <span class="math">\(A_i\)</span>，再用新旧策略的密度比构造 <a href="https://arxiv.org/abs/1707.06347">PPO</a> 裁剪 loss。G 是轨迹组大小，k 是时步编号，m 是训练时步数。这里先不展开参考策略正则项：</p>

<div class="math" data-equation="reverse-ppo">
\[
\begin{aligned}
\rho_{i,k}(\theta)&=\frac{\pi_\theta(a_{i,k}\mid s_{i,k})}
{\pi_{\rm old}(a_{i,k}\mid s_{i,k})},\\
L_{\rm policy}&=-\frac{1}{Gm}\sum_{i=1}^{G}\sum_{k\in\mathcal T}
\min\!\left(\rho_{i,k}A_i,\operatorname{clip}(\rho_{i,k},1-\varepsilon,1+\varepsilon)A_i\right).
\end{aligned}
\]
</div>

**写成 MSE，才能看清每个 action 提供的力。** 在 current=old、裁剪未生效的锚点，负的 advantage×log density 与 PPO loss 的梯度相同。把高斯均值代入，定义固定的 velocity target，便得到这个局部 MSE 梯度提供器：

<div class="math" data-equation="reverse-mse">
\[
\begin{aligned}
v^{\rm tgt}_{i,k}&=\frac{a_{i,k}-x_{i,k}
+\delta_k\sigma_{t_k}^2x_{i,k}/(2t_k)}{\delta_k b_{t_k}},\\
\ell^{\rm local}_{i,k}&=A_i w_k\|v_\theta(s_{i,k})-v^{\rm tgt}_{i,k}\|^2,
\quad w_k=\frac{\delta_k b_{t_k}^2}{2\sigma_{t_k}^2},\\
f_{i,k}&=-\nabla_{v_\theta}\ell^{\rm local}_{i,k}
=2A_iw_k(v^{\rm tgt}_{i,k}-v_\theta(s_{i,k})).
\end{aligned}
\]
</div>

<p>正 advantage 拉向采样 action 对应的 velocity target，负 advantage 推离它；<strong>力的相对尺度还乘着 <span class="math">\(w_k\)</span>，并不只是 advantage。</strong></p>

<h3 id="zh-detail-4">2.2 哪些action真正在控制更新？</h3>

<p>上面的 MSE 已经给出了线索：即使同一条轨迹的 <span class="math">\(A_i\)</span> 相同，不同 timestep 仍有不同的 <span class="math">\(w_k\)</span>、target 残差和 Jacobian。根据 <a href="#eq-zh-chain">梯度映射与聚合公式</a>，最终的合力取决于这些分项向量。我们直接测量谁在合力中留下了方向。</p>

<p>我们测了各训练denoising timestep的action的梯度模长，以及它与合力的 cosine。在一个 microbatch 的探针实验中，最后一个位置与合力的平均 cosine 为 0.948，第一个接近零。后期位置基本决定了合力方向（<a href="#zh-reverse-gradients">图 2</a>）。</p>

<figure id="zh-reverse-gradients" class="figure-compact" data-figure="reverse_gradients"><img src="/assets/blog/diffusion-rl/reverse_gradients_compact.png" alt="图2：逐位置梯度模长与合力方向" loading="lazy" width="2400" height="810"><figcaption>图2：逐位置梯度模长与合力方向。浅线为 43 次探针测量，粗线为均值；测量对象是第一个 microbatch 的梯度，cosine 相对于该 microbatch 的合力。位置 0 → 8 对应从高噪声到低噪声。</figcaption></figure>

<p>相邻位置的平均 cosine 只有 0.003，说明平均协同很弱。但更重要的现象是，早期方向虽然也被训练，合力却几乎没有沿着它们走。</p>

<blockquote><strong>Observation：覆盖不等于贡献。</strong> 训练一个 action，不保证它的方向有影响。在这组探针里，早期 action 也参与了训练，但后期梯度完全主导了合力。</blockquote>

<p><strong>分母给低噪声 action 更大的相对权重。</strong> Flow-GRPO 原文使用 <span class="math">\(\sigma_t=\alpha\sqrt{t/(1-t)}\)</span>，α 是固定探索系数。代入 <a href="#eq-zh-reverse-mse" data-equation-ref="reverse-mse">MSE 权重</a>：</p>

<div class="math" data-equation="reverse-weight">
\[
w_k=\frac{\delta_k(1+\alpha^2/2)^2}{2\alpha^2}\frac{1-t_k}{t_k}.
\]
</div>

<p>在 old policy 处、步长和 advantage 相同时，采样 target 到预测的典型距离正比于 <span class="math">\(\sigma_t\)</span>，而 <span class="math">\(w_k\propto1/\sigma_t^2\)</span>。所以典型输出力（权重乘以距离）反而正比于 <span class="math">\(1/\sigma_t\)</span>， 也就是t更小的位置典型输出力的大小越大。实测合力严重倾向后期低噪声区域action，正是这种隐式加权值得警惕的表现。</p>

<h3 id="zh-detail-5">2.3 理解去噪过程：一个特殊的马尔可夫决策过程（MDP）</h3>

一张几乎生成完的图，下一步可能很难改变其质量，却仍然收到整条轨迹的 advantage。

<p><strong>这时，训练信号主要在奖励“这个 action 接手了什么状态”，而不是“这个 action 做出了什么贡献”。这是直觉理解， 下面从group-based advantage的误差出发从理论层面解释：</strong></p>

<p><strong>Group-based advantage 的误差： group-based advantage 描述的是每个(s,a) 的好坏， 但是训练算法训练的是a，而没有s。</strong> 对只有终点 reward 的去噪 MDP，记第 i 条轨迹在第 k 步的 state、action 为 <span class="math">\(s_{i,k}\)</span>、<span class="math">\(a_{i,k}\)</span>，终点 reward 为 <span class="math">\(R_i\)</span>。采用标准强化学习中 MDP 对应的价值函数概念 <span class="math">\(V(s)\)</span> 和 <span class="math">\(Q(s,a)\)</span>：<span class="math">\(Q_k(s,a)\)</span> 是采取这个 action、再按 rollout policy 继续生成后的期望 reward；<span class="math">\(V_k(s)\)</span> 是在同一 state 下，对该 policy 的不同 action 取平均。真正属于当前 action 的 advantage，与 prompt group 给出的信号分别是：</p>

<div class="math" data-equation="local-advantage">
\[
\begin{aligned}
A^{\rm local}_{i,k}&=Q_k(s_{i,k},a_{i,k})-V_k(s_{i,k}),\\
A^{\rm group}_i&=R_i-b_G(c).
\end{aligned}
\]
</div>

<p><span class="math">\(c\)</span> 是 prompt，<span class="math">\(b_G(c)\)</span> 是该 prompt group 的平均终点 reward。标准 RL 优化的应该是 <span class="math">\(A^{\rm local}\)</span>，即该动作真实的优势函数，但 Flow-GRPO 方法实际优化的是 <span class="math">\(A^{\rm group}\)</span>，即基于 group mean 的优势函数。下面分析除以 group STD 前的中心化量。两种 advantage 的差可以精确分解为：</p>

<div class="math" data-equation="credit">
\[
\begin{aligned}
A^{\rm group}_i-A^{\rm local}_{i,k}
&=\underbrace{V_k(s_{i,k})-b_G(c)}_{\text{State-baseline mismatch}}\\
&\quad+\underbrace{R_i-Q_k(s_{i,k},a_{i,k})}_{\text{Monte Carlo noise}}.
\end{aligned}
\]
</div>

<p>固定同一 prompt 下的 G 个 state：<span class="math">\(\mathcal S_k=(s_{1,k},\ldots,s_{G,k})\)</span>，按同一 rollout policy 对 action 和后续生成求期望。噪声项均值为零，baseline 的期望为 <span class="math">\(\overline V_k=G^{-1}\sum_j V_k(s_{j,k})\)</span>：</p>

<div class="math" data-equation="credit-expectation">
\[
\begin{aligned}
\mathbb E[A^{\rm group}_i-A^{\rm local}_{i,k}\mid\mathcal S_k,c]
&=\underbrace{V_k(s_{i,k})-\overline V_k}_{\text{State-value mismatch}}+\underbrace{0}_{\text{Mean Monte Carlo noise}}\\
&=\frac1G\sum_{j=1}^G\bigl[V_k(s_{i,k})-V_k(s_{j,k})\bigr].
\end{aligned}
\]
</div>

剩下的是当前 state 相对组内平均价值的偏差。其组内均值为零，平方均值却等于 state-value 方差：

<div class="math" data-equation="credit-variance">
\[
\begin{aligned}
\frac1G\sum_{i=1}^G
\left(\mathbb E[A^{\rm group}_i-A^{\rm local}_{i,k}\mid\mathcal S_k,c]\right)^2
&=\frac1G\sum_{i=1}^G\bigl[V_k(s_{i,k})-\overline V_k\bigr]^2\\
&=\operatorname{Var}_{i\sim\mathrm{Unif}(1{:}G)}\bigl[V_k(s_{i,k})\bigr].
\end{aligned}
\]
</div>

<p><strong>不同轨迹已经携带的价值差异越大，group baseline 对各个 state 的错配就越大。</strong></p>

<p><strong>实验：固定 state，再看动作还能改变多少。</strong> 在选定时步，保留同一 prompt 下的 P 个 prefix（各固定一个 state），每个使用SDE分叉 M 次并打分。同 prefix 的分支构成一组；只在第 1 或第 8 步随机采样不同 action，其余位置用 ODE。终点 reward 记为 <span class="math">\(R_{p,j}^{(k)}\)</span>。</p>

- **组内差异**：各 prefix 的 reward STD，再取平均，衡量固定 state 后的变化空间。
- **组间差异**：各 prefix 的平均 reward，再算 STD，衡量已有 state 的价值差异。

<div class="math" data-equation="prefix-statistics">
\[
\begin{aligned}
\widehat V_{p,k}&=\frac1M\sum_{j=1}^M R_{p,j}^{(k)},\\
\widehat s_{\rm within}(k)&=\frac1P\sum_{p=1}^P
\operatorname{STD}_{j}\bigl(R_{p,j}^{(k)}\bigr),\\
\widehat s_{\rm between}(k)&=\operatorname{STD}_{p}\bigl(\widehat V_{p,k}\bigr).
\end{aligned}
\]
</div>

<p>结果：早期的组内 / 组间 STD 为 <strong>0.4543 / 0.3651</strong>；晚期变为 <strong>0.1709 / 0.5179</strong>，相对大小反转（见<a href="#zh-prefix-spread">图 3A</a>）。</p>

<figure id="zh-prefix-spread" class="figure-compact figure-small" data-figure="prefix_spread"><img src="/assets/blog/diffusion-rl/prefix_spread_branch.png" alt="图 3A：从第 1 步到第 8 步，同一前缀内的 reward 差异变小，不同前缀间的差异变大" loading="lazy" width="1860" height="915"><figcaption>图 3A　固定前缀，重新采样后续轨迹。青色是同一前缀内 reward 标准差的均值，红色是不同前缀的平均 reward 的标准差。</figcaption></figure>

<p>各 prefix 的平均 reward 估计其在 probe 策略下的 V，因此组间 STD 的平方对应 <a href="#eq-zh-credit-variance">state-value 方差</a> 估计。结果支持：<strong>去噪晚期 state 价值差异更大，用一个 group mean 替代各自的 V，错配也更重。回到之前的直觉语言：RL 优化的是 action，但是越到去噪晚期，group-based 方法分配给某个 (s, a) 的 credit 越倾向于 state 本身的 credit，而非 action，导致低噪声区域的 group-based credit assignment 天然更差。</strong></p>

<blockquote>
<p><strong>讨论：与LLM这种离散token空间RL的联系和区别。</strong> LLM 也有关键决策和无关紧要的动作，但 token 位置通常不足以识别关键决策。Diffusion 多了一个结构线索：噪声时间 t 告诉我们样本形成到了哪个阶段，可以据此寻找更可能具有强 action credit 的训练位置。</p>
</blockquote>

<details class="derivation">
<summary>展开看图 3B、3C：共享 initial noise 或训练 critic，能否减小 baseline 误差？</summary>
<blockquote>
<p>Diffusion RL 和 LLM RL 还有一个区别是，在第一个 action 之前，initial noise 就已带来不同的起点价值。我们的实验发现，不同 initial noise 的价值差异在视频里面更为明显。根据<a href="#eq-zh-credit-variance">状态价值方差公式</a>，这会增加 advantage 估计误差，使得 credit assignment 变弱。<strong>让一个 prompt group 共享一个 initial noise 是一个解决方案</strong>。<a href="#zh-shared-noise">图 3B</a>展示了这一对照：在 logged step 240，共享 initial noise 的 eval 为 <strong>0.656</strong>，独立 noise 对照为 <strong>0.527</strong>，支持先控制起点差异，再比较 action 的贡献。</p>
</blockquote>
<figure id="zh-shared-noise" class="figure-compact figure-small" data-figure="shared_initial_noise"><img src="/assets/blog/diffusion-rl/shared_initial_noise_compact.png" alt="图 3B：组内共享 initial noise 与独立采样 initial noise 的 GenEval 曲线" loading="lazy" width="1860" height="870"><figcaption>图 3B　训练全部时间步时，同一 prompt 组内共享或独立采样 initial noise 对 GenEval 得分的影响。</figcaption></figure>
<p><strong>把Group-based baseline换成 state baseline，会发生什么？</strong> 我们保留 Flow-GRPO 的 PPO 裁剪目标，用 critic 预测各个 state 的价值，将 advantage 改为基于 <span class="math">\(R_i-\widehat V_k(s_{i,k})\)</span> 的估计。这个历史版本的早期 train、eval reward 都升得更快：logged step 240，eval 从 group-advantage 对照的 <strong>0.527</strong> 提高到 <strong>0.664</strong>（<a href="#zh-critic-advantage">图 3C</a>）。但是critic的训练有额外开销，影响scalability。这里的实验只是揭示group-based 方法价值错配以及与噪声时间步的关系。</p>
<figure id="zh-critic-advantage" class="figure-compact" data-figure="critic_advantage"><img src="/assets/blog/diffusion-rl/critic_advantage.png" alt="图 3C：Group advantage 与 critic advantage 的学习曲线" loading="lazy" width="2400" height="900"><figcaption>图 3C：Group advantage 与 PPO-style critic advantage。两者均为 SD3.5-M、<a href="https://arxiv.org/abs/2310.11513">GenEval</a>、K=24、10-step SDE rollout、LR=3e-4，无外部 CFG、KL=0；critic 版本关闭 initial-noise selection，使用 centering/STD normalization、5 轮 warmup、15 轮 ramp 和 ranking loss。左为 train，右为 eval；横轴为日志 step，保留取回曲线的实际终点，不平滑。</figcaption></figure>

<p>也可以换个问法：不训练 critic，能不能直接看每一步让结果好了多少？比如 <a href="https://arxiv.org/abs/2601.20218">DenseGRPO</a> 用 ODE 从中间状态推到终点，估计每一步带来的 reward 增量。<a href="https://arxiv.org/abs/2508.04324">TempFlow-GRPO</a> 和 <a href="https://arxiv.org/abs/2512.08153">TreeGRPO</a> 则让轨迹从同一个前缀分叉，用后续结果的差异给中间决策分配信用。</p>
</details>

<p>把这点接回上一节，矛盾就清楚了：<strong>实际主导更新的 action，未必是能有效改变 reward 的 action，或者说 credit assignment 更差。</strong> 如果后期信号更多混入继承的 state 质量，却又被 loss 的隐式 weighting 放大，合力就可能偏向信息较弱的方向。这是高噪声训练窗口值得尝试的原因：既少做 backward，也让更有 action credit 的方向获得影响力。</p>

<blockquote id="zh-noise-time-clue"><strong>Insight：group-based reverse RL 的信用分配问题很大。</strong> Prompt-group advantage 混合了“接手的 state 有多好”与“当前 action 改善了多少”。去噪后期，前者更强、后者却更弱；Flow-GRPO 的低噪声加权还可能让这些 credit 较弱的动作主导更新。反过来，Diffusion 的噪声时间提供了一个结构线索：选择高噪声训练窗口，可能同时减少计算，并让更有 reward 杠杆的动作在聚合梯度中获得更大影响力。</blockquote>

<h3 id="zh-detail-6">2.4 收益出现的位置不止是被训练的位置！</h3>

<p>我们做一个很tricky的实验： 利用<a href="https://arxiv.org/abs/2106.09685">LoRA</a> training的特性来分离“哪些timestep被送进去训练”和“训练影响到哪些timestep”。 <em>只在某一步训练 LoRA</em>，但根据全局参数共享，同一套参数也能作用于其他时步。<em>推理时，通过逐时步开启或关闭 LoRA，控制这次训练得到的函数变化在哪里生效</em>。具体地， 我们做两组实验， 分别只训练第一个timestep（即非常高噪声的区域）和第八个timestep（非常低噪声的区域），对于两组训练结果， 在eval推理的时候分别比较（<a href="#zh-gate-transfer">图 4</a>）：</p>

<ul><li><strong>全部timestep都关闭LoRA</strong>：相当于没有训练。</li><li><strong>只开七个未训练位置</strong>：训练第 1 步的组开第 2–8 步，训练第 8 步的组开第 1–7 步。</li><li><strong>只开第 1 步或只开第 8 步：</strong>如果只让被训练的timestep影响到那一个timestep，会如何？</li><li><strong>全部开启</strong>：探究被训练timestep对全部timestep的共同作用效果。</li></ul>

<figure id="zh-gate-transfer" class="figure-compact" data-figure="gate_transfer"><img src="/assets/blog/diffusion-rl/gate_matrix_ocr_updated.png" alt="图4：只训练第一步或第八步，比较七个未训练位置启用 LoRA 的 OCR 收益" loading="lazy" width="4800" height="1860"><figcaption>图4：120 rollout 后的 LoRA 时步干预。左只训练第 1 步，七个未训练位置为第 2–8 步；右只训练第 8 步，七个未训练位置为第 1–7 步。纵轴为相对全部关闭 LoRA 的 OCR 增量。两组 all-off 基线均为0.064。</figcaption></figure>

<p>有如下几个有信息量的观察：</p>

<ul><li>只训练第一个timestep的时候：<ul><li>推理时关闭第一个timestep的LoRA，开启2-8 timestep的LoRA， 分数仍然大幅上涨， 逼近于默认全部timestep LoRA都开启的情况。</li><li>推理时只开启第一个timestep的LoRA，关闭2-8 timestep的LoRA， 分数仍然上涨但是幅度很小，效果不太好。</li></ul>

</li><li>只训练第八个timestep的时候：<ul><li>推理时只开启第八个或第一个timestep的LoRA，OCR 相对全关分别为 +0.074 和 −0.006。</li><li>推理时关闭第八个timestep的LoRA，开启1-7 timestep的LoRA，分数显著上涨。但是涨幅仍远远不如 训练Step 1，推理开启step 2-8的LoRA 实验。</li></ul>

</li><li>两组实验里面推理开启全部LoRA都是效果最好的。</li></ul>

<p>能得到的结论有：</p>

<ul><li>如果两组实验都只让被训练的timestep影响自身timestep， 隔离对其他timestep的影响： 两组的上涨都很少，但Step 1 组上涨远超 Step 8组。这组门控下，第 8 步训练在自身位置产生的收益更弱。</li><li>如果两组实验都只让被训练的timestep影响1-8中间的其他timestep，但不影响自身timestep： Step 1 组的reward上涨逼近最高（默认所有timestep都被影响的情况）， 但Step8组有上涨但涨幅明显更低。 这说明两种训练都能惠及未训练位置，只是这组对照里，第一步训练带来的收益更大。</li></ul>

> **Insight：选择训练时步，是选择梯度来源，不是限定收益出现的位置。** 有效的动作信号可以通过共享参数，在其他时步生效。

<h3 id="zh-detail-7">2.5 理解 Flow-GRPO-Fast：更高效的Reverse RL算法， 缓解信用分配问题</h3>

<p>前面的矛盾是：低噪声 action 容易接收到 state 已经携带的 reward，却可能主导更新。<strong><a href="https://github.com/yifan123/flow_grpo#flow-grpo-fast">Flow-GRPO-Fast</a> 在固定高噪声区域内随机选少数几个训练位置，把有限的总梯度容量留给 action credit 更好的位置。</strong></p>

<p>设完整轨迹有 N 个转移，固定高噪声候选区域 <span class="math">\(\mathcal H_\tau=\{k:\tau\leq t_k&lt;1\}\)</span>，其中 τ&gt;0 是噪声时间阈值；只考虑前文可计算随机转移密度的位置。从候选区域中均匀、无放回地选 m 个位置，不要求连续。选中位置随机探索，其他位置确定性生成；保留前面的 group advantage 与 PPO ratio，只在选中的位置上训练：</p>

<div class="math" data-equation="fast-window">
\[
\begin{aligned}
\mathcal W&\sim\mathrm{Unif}\{U\subseteq\mathcal H_\tau:\ |U|=m\},\\
L_{\rm Fast}&=-\frac{1}{Gm}\sum_{i=1}^{G}\sum_{k\in\mathcal W}
\min\!\left(\rho_{i,k}A_i,\operatorname{clip}(\rho_{i,k},1-\varepsilon,1+\varepsilon)A_i\right).
\end{aligned}
\]
</div>

<p><strong>伪代码：Flow-GRPO-Fast 的高噪声训练核心</strong></p>

```text
输入：rollout sampler、噪声时间阈值 τ、训练位置数 m、group size G
每轮：
  冻结 old policy，确定固定的高噪声候选区域
  从候选区域均匀、无放回地抽 m 个位置，不要求相邻
  用 old policy 为每个 prompt 生成 G 条完整轨迹
    选中位置随机探索，其他位置确定性生成
  给最终结果打分，计算各轨迹的 group advantage
  只缓存选中转移的 state、action 和 old log-prob
  从选中转移中取 microbatch，计算 current/old PPO ratio
  对 PPO clipped loss 做 backward，按既定累积方式更新参数
```

<blockquote id="zh-video-window"><strong>讨论：视频任务会放大 credit assignment 的问题，Flow-GRPO-Fast 对训练时间步的调参非常敏感。</strong>当有效 action credit 集中在极高噪声区域时，其他位置的更新很难改善 reward。Flow-GRPO-Fast 虽然减少了训练步数，但如果窗口没有选对，credit assignment 仍可能差到 reward 几乎无法上涨。时间步的选择是一个需要调的超参数，根据我们的经验，视频任务的时间步最好选在 0.95–1 的区间。</blockquote>

<details class="derivation">
<summary>选时步是硬加权。如果保留所有时步，能不能做软加权？</summary>
<p><strong>选时步是硬加权，调整 timestep weighting 是软加权：两者都在分配哪些 action 能影响合力。</strong> 硬加权把窗口外的权重置零，还能跳过对应的训练 forward/backward；每条轨迹的训练样本从 N 个减到 m 个。2.4 的 LoRA 实验也说明，高噪声位置学到的函数变化可以在低噪声位置产生收益，不必逐步训练才能逐步受益。</p>
<p>软加权可以只在裁剪后的 PPO loss 外乘固定的时步权重，不改转移概率和 ratio。下面“改分母”的三种力是 old 锚点处的比较，不意味着训练全程的 PPO 目标都相同。</p>
<div class="math">
\[
\ell^{\rm soft}_{i,k}=\omega_k\,\ell^{\rm PPO}_{i,k},\qquad
\omega_k=
\begin{cases}
\sigma_{t_k}^2\delta_k & \text{no denominator},\\
\sigma_{t_k}\sqrt{\delta_k} & \text{STD denominator},\\
1 & \text{variance denominator}.
\end{cases}
\]
</div>
<p><strong>在选中的窗口内，还可以进一步做 timestep weighting。</strong> 沿用前面的采样公式：<span class="math">\(\sigma_{t_k}\)</span> 控制探索强度，<span class="math">\(\delta_k\)</span> 是步长，<span class="math">\(\xi_{i,k}\)</span> 是标准高斯噪声。因此 action 与均值 <span class="math">\(\mu_{\rm old}\)</span> 的差，就是 <span class="math">\(\sigma_{t_k}\sqrt{\delta_k}\,\xi_{i,k}\)</span>。</p>
<p>MSE 求导给出这个残差；从转移均值换到 velocity，再乘 <span class="math">\(\delta_k b_{t_k}\)</span>。把 advantage <span class="math">\(A_i\)</span> 和选定的分母乘进去，就得到 current=old 时的输出力：</p>
<div class="math" data-equation="score">
\[
\begin{aligned}
f_{i,k}&=A_i\delta_k b_{t_k}\xi_{i,k}\times
\begin{cases}
\sigma_{t_k}\sqrt{\delta_k}, & \text{no denominator},\\
1, & \text{STD denominator},\\
1/(\sigma_{t_k}\sqrt{\delta_k}), & \text{variance denominator}.
\end{cases}
\end{aligned}
\]
</div>
<p><span class="math">\(b_t\)</span> 是前面 SDE 中 velocity 的系数，在本文的噪声日程下为常数。固定步长时，<span class="math">\(\sigma_{t_k}\)</span> 随噪声时间 t 增大，因而：</p>
<ul><li><strong>去掉分母：力随 <span class="math">\(\sigma_{t_k}\)</span> 增大，强调高噪声。</strong></li><li><strong>分母用标准差的一次方：消除噪声尺度的偏重，让训练时步在这一尺度上平权。</strong></li><li><strong>保留方差分母：力随 <span class="math">\(1/\sigma_{t_k}\)</span> 增大，强调低噪声。</strong></li></ul>
</details>

<figure id="zh-reverse-learning" class="figure-compact" data-figure="reverse_learning"><img src="/assets/blog/diffusion-rl/reverse_learning_compact.png" alt="图5：分母对照与 Flow-GRPO Fast 对比 Naive Flow-GRPO" loading="lazy" width="2400" height="930"><figcaption>图5：左，全部时步训练，去掉方差分母更早取得 reward 提升；右，Flow-GRPO Fast 的早期 3 步窗口与 Naive Flow-GRPO 对比。横轴为日志 step，纵轴为 GenEval score。</figcaption></figure>

<blockquote><strong>Insight：让对 reward 更有因果贡献的 action，在总梯度里占更大比重。</strong> Flow-GRPO-Fast 通过只训练高噪声 action，集中保留这些有效信号， 系统性地改善信用分配问题（见<a href="#zh-reverse-learning">图 5</a>）；共享参数更新再把它们带到未训练的 state，让低噪声速度场也受益。</blockquote>

<details class="derivation">
<summary>是不是所有 reward model 都只需要训练高噪声时步？</summary>
<p>注意，它能有效的本质是得益于Diffusion去噪过程这个MDP的特殊（<a href="#zh-noise-time-clue">结构线索，见2.3</a>），让我们有了一些可利用的先验信息， 缓解信用分配问题。但仍然不是从根源解决Reverse-Process RL信用分配的根本局限。并且， 也不能在所有场景下一味无脑地只训练高噪声，还需要尊重reward model的性质：因为我们优化的是<span class="math">\(R(x_0)\)</span>， 而timestep t 能告诉我们的是<span class="math">\(x_0\)</span>。所以需要分析<span class="math">\(R(x_0)\)</span>会响应<span class="math">\(x_0\)</span>的哪些成分。我们的经验是：高噪声区域很大程度上决定了<span class="math">\(x_0\)</span>欧氏空间的大体位置， 这个信息几乎一定是会引起reward model的高度响应的，所以Flow-GRPO-Fast思路几乎可以快速提升reward到一定水平。 但部分Reward Model 对<span class="math">\(x_0\)</span> 欧氏空间位置的细小变化仍然敏感，所以在这种情况下适当加入中低噪声的action训练， 对提高reward上限有帮助。</p>
</details>

<details class="derivation">
<summary>为什么FlowGRPO需要训练高噪声action，而可微奖励模型范式下的ReFL反而训练低噪声action？</summary>
<p>本质是credit assignment问题。Flow-GRPO 只能拿到最终图像的一个分数，再倒推哪一步的 action 帮了忙， 在这种情况下， 高噪声的action credit 天然更好。而 <a href="https://arxiv.org/abs/2304.05977">ReFL</a> 可以把当前这一步预测的干净图像直接交给可微的 reward model，沿着梯度改进这张图，相当于作弊获得一个一定reward-improving的action。</p>
<p>那为什么要等到低噪声？在高噪声时，只看一步预测，图像可能还不像一张正常的图。这时 reward model 给出的梯度未必有意义。等图像成形再打分，才更接近 reward model 熟悉的输入。比如 <a href="https://arxiv.org/abs/2505.23380">UniRL</a> 的视频生成实验就只对 25 步中的最后一步反传。</p>
<p>理论上，也可以从最后的图像一路反传回高噪声时步，但长链条上的梯度可能爆炸（BPTT问题）。另外，我们之前的insight同样适用 只训练后面的时步，也能让前面的时步受益。</p>
</details>

<h2 id="zh-forward" data-section-key="forward">3. 理解 Forward Process RL</h2>

<p>如果说 Reverse RL 是“RL派”，那 Forward RL 更像“Diffusion派”，更贴近 Diffusion 的本质。这一节，我们以 <a href="https://arxiv.org/abs/2509.16117">DiffusionNFT</a> 为例，看看 Forward Process RL 是怎么学的，又为什么会失败。我们先把看似复杂的目标还原成一个朴素的想法，再看双分支、reward centering 和 EMA 这三个令人费解的设计分别想解决什么问题。最后，以 <a href="https://arxiv.org/abs/2610.12572">DiffusionART</a> 为例，看看有哪些办法可以克服这些局限。</p>

<p>这套从 endpoint 出发、重新加噪、再用 reward 指导回归分析forward RL的思路，也适用于 <a href="https://arxiv.org/abs/2605.26013">AdvantageFlow</a>、<a href="https://arxiv.org/abs/2606.30376">FlowAWR</a>、<a href="https://arxiv.org/abs/2609.33444">DiffusionRFT</a> 和 <a href="https://arxiv.org/abs/2605.10759">RAM</a> 等forward RL后续工作。</p>

<h3 id="zh-detail-8">3.1 理解 Endpoint Regression：一个很自然的想法，三个令人费解的设计</h3>

<p><strong>基本思想：拟合一个经过 reward tilt 的分布。</strong> 固定旧的去噪策略，它生成的终点分布记为 <span class="math">\(p_{\rm old}(x_0\mid c)\)</span>。先假设每个终点的奖励权重 <span class="math">\(R(x_0,c)\geq 0\)</span> 已经给定，且平均权重 <span class="math">\(\bar R_c=\mathbb E_{p_{\rm old}}[R\mid c]>0\)</span>。我们希望学到的分布是：</p>

<div class="math" data-equation="forward-tilt" data-paper-equation="14">
\[
p_+(x_0\mid c)=\frac{R(x_0,c)}{\bar R_c}\,p_{\rm old}(x_0\mid c).
\]
</div>

<p>这个分布让更好的终点以更高概率出现。如果能从 <span class="math">\(p_+\)</span> 采样，就可以把这些样本当成一个新的训练集，像 Flow Matching 预训练一样：采样 <span class="math">\(x_0\sim p_+\)</span>、时间 <span class="math">\(t\)</span> 和独立噪声 <span class="math">\(\epsilon\sim\mathcal N(0,I)\)</span>，沿直线加噪，构造 state <span class="math">\(s=(x_t,t,c)\)</span>，回归样本速度 <span class="math">\(u\)</span>：</p>

<div class="math" data-equation="forward-path">
\[
x_t=(1-t)x_0+t\epsilon,\qquad u=x_0-\epsilon.
\]
</div>

<p>记这些变量的联合分布为 <span class="math">\(Q_+\)</span>。沿用前面生成方向的速度约定，理想速度场和拟合目标分别为：</p>

<div class="math" data-equation="forward-regression-goal" data-paper-equation="15">
\[
\begin{aligned}
v_{\rm fwd}^+(s)&=\mathbb E_{Q_+}[u\mid s],\\
L_{\rm basic}(\theta)
&=\mathbb E_{Q_+}\!\left[\tfrac12\|v_\theta(s)-u\|^2\right]\\
&=\mathbb E_{s\sim Q_+}\!\left[\tfrac12\|v_\theta(s)-v_{\rm fwd}^+(s)\|^2\right]+\mathrm{const}.
\end{aligned}
\]
</div>

<p>也就是说，回归样本 target 就能拟合理想速度场，根本不需要显式地算出这个场。理想情况下，拟合好之后，从噪声出发沿这个速度场精确积分，就能生成服从 <span class="math">\(p_+\)</span> 的样本。</p>

<p><strong>可是手里只有旧模型生成的图，怎么办？可以使用重要性采样(Importance Sampling)</strong>。把一次回归的 loss 记为 <span class="math">\(\ell_\theta=\tfrac12\|v_\theta(s)-u\|^2\)</span>。用同样的方式给旧模型生成的终点重新加噪，得到 <span class="math">\(Q_{\rm old}\)</span>。记同一 prompt 下的平均奖励为 <span class="math">\(\bar R_c=\mathbb E_{Q_{\rm old}}[R\mid c]\)</span>，前向加噪到同一个 state 时的条件平均奖励为 <span class="math">\(q(s)=\mathbb E_{Q_{\rm old}}[R\mid s]\)</span>。同一个重要性采样等式，分别写在两个条件下：</p>

<div class="paper-equation-pair" id="zh-forward-conditional-weight">
<div><p><strong>固定 prompt</strong> <span class="math">\(c\)</span></p>
<div class="math" data-equation="forward-weighted-estimator" data-paper-equation="16a">
\[
\begin{aligned}
L_{\rm basic}(\theta\mid c)
&=\mathbb E_{Q_+}[\ell_\theta\mid c]\\
&=\mathbb E_{Q_{\rm old}}\!\left[\frac{p_+(x_0\mid c)}{p_{\rm old}(x_0\mid c)}\ell_\theta\,\middle|\,c\right]\\
&=\mathbb E_{Q_{\rm old}}\!\left[\frac{R}{\bar R_c}\ell_\theta\,\middle|\,c\right]\\
&=\frac1{\bar R_c}\mathbb E_{Q_{\rm old}}[R\ell_\theta\mid c].
\end{aligned}
\]
</div>
<p>这里直接用了 reward tilt 的定义：</p>
<div class="math">\[p_+(x_0\mid c)=\frac{R(x_0,c)}{\bar R_c}p_{\rm old}(x_0\mid c).\]</div>
</div>
<div><p><strong>固定 state</strong> <span class="math">\(s=(x_t,t,c)\)</span></p>
<div class="math" data-equation="forward-state-estimator" data-paper-equation="16b">
\[
\begin{aligned}
L_{\rm basic}(\theta\mid s)
&=\mathbb E_{Q_+(\cdot\mid s)}[\ell_\theta]\\
&=\mathbb E_{Q_{\rm old}(\cdot\mid s)}\!\left[
\frac{Q_+(x_0\mid s)}{Q_{\rm old}(x_0\mid s)}\ell_\theta\right]\\
&=\mathbb E_{Q_{\rm old}(\cdot\mid s)}\!\left[\frac{R}{q(s)}\ell_\theta\right]\\
&=\frac1{q(s)}\mathbb E_{Q_{\rm old}(\cdot\mid s)}[R\ell_\theta].
\end{aligned}
\]
</div>
<p>这里把加权后的联合分布条件化到同一个 <span class="math">\(s\)</span>：</p>
<div class="math">\[\begin{aligned}
Q_+(x_0\mid s)&=\frac{R(x_0,c)\,Q_{\rm old}(x_0\mid s)}{\mathbb E_{Q_{\rm old}(\cdot\mid s)}[R]}\\
&=\frac{R(x_0,c)}{q(s)}Q_{\rm old}(x_0\mid s).
\end{aligned}\]</div>
</div></div>

<p>固定 <span class="math">\(s\)</span>，就只看那些可能直线加噪到这里的终点。它们的平均奖励是 <span class="math">\(q(s)\)</span>，而不是整个 prompt 的平均奖励 <span class="math">\(\bar R_c\)</span>。由<a href="#eq-zh-forward-regression-goal">前面的拟合目标</a>，固定 state 后，回归拟合的是 <span class="math">\(v_{\rm fwd}^+(s)\)</span>。</p>
<p>现在训练就很好实现了：用旧模型生成终点，打分，重新加噪，再用 <span class="math">\(R\)</span> 给 MSE 加权。这样得到的正是我们想要的拟合力的 <strong><span class="math">\(q(s)\)</span> 倍</strong>：</p>

<div class="math" data-equation="forward-state-weight" data-paper-equation="17">
\[
\mathbb E_{Q_{\rm old}(\cdot\mid s)}[R\ell_\theta]
=q(s)\,\mathbb E_{Q_+(\cdot\mid s)}[\ell_\theta].
\]
</div>

<p><strong>DiffusionNFT 实际优化的是什么？</strong> 相比这个最基本的 reward 加权 MSE，DiffusionNFT 做了三处改动：</p>
<ol>
<li>不直接使用 raw reward，而是把每个 prompt 组内的奖励映射成以 0.5 为中心的 goodness <span class="math">\(r\in[0,1]\)</span>。</li>
<li>引入一个互补的负分布，在 loss 里加上负分支。理想情况下，两支会把模型推向同一个方向。</li>
<li>维护一个滞后的 old policy。既用它生成重新加噪的终点 <span class="math">\(x_0\)</span>，又用 <span class="math">\(v_\theta\)</span> 和 <span class="math">\(v_{\rm old}\)</span> 的线性组合回归 <span class="math">\(u\)</span>，而不再只用 <span class="math">\(v_\theta\)</span>。</li>
</ol>
<p>把 <span class="math">\(R\)</span> 换成 <span class="math">\(r\)</span>，现在 <span class="math">\(q(s)=\mathbb E_{Q_{\rm old}}[r\mid s]\)</span>。记 <span class="math">\(\bar r_c=\mathbb E_{p_{\rm old}}[r\mid c]\in(0,1)\)</span>，两个终点分布为：</p>
<div class="math">\[
p_+=\frac{r\,p_{\rm old}}{\bar r_c},\qquad
p_-=\frac{(1-r)\,p_{\rm old}}{1-\bar r_c}.
\]</div>
<p>于是 NFT 的 loss 为：</p>

<div class="math" data-equation="nft-objective" data-paper-equation="18">
\[
\begin{aligned}
v_+&=v_{\rm old}+\beta(v_\theta-v_{\rm old}),\\
v_-&=v_{\rm old}-\beta(v_\theta-v_{\rm old}),\\
\ell_{\rm NFT}&=r\|v_+-u\|^2+(1-r)\|v_--u\|^2.
\end{aligned}
\]
</div>

<p>两支用的是同一个终点、同一个重新加噪的 state，梯度只通过 <span class="math">\(v_\theta\)</span> 回传。NFT 用指数移动平均（EMA）维持一个滞后的 old policy。对照最初的端点回归，这三个设计是为什么？</p>
<ol id="zh-nft-questions">
<li id="zh-nft-question-goodness">为什么把 goodness 的中心放在 0.5？</li>
<li id="zh-nft-question-negative">拟合 <span class="math">\(p_+\)</span> 已经能让好图更常出现了，为什么还要有负分支？</li>
<li>为什么 old policy 必须滞后？再往深处问，起作用的是它生成的 <span class="math">\(x_0\)</span>，还是它在 loss 里提供的参照，或是两者都有？</li>
</ol>

<blockquote class="observation"><strong>Observation：三个小改动都可能让训练失败。</strong> 移动 goodness 的中心（<a href="#zh-nft-center-figure">图 6A</a>）、去掉任一分支（<a href="#zh-nft-center-figure">图 6B</a>），或改变 loss 里的 old anchor（<a href="#zh-nft-center-figure">图 6C</a>），都可能让原本持续上升的 reward 转而崩溃。</blockquote>

<figure class="figure-compact insight-plot figure-wide" id="zh-nft-center-figure" data-figure="insight-fig4" data-paper-figure="4"><img src="/assets/blog/diffusion-rl/insight-1215-fig4.png" width="2340" height="640" alt="Goodness 中心、正负分支和 old anchor 的三组消融" loading="lazy"><figcaption>图 6　A：中心为 0.50 时，held-out OCR 上升；换成 0.45 或 0.55 后崩溃。B：只留一支都学不起来，两支一起训练才提高了 train GenEval。C：保留 EMA 采样但移除 old anchor，或直接用纯 on-policy NFT，train GenEval 都会崩溃。</figcaption></figure>

<h3 id="zh-nft-demystifying">3.2 理解这三个设计</h3>

<p><strong>端点回归里隐藏的一股力。</strong> 我们先看 on-policy 的情形，也就是 <span class="math">\(v_\theta=v_{\rm old}\)</span>。回到<a href="#zh-detail-8">§3.1 里的 Endpoint Regression</a>，从最基本的回归目标出发，做一个简单的实验：把所有奖励权重都设成 1。此时 <span class="math">\(p_+\)</span> 就是 <span class="math">\(p_{\rm old}\)</span>。模型用自己的样本训练自己，没有 endpoint 之间的学习信号（这个实验等价于一次 on-policy、少样本的 self-reflow）。模型应该保持不变吗？</p>
<p>不。<a href="#zh-clean-self-reflow">图 7A</a> 里，reward 直接崩了，模型被打坏。</p>
<p>终点分布没变，但回归 target 来自一个重新构造的前向过程。采样 <span class="math">\(x_0\sim p_{\rm old}\)</span>，再独立采样噪声 <span class="math">\(\epsilon\)</span>，构造 <span class="math">\(x_t=(1-t)x_0+t\epsilon\)</span>。在 <span class="math">\(s=(x_t,t,c)\)</span> 处，理想的回归 target 是 <span class="math">\(v_f(s)=\mathbb E_{Q_{\rm old}}[u\mid s]\)</span>，其中 <span class="math">\(u=x_0-\epsilon\)</span>。模型实际的反向场 <span class="math">\(v_{\rm old}(s)\)</span> 未必等于这个条件均值。因此，即使没有任何奖励偏好，普通的 Flow Matching 回归仍然提供了一股力：</p>

<div class="math" data-equation="self-reflow" data-paper-equation="19">
\[
\begin{aligned}
\left.\mathbb E\!\left[-\nabla_{v_\theta}\tfrac12\|v_\theta-u\|^2\,\middle|\,s\right]\right|_{v_\theta=v_{\rm old}}
&=v_f(s)-v_{\rm old}(s)\\
&\equiv\Delta_{\rm fwd}(s).
\end{aligned}
\]
</div>

<p>这就是 self-reflow：它把反向速度场拉向由直线加噪定义的前向场。</p>
<blockquote><strong>Insight：端点回归也在要求模型做 self-reflow。</strong> Forward RL 最基本的回归目标里就有一股前向–反向一致性力。与离线 self-reflow 不同，post-train 场景下的 self-reflow 是 on-policy 的，而且每次生成的样本更少，所以梯度方差很高，self-reflow request 会很危险。即使没有奖励偏好可学，单是这股力也能把模型直接打坏。</blockquote>

<figure class="figure-compact insight-plot figure-wide" id="zh-clean-self-reflow" data-figure="insight-fig5" data-paper-figure="5"><img src="/assets/blog/diffusion-rl/insight-1215-fig5.png" width="2340" height="660" alt="无奖励偏好的回归实验、前向与反向场不一致、恢复力" loading="lazy"><figcaption>图 7　A：只保留一致性力，train OCR 在五次更新内从 0.125 降到接近零。B：回归从实际反向场出发，而非理想前向场，所以两支都包含一致性力。C：模型偏离冻结的 old 输出后，出现了恢复分量。箭头表示下降方向。</figcaption></figure>

<h4 id="zh-detail-9">3.2.1 为什么引入负分支？</h4>

<p>NFT 把 raw reward <span class="math">\(R\)</span> 变成每个样本的 goodness <span class="math">\(r\)</span>。记它在 state <span class="math">\(s\)</span> 上的条件均值为 <span class="math">\(q(s)=\mathbb E_{Q_{\rm old}}[r\mid s]\)</span>，与样本 target 的条件协方差为 <span class="math">\(C_{ru}(s)=\operatorname{Cov}_{Q_{\rm old}}(r,u\mid s)\)</span>。<strong>这两个量是用来分析的，NFT 并不需要额外计算它们。</strong></p>
<p>用 <span class="math">\(r\)</span> 和 <span class="math">\(1-r\)</span> 分别给旧模型的终点分布加权，再按同一规则加噪，得到 <span class="math">\(Q_+\)</span> 和 <span class="math">\(Q_-\)</span>。在同一个 state 上，<span class="math">\(v_{\rm fwd}^+\)</span>、<span class="math">\(v_f\)</span> 和 <span class="math">\(v_{\rm fwd}^-\)</span> 分别是从正、旧、负分布采样再加噪后，<span class="math">\(u\)</span> 的条件均值。这三个理想速度场满足 <a href="https://arxiv.org/pdf/2509.16117#page=14">DiffusionNFT 的共线关系（Theorem A.3）</a>：</p>

<div class="math" data-equation="nft-ideal-collinearity" data-paper-equation="20">
\[
q(v_{\rm fwd}^+-v_f)=(1-q)(v_f-v_{\rm fwd}^-)=C_{ru}.
\]
</div>

<p>可是，两支真正的出发点是 <strong><span class="math">\(v_{\rm old}\)</span>，而不是 <span class="math">\(v_f\)</span></strong>。当 <span class="math">\(v_\theta=v_{\rm old}\)</span> 时，记 <span class="math">\(f=-\nabla_{v_\theta}\ell_{\rm NFT}\)</span>，把两支的平均力都除以共同系数 <span class="math">\(2\beta\)</span>：</p>

<div class="math" data-equation="nft-mean-forces" data-paper-equation="21">
\[
\begin{aligned}
\text{正支：}\quad q(v_{\rm fwd}^+-v_{\rm old})
&=C_{ru}+q\Delta_{\rm fwd},\\
\text{负支：}\quad (1-q)(v_{\rm old}-v_{\rm fwd}^-)
&=C_{ru}-(1-q)\Delta_{\rm fwd},\\
\text{正支 + 负支：}\quad\frac{\mathbb E[f\mid s]}{2\beta}
&=\underbrace{2C_{ru}}_{\text{reward covariance}}
+\underbrace{(2q-1)\Delta_{\rm fwd}}_{\text{remaining consistency}}.
\end{aligned}
\]
</div>

<p><strong>两支里提升 reward 的梯度同向相加，一致性力却相互抵消。</strong> 除了拟合好样本，这就是双分支额外做的事。不过，固定 state 后，重要性采样需要的权重是 <span class="math">\(r/q(s)\)</span> 和 <span class="math">\((1-r)/(1-q(s))\)</span>。NFT 实际用的是 <span class="math">\(r\)</span> 和 <span class="math">\(1-r\)</span>，于是两边分别留下了 <span class="math">\(q(s)\)</span> 和 <span class="math">\(1-q(s)\)</span> 这两个乘数（即， NFT实际估计的是<span class="math">\(q(s)\)</span>和<span class="math">\(1-q(s)\)</span>倍的pre-training-style 力)，并且<span class="math">\(q(s)\)</span>很难估计，所以一致性力就无法抵消干净, 留下<span class="math">\(2q(s)-1\)</span>倍的<a href="https://arxiv.org/abs/2610.12572">self-consistency force 残差</a>。</p>

<details class="derivation paper-note" id="zh-forward-collinearity-proof">
<summary>为什么两支有相同的 reward covariance？</summary>
<p>固定 <span class="math">\(s\)</span>，以下期望默认在 <span class="math">\(Q_{\rm old}\)</span> 下计算。记 <span class="math">\(v_f=\mathbb E[u\mid s]\)</span>、<span class="math">\(q=\mathbb E[r\mid s]\)</span>、<span class="math">\(C_{ru}=\mathbb E[ru\mid s]-qv_f\)</span>。令 <span class="math">\(0&lt;q&lt;1\)</span>。两支用相同的加噪规则，对任意可积的 <span class="math">\(h\)</span>，条件分布满足：</p>
<div class="math">\[
\begin{aligned}
\mathbb E_{Q_+}[h\mid s]&=\frac{\mathbb E[rh\mid s]}{q},\\
\mathbb E_{Q_-}[h\mid s]&=\frac{\mathbb E[(1-r)h\mid s]}{1-q}.
\end{aligned}
\]</div>
<p>取 <span class="math">\(h=u-v_f\)</span>。它的条件均值是零，因此 <span class="math">\(\mathbb E[rh\mid s]=C_{ru}\)</span>，而 <span class="math">\(\mathbb E[(1-r)h\mid s]=-C_{ru}\)</span>。这就得到了三个理想场的共线关系。</p>
<p>在 <span class="math">\(v_\theta=v_{\rm old}\)</span> 处对两支分别求负梯度，把 <span class="math">\(u-v_{\rm old}\)</span> 拆成 <span class="math">\((u-v_f)+\Delta_{\rm fwd}\)</span>，得到：</p>
<div class="math">\[
\begin{aligned}
\frac{\mathbb E[f\mid s]}{2\beta}
&=\underbrace{\mathbb E[(2r-1)(u-v_f)\mid s]}_{2C_{ru}}
+\underbrace{\mathbb E[2r-1\mid s]}_{2q-1}\Delta_{\rm fwd}.
\end{aligned}
\]</div>
<p>最后这个等式只用到了旧分布，所以即使 <span class="math">\(q=0\)</span> 或 <span class="math">\(1\)</span>，它也成立。</p>
</details>

<p><strong>实际训练时，NFT 对一个样本算的是什么？</strong> 这个样本的 goodness <span class="math">\(r\)</span> 是 <span class="math">\(q(s)\)</span> 的条件无偏估计，即 <span class="math">\(\mathbb E[r\mid s]=q(s)\)</span>。在同一个锚点对两支求导，得到单个样本的力：</p>

<div class="math" data-equation="consistency" data-paper-equation="22">
\[
\begin{aligned}
\left.\frac{f}{2\beta}\right|_{v_\theta=v_{\rm old}}
&=r(u-v_{\rm old})+(1-r)(v_{\rm old}-u)\\
&=(2r-1)(u-v_{\rm old})\\
&=\underbrace{(2r-1)(u-v_f)}_{\text{reward guidance: mean }2C_{ru}}
+\underbrace{(2r-1)\Delta_{\rm fwd}}_{\text{consistency: mean }(2q-1)\Delta_{\rm fwd}}.
\end{aligned}
\]
</div>

<p>这是逐样本的精确分解。NFT 不必知道 <span class="math">\(v_f\)</span>，只需要算第二行。对它取条件期望，就回到了<a href="#eq-zh-nft-mean-forces">两支的平均力</a>。<a href="#zh-clean-self-reflow">图 7B</a> 的几何解释和这里的残差，讲的是同一件事。</p>

<h4 id="zh-nft-centering">3.2.2 为什么要把 goodness 的中心放在 0.5？</h4>

<p id="zh-nft-center-ablation">回忆一下，给定组内 baseline <span class="math">\(\bar R_c\)</span> 和正的缩放系数 <span class="math">\(Z_c\)</span>，NFT 的 goodness 是这样算的：</p>

<div class="math" data-equation="nft-center-balance" data-paper-equation="23">
\[
r_i=\boxed{0.5}+\frac12\operatorname{clip}\!\left(\frac{R_i-\bar R_c}{Z_c},-1,1\right).
\]
</div>

<blockquote class="observation"><strong>Observation：</strong><a href="#zh-nft-center-figure">图 6A</a> 里，中心从 0.5 改到 0.45 或 0.55，reward 都崩了。<a href="#zh-center-table">表 1</a> 的对照更进一步：只挪 0.01，reward 也会崩。为什么 reward 的中心必须是 0.5？</blockquote>

<figure id="zh-center-table" class="figure-compact figure-small" data-figure="insight_center_table"><div class="force-table-scroll"><table class="force-table paper-center-table">
<thead><tr><th>Goodness 中心</th><th>0.49</th><th>0.50</th><th>0.51</th></tr></thead>
<tbody><tr><th>初始 OCR</th><td>0.1286</td><td>0.1286</td><td>0.1286</td></tr>
<tr><th>第 240 轮 OCR</th><td>0.0732</td><td><strong>0.9758</strong></td><td>0.0000</td></tr></tbody>
</table></div><figcaption>表 1　同一 SD3.5-Medium 训练配置，只改变 goodness 的中心。用 1,018 条 held-out prompt、40 步生成评测 OCR。</figcaption></figure>

<p>将中心移动 <span class="math">\(\delta\)</span>，只要没有额外截断，<span class="math">\(C_{ru}\)</span> 不变，一致性力的系数却从 <span class="math">\(2q-1\)</span> 变成了 <span class="math">\(2q-1+2\delta\)</span>。也就是说，<strong>没有多得到一点 reward covariance，却多了一股 <span class="math">\(2\delta\Delta_{\rm fwd}\)</span> 的力</strong>。这个实验进一步揭示了这股力的危险性。</p>
<blockquote><strong>Insight：双分支可以部分抵消 self-reflow request（consistency force）。</strong> 样本 <span class="math">\(i\)</span> 的一致性力系数是 <span class="math">\(2r_i-1\)</span>。组内 goodness 的均值为 0.5 时，<span class="math">\(\sum_i(2r_i-1)=0\)</span>。但系数相加为零，不代表梯度向量相加也为零，会留下仍然很危险的 residual（也就是说，一致性力系数和为 0，是它们梯度抵消的必要条件，但远远不是充分条件！）。因此，我们还需要另一种机制来稳定训练。</blockquote>

<h4 id="zh-nft-restoration-role">3.2.3 为什么要让 old policy 滞后于 current？</h4>

<p id="zh-nft-three-components">到这里为止，我们讨论的都是 on-policy 的情形，即 <span class="math">\(v_\theta=v_{\rm old}\)</span>。但 DiffusionNFT 刻意用 EMA 维护一个滞后的 old policy，使 <span class="math">\(v_\theta\ne v_{\rm old}\)</span>。这时，同一个目标还会把 <span class="math">\(v_\theta\)</span> 拉回 <span class="math">\(v_{\rm old}\)</span>。在<a href="#eq-zh-nft-objective">原始 NFT loss</a> 中固定 <span class="math">\(u\)</span>、<span class="math">\(v_f\)</span>、<span class="math">\(v_{\rm old}\)</span> 和 goodness <span class="math">\(r\)</span>，把与当前参数无关的项合并为 <span class="math">\(C\)</span>，loss 和力可精确分解如下：</p>

<div class="paper-equation-pair paper-forces">
<div><p><strong>Loss 分解</strong></p>
<div class="math key-equation" data-paper-equation="24" data-equation="nft-three-loss">
\[
\begin{aligned}
\ell_{\rm NFT}
&=\underbrace{\beta(2r-1)\!\left[\|v_\theta-u\|^2-\|v_\theta-v_f\|^2\right]}_{\ell_{\rm guidance}}\\
&\quad+\underbrace{\beta(2r-1)\!\left[\|v_\theta-v_f\|^2-\|v_\theta-v_{\rm old}\|^2\right]}_{\ell_{\rm consistency}}\\
&\quad+\underbrace{\beta^2\|v_\theta-v_{\rm old}\|^2}_{\ell_{\rm restoration}}+C.
\end{aligned}
\]
</div>
</div>
<div><p><strong>力的分解</strong></p>
<div class="math key-equation" data-paper-equation="25" data-equation="nft-three-force">
\[
\begin{aligned}
f=-\nabla_{v_\theta}\ell_{\rm NFT}
&=\underbrace{2\beta(2r-1)(u-v_f)}_{\text{reward guidance}}\\
&\quad+\underbrace{2\beta(2r-1)\Delta_{\rm fwd}}_{\text{self-consistency}}\\
&\quad+\underbrace{2\beta^2(v_{\rm old}-v_\theta)}_{\text{restoration}}.
\end{aligned}
\]
</div>
</div>
</div>

<details class="derivation paper-note" id="zh-nft-restoration-proof">
<summary>一个 NFT loss，两种 MSE 写法：单一 target 与三股力</summary>
<p id="zh-nft-objective-equivalence">固定一个样本。记 <span class="math">\(w=2r-1\)</span>、<span class="math">\(e=u-v_{\rm old}\)</span>、<span class="math">\(d=v_\theta-v_{\rm old}\)</span>，其中 <span class="math">\(\beta>0\)</span>。先看两个分支如何合成一个 MSE：</p>

<div class="math" data-equation="nft-frozen-target" data-paper-equation="30">
\[
\begin{aligned}
\ell_{\rm NFT}
&=\beta^2\left\|v_\theta-\underbrace{\left[v_{\rm old}+\frac{2r-1}{\beta}(u-v_{\rm old})\right]}_{\text{target shifted by goodness}}\right\|^2+C_{\rm tgt},\\
C_{\rm tgt}&=(1-w^2)\|e\|^2.
\end{aligned}
\]
</div>

<p><strong>证明。</strong> 把两支的预测分别写成 <span class="math">\(v_{\rm old}+\beta d\)</span> 和 <span class="math">\(v_{\rm old}-\beta d\)</span>，展开平方：</p>
<div class="math">\[
\begin{aligned}
\ell_{\rm NFT}
&=r\|\beta d-e\|^2+(1-r)\|-\beta d-e\|^2\\
&=r\left(\beta^2\|d\|^2-2\beta\langle d,e\rangle+\|e\|^2\right)\\
&\quad+(1-r)\left(\beta^2\|d\|^2+2\beta\langle d,e\rangle+\|e\|^2\right)\\
&=\beta^2\|d\|^2-2\beta w\langle d,e\rangle+\|e\|^2\\
&=\beta^2\left\|d-\frac w\beta e\right\|^2+(1-w^2)\|e\|^2.
\end{aligned}
\]</div>
<p>最后一行代回 <span class="math">\(d=v_\theta-v_{\rm old}\)</span>，就得到了上面的单一 target。再换一种拆法，用 <span class="math">\(-2\langle d,e\rangle=\|d-e\|^2-\|d\|^2-\|e\|^2\)</span> 和 <span class="math">\(d-e=v_\theta-u\)</span> 整理交叉项：</p>

<div class="math" data-equation="nft-square-completion" data-paper-equation="31">
\[
\begin{aligned}
\ell_{\rm NFT}
&=\beta w\|v_\theta-u\|^2+(\beta^2-\beta w)\|v_\theta-v_{\rm old}\|^2+C_{\rm split},\\
C_{\rm split}&=(1-\beta w)\|e\|^2.
\end{aligned}
\]
</div>

<p>加上再减去 <span class="math">\(\beta w\|v_\theta-v_f\|^2\)</span>，其中 <span class="math">\(v_f=\mathbb E_{Q_{\rm old}}[u\mid s]\)</span>，就得到三项：</p>
<div class="math">\[
\begin{aligned}
\ell_{\rm NFT}
&=\beta w\left[\|v_\theta-u\|^2-\|v_\theta-v_f\|^2\right]\\
&\quad+\beta w\left[\|v_\theta-v_f\|^2-\|v_\theta-v_{\rm old}\|^2\right]\\
&\quad+\beta^2\|v_\theta-v_{\rm old}\|^2+C_{\rm split}.
\end{aligned}
\]</div>
<p>对固定的 <span class="math">\(a\)</span>，有 <span class="math">\(-\nabla_{v_\theta}\|v_\theta-a\|^2=2(a-v_\theta)\)</span>。逐项求负梯度：</p>
<div class="math" id="eq-zh-mirror-force">\[
\begin{aligned}
f&=2\beta w(u-v_f)+2\beta w(v_f-v_{\rm old})+2\beta^2(v_{\rm old}-v_\theta)\\
&=2\beta w(u-v_{\rm old})-2\beta^2d.
\end{aligned}
\]</div>
</details>

<p><strong>力的分解是理解NFT和forward-process RL的精髓：</strong>前两项就是刚才分析的 reward guidance 和有害的一致性力。新出现的第三项是<strong>恢复力</strong>：<span class="math">\(2\beta^2(v_{\rm old}-v_\theta)\)</span> 永远指向 old。和一致性力不同，它的系数不会随 reward 改变符号。只要 old policy 的 reward 还没崩溃，就可以把它看成一股“安全的力”，通过<a href="#zh-detail-2">力和梯度的竞争</a>压制危险的一致性力。</p>
<p>纯 on-policy NFT 每轮只更新一次，更新前 <span class="math">\(v_\theta=v_{\rm old}\)</span>，恢复力为零。EMA 则跨 rollout 保留了一个滞后的参照。<strong>EMA 本身不是一股力，它让 loss 里的恢复项持续起作用。</strong> 而且，起作用的是 loss 中的 old anchor，不是 old 生成的数据。<a href="#zh-nft-center-figure">图 6C</a> 保留了 old 生成的样本，只改了 loss 中的 old policy anchor，reward 仍然崩溃，证明了这件事。</p>
<blockquote id="zh-detail-10"><strong>Insight：恢复力是 Diffusion RL 中 on-policy 与 off-policy 策略的本质区别。</strong> 对采用正 MSE 接口的这类算法，off-policy 更新会激活指向 old policy 的恢复梯度。区别不只在于样本来自哪里，还在于 loss 会不会抵抗模型自身的移动。在 DiffusionNFT 中，恢复梯度与残余的一致性力梯度竞争，从而稳定训练。</blockquote>
<p><strong>讨论 1：不同的 off-policy 策略。</strong> 复用同一批 rollout 数据做多次更新，也能产生 off-policy 条件。第一次更新让 current 离开冻结的 old，后续更新因此有了恢复力（<a href="#zh-clean-self-reflow">图 7C</a>）。EMA 只是保留参照的一种方式。</p>
<p><strong>讨论 2：Flow-GRPO 后续的更新也会把模型拉回 old 吗？</strong> 最初相同的推力，可以来自负 MSE（Flow-GRPO），也可以来自朝镜像 target 回归的正 MSE（NFT）。模型一旦移动，前者的偏移项会抵抗恢复力，后者的却会加强恢复力！即使on-policy时刻的梯度相同，MSE 接口的选择也能改变 off-policy 更新的行为（<a href="#zh-nft-mirror-geometry">补图 1</a>）。</p>

<details class="derivation paper-note" id="zh-repulsion-discussion">
<summary>为什么第一次推力相同，第二次却一个往回拉、一个往外推？</summary>
<p>固定 state，记 <span class="math">\(e=u-v_{\rm old}\)</span>、<span class="math">\(d=v_\theta-v_{\rm old}\)</span>。取 <span class="math">\(\beta=1\)</span>，令 <span class="math">\(f=-\nabla_{v_\theta}\ell\)</span>。把预测推离 <span class="math">\(u\)</span> 有两种写法：</p>
<div class="math">\[
\begin{aligned}
\ell_{\rm mirror}&=\|v_\theta-(2v_{\rm old}-u)\|^2,&
f_{\rm mirror}&=-2e-2d,\\
\ell_{\rm repel}&=-\|v_\theta-u\|^2,&
f_{\rm repel}&=-2e+2d.
\end{aligned}
\]</div>
<p>两者都从 <span class="math">\(-2e\)</span> 出发。模型移动后，镜像 MSE 多出一股与移动方向相反的力，负 MSE 则多出一股沿移动方向的力。这也是为什么 NFT 的负分支同样提供恢复力。</p>

<figure class="figure-compact insight-plot figure-small" id="zh-nft-mirror-geometry" data-figure="nft_second_update_geometry" data-paper-figure="11"><img src="/assets/blog/diffusion-rl/insight-1215-fig11.png" width="2340" height="830" alt="镜像回归的恢复力与负 MSE 的反恢复力" loading="lazy"><figcaption>补图 1　正 MSE 的偏移项指向 old，负 MSE 的偏移项远离 old。</figcaption></figure>

<p>Flow-GRPO 使用 signed MSE，偏移项随权重变号。正负样本大致平衡时，恢复和反恢复可能在跨样本聚合时大量抵消。NFT 和 ART 用的则是正 MSE。</p>
</details>

<p id="zh-nft-open-questions"><strong>总结一下，到现在forward-process RL有哪些问题没有解决？</strong></p>
<ol><li>隐含的前向–反向一致性力，单独就能让 reward 崩溃。</li><li>双分支和 reward centering 帮助它在跨样本聚合时部分抵消，却不能保证在每个 state 上抵消干净。如果能估计出重要性采样的q(s)，则可以通过显式的对两个分支的weighting来per-state消除一致性力，但q(s)很难scalable地估计。</li><li>NFT 依靠恢复力抵抗残余的一致性力。太弱，可能压不住危险梯度；太强，又可能压住提升 reward 的梯度，减慢学习。</li><li>用 EMA 时，我们得手动调节这个平衡，让危险梯度出现时能被压住。这限制了算法的可扩展性。</li></ol>

<blockquote class="paper-research"><strong>Valuable Research Direction</strong>
<ol><li><strong>能不能系统地消除一致性力，又不引入新的偏差？</strong> 能否在每个 state 上无偏估计这股力，保留 reward 信号，同时在期望意义上抵消一致性力？或者如果不估计一致性力，能否scalable地估计 <span class="math">\(q(s)\)</span>， 从而通过调整两个分支的weight来严格per-state 抵消一致性力？如果能，稳定训练还需要恢复力吗？</li><li><strong>如果确实需要恢复力，能否让它自适应？</strong> 如果无法无偏地去掉一致性力，仍然需要恢复力来稳定训练，能否换一种更好的 guidance，配合自适应的恢复力，免去手动调节两股力强度的需求？</li></ol>
</blockquote>
<p>第一个方向的难点在于理想前向速度场未知，因此一致性力很难估计， <span class="math">\(q(s)\)</span> 估计的难度和理想前向速度场估计的难度同源。接下来我们看看 DiffusionART 如何沿第二个方向解决问题。</p>

<h3 id="zh-art-longrun">3.3 理解 DiffusionART：如何解决传统 Forward RL 的局限？</h3>

<p><strong>简单介绍一下 <a href="https://arxiv.org/abs/2610.12572">DiffusionART</a>。</strong> 在每个 prompt 组内，计算 reward 与 endpoint 的协方差，归一化到单位 RMS，得到一份共享的 guidance。把它加到 rollout 时缓存并冻结的速度上，得到 <span class="math">\(v_{\rm tgt}^{\rm ART}(s)=v_{\rm old}(s)+G(c)\)</span>。将同一批 rollout 样本分成两个不重叠的 minibatch，在反向轨迹的 state 上，用冻结的 target 更新两次，从而产生恢复力。<strong>为什么说它是 Mixed Forward-Reverse RL（混合前向–反向 RL）？因为它的 reward guidance 启发自<a href="#eq-zh-nft-mean-forces">端点回归中的 covariance guidance</a>，而它的更新实际作用在反向过程真实访问到的 state 上，避免了训练状态和推理状态的不一致。</strong></p>
<p>相比 DiffusionNFT，ART 主要改了两件事：一是 guidance 的形式，特别是它的方向；二是恢复力的形式。</p>
<h4 id="zh-nft-art-dynamics">3.3.1 Guidance：on-policy NFT 在哪一层失稳？</h4>
<p><a href="#zh-clean-self-reflow">图 7A</a> 的恒定权重实验告诉我们，一致性力本身就可能让 reward 崩溃。回到<a href="#zh-detail-1">三量两率心智模型</a>，我们来探索更微观的机制：崩溃是因为梯度spike，那on-policy NFT 的梯度spike出现在哪一层？</p>
<p>随着 OCR reward 崩溃，NFT guidance 的平均单样本响应率从最初的约 <strong>44</strong> 跳到了第 44、45 轮的 <strong>1,239 和 2,784</strong>。聚合保留率却没有类似的跃升（<a href="#zh-force-stability">图 8b–d</a>）。<strong>放大发生在聚合之前，变的是每个 state 对 guidance 的响应。</strong></p>

<figure class="figure-compact insight-plot figure-wide" id="zh-force-stability" data-figure="insight-fig6" data-paper-figure="6"><img src="/assets/blog/diffusion-rl/insight-1215-fig6.png" width="2340" height="560" alt="纯 on-policy NFT 与 ART 第一次更新的四条对比曲线" loading="lazy"><figcaption>图 8　NFT guidance 的尖峰出现在哪里？阴影标出 NFT 训练 OCR 崩溃的第 43–45 轮。依次为输出力、单样本响应率、聚合保留率和 train OCR。ART 取第一次更新。</figcaption></figure>

<p>这对理解 DiffusionART 的两个设计有什么启发？</p>
<ol>
<li><strong>能不能避开危险的 guidance 方向？</strong> <a href="#zh-clean-self-reflow">图 7A</a> 和<a href="#zh-force-stability">图 8</a> 合起来提示，模型对一致性力的响应可能变得非常敏感，引发梯度尖峰。ART 直接用 reward 与 endpoint 的协方差构造 guidance，去掉了这一项。这段时间里，ART 的单样本响应率只小幅上升（<a href="#zh-force-stability">图 8b</a>）。</li>
<li id="zh-ema-competition"><strong>当 guidance 出现尖峰，恢复力跟得上吗？</strong> NFT 调 EMA 的难点是：既要让恢复力足以抵抗尖峰时的 guidance 梯度，又不能让它在尖峰出现之前过度拖慢学习。这正是 ART 采用自适应恢复力的动机。</li>
</ol>
<h4 id="zh-restoration-rescue">3.3.2 Restoration：为什么 ART 能承受很高的响应率？</h4>
<p>EMA 通过设置 old policy 落后多少，手动调节恢复力的强度。DiffusionART 则每轮 rollout 更新两次，恢复力有两层自适应性：</p>
<ol>
<li><strong>对漂移自适应。</strong> 恢复力 <span class="math">\(-d\)</span> 的大小正比于第一次更新实际造成的漂移。</li>
<li><strong>对响应率自适应。</strong> 更重要的是，随着 guidance 的单样本响应率升高，恢复力的单样本响应率也能跟着升高（<a href="#zh-art-restoration-longrun">图 9a</a>）。</li>
</ol>
<p>为什么要区分这两点？因为即使输出力几乎不变，guidance 的参数梯度也可能出现尖峰。我们认为，能否在不牺牲效率、不手调恢复强度的情况下压住这类尖峰，关键在第二点。</p>

<figure class="figure-compact insight-plot figure-wide" id="zh-art-restoration-longrun" data-figure="insight-fig7" data-paper-figure="7"><img src="/assets/blog/diffusion-rl/insight-1215-fig7.png" width="2340" height="550" alt="ART 第二次更新中 guidance 与 restoration 的响应率、保留率及聚合梯度模长比" loading="lazy"><figcaption>图 9　ART 的恢复力能跟上 guidance 吗？每轮第二次更新，在同一批诊断 state 上比较两股力。左、中是单样本响应率和聚合保留率。右图比值大于 1 表示进入 Adam 前，恢复力的聚合梯度模长更大。</figcaption></figure>

<p><strong><a href="#zh-art-restoration-longrun">图 9a</a> 展示了 ART 恢复力的 adaptivity。为什么 guidance 变得敏感时，恢复力也能保持高响应？</strong> Guidance 要求模型做出一次变化，而恢复力要撤销的，恰好是模型刚刚做过的变化。对第二次更新中的一个 state，记速度对参数的 Jacobian 为 <span class="math">\(J_i\)</span>。第一次参数更新 <span class="math">\(\Delta\theta\)</span> 造成的速度变化及其恢复梯度为：</p>
<div class="math">\[
d_i\approx J_i\Delta\theta,\qquad
-J_i^\top d_i\approx-J_i^\top J_i\Delta\theta.
\]</div>
<p>第一次更新中，单位参数变化让输出移动最多的方向，在回去时又被强调了一次。这并不要求不同 state 的输出朝同一个方向移动。</p>
<blockquote><strong>Insight：DiffusionART 的自适应恢复力。</strong> 对漂移和单样本响应率的双重自适应，让我们不必再手动调节恢复强度。</blockquote>

<h4 id="zh-nft-art-tradeoff">3.3.3 比较 NFT 和 ART 的优劣，以及它们的适用场景</h4>

<p><strong>ART 的局限。</strong> 它用同一个 prompt 下所有 endpoint 估计出的协方差（global），近似给定每个 <span class="math">\(x_t\)</span> 的条件协方差（conditional）。两者的差距就是 <strong>Global–Conditional Covariance Gap</strong>。这个 bias 的稳定性很容易用 adaptive restoration 完全控制，但仍然会挤占 reward-improving 梯度在总梯度中的一部分份额。</p>

<p><strong>NFT 则相反。</strong> 回看<a href="#eq-zh-nft-mean-forces">双分支的分解</a>，NFT 保留了每个 state 自己的 reward covariance，却也引入了另一项偏差：重新加噪定义的理想速度 <span class="math">\(v_f(s)\)</span> 和模型实际去噪的速度 <span class="math">\(v_{\rm old}(s)\)</span> 在 post-train 场景下往往不相同（<strong>Forward–Reverse Consistency Gap</strong>）。如果两者完全一致，NFT 的 guidance 就没有这项偏差。差距越大，NFT 的一致性力就越可能打坏模型已有的能力。</p>

<p id="zh-few-step"><strong>为什么少步蒸馏后，我们更倾向于用 ART？</strong> <a href="https://arxiv.org/abs/2202.00512">少步蒸馏</a>希望模型一步走到原来多步才能到达的位置。<em>少步蒸馏要求的模型行为天然和前向一致性相悖</em>。一个直观的例子：从纯噪声只走一步，在前向一致性下，所有 initial noise（seed）都会落到同一个 endpoint（即 endpoint 分布的均值）。但在少步蒸馏下，不同 seed 应该还原出完整的 endpoint 分布。</p>

<details class="derivation paper-note" id="zh-one-step-euler">
<summary>从纯噪声只走一步，为什么每个 seed 都会落在同一个点？</summary>
<p>固定 prompt <span class="math">\(c\)</span>，采样终点 <span class="math">\(x_0\)</span> 和与它独立的新噪声 <span class="math">\(\epsilon\sim\mathcal N(0,I)\)</span>。对直线加噪路径 <span class="math">\(x_t=(1-t)x_0+t\epsilon\)</span>，生成方向的 target 是 <span class="math">\(u=x_0-\epsilon\)</span>。在 <span class="math">\(t=1\)</span>，state 就是 <span class="math">\(\epsilon\)</span>，它没有透露和它配对的是哪个终点。所以：</p>
<div class="math">\[
\begin{aligned}
v_{\rm fwd}^{\rm old}(\epsilon,1,c)
&=\mathbb E[x_0-\epsilon\mid\epsilon,c]
=\mathbb E[x_0\mid c]-\epsilon,\\
\hat x_0&=\epsilon+v_{\rm fwd}^{\rm old}(\epsilon,1,c)
=\mathbb E[x_0\mid c].
\end{aligned}
\]</div>
<p>走一个完整的 Euler 步，每个 seed 都落到同一个条件均值（见 <a href="https://arxiv.org/abs/2410.12557">Frans 等人的图 2</a>）。能生成不同样本的一步模型，必须学到依赖 seed 的位移 <span class="math">\(T(\epsilon,c)-\epsilon\)</span>，其中 <span class="math">\(T(\epsilon,c)\)</span> 是分配给这个 seed 的终点。</p>
</details>

<p>我们观察到，蒸馏后直接做 NFT，常常会破坏模型的少步生成能力。<a href="https://arxiv.org/html/2607.15273v1">Huang 等人（MeanFlowNFT，图 4）</a>也观察到，直接对几种少步模型应用 NFT，训练很快就崩了。我们认为有两种可能的干扰：</p>
<ol>
<li id="zh-state-mismatch"><strong>状态分布训推不一致。</strong> NFT 给 endpoint 重新加噪得到的 <span class="math">\(x_t\)</span>，不是reverse 过程在同一时刻常见的 state。训练与推理的 state 分布会不一致。</li>
<li><strong>一致性力干扰。</strong> 即使在同一个state上，残余的一致性力也会把模型的速度推离已经学好的大步转移所需的方向。</li>
</ol>
<p>ART 直接在少步 rollout 实际经过的 state 上训练，以学生模型自己的 <span class="math">\(v_{\rm old}\)</span> 为起点加上 reward guidance。它既不需要重新加噪来构造训练 state，也没有要求模型回到前向一致的那股力，因而避开了这两种干扰。</p>

<blockquote><strong>ART 和 NFT 的权衡。</strong> 如果模型已经接近前向一致，调好参数的 NFT 可能提供更贴合各个 state、bias 更小的 guidance。反过来，模型越偏离前向一致性，NFT 的一致性力就越可能干扰模型已经学好的去噪方式，ART 的优势也就越明显。<a href="#zh-bias-tradeoff">图 10</a> 从概念上直观地展示了这一权衡。</blockquote>

<figure id="zh-bias-tradeoff" data-figure="bias_tradeoff" class="figure-compact figure-small insight-plot"><img src="/assets/blog/diffusion-rl/nft_art_bias_tradeoff.png" width="1860" height="930" loading="lazy" alt="概念示意：NFT 的一致性偏差从零开始，随模型偏离前向一致性而上升；ART 的全局与条件协方差之差画作一条较低的水平线。"><figcaption>图 10　NFT 与 ART 的 guidance 偏差（概念示意）。横轴是模型偏离前向一致性的程度。为看清这一项的影响，图中固定了 ART 的全局与条件协方差之差。</figcaption></figure>

<h3 id="zh-art-flash">3.4 进一步提高效率：DiffusionART-Flash</h3>

<p><strong>既然 ART 用的是同一份协方差，能不能选一些时步，让它更接近每个 state 的条件协方差？</strong> 回到直线加噪过程。极端情况下，<span class="math">\(t=1\)</span> 时的 <span class="math">\(x_t\)</span> 是独立采样的纯噪声。给定 prompt，再看到这份噪声，并不会改变我们对 endpoint 的判断。这时，global 和 conditional 两个协方差恰好相等。</p>

<p>这就给了我们一个选择时步的理由：<strong>只在极高噪声的几步训练，既能减少反向传播的计算量，又有望缩小协方差的近似误差。</strong> 这就是 DiffusionART-Flash。</p>

<div class="paper-algorithm" id="zh-art-algorithm">
<p><strong>算法 2　DiffusionART-Flash 的一次训练迭代</strong></p>
<p><strong>输入：</strong>高噪声候选位置 <span class="math">\(\mathcal H\)</span>，抽取个数 <span class="math">\(m\)</span>。</p>
<ol>
<li><strong>Flash：</strong>从 <span class="math">\(\mathcal H\)</span> 均匀、不放回地抽取 <span class="math">\(m\)</span> 个位置组成 <span class="math">\(\mathcal W\)</span>，两次更新共用。</li>
<li><strong>Rollout：</strong>用当前策略 <span class="math">\(v_\theta^{(0)}\)</span> 采样完整 ODE 轨迹。对每个 prompt <span class="math">\(c\)</span> 的 <span class="math">\(K\)</span> 个终点评分，缓存 <span class="math">\(k\in\mathcal W\)</span> 处的 <span class="math">\(s_{t_k}\)</span> 和 <span class="math">\(v_\theta^{(0)}(s_{t_k})\)</span>。</li>
<li>计算每个 prompt 组内 reward 与 endpoint 的协方差，归一化到单位 RMS，得到 <span class="math">\(G(c)\)</span>。</li>
<li>在选中的位置冻结 target：<span class="math">\(v_{\rm tgt}^{\rm ART}(s_{t_k})=v_\theta^{(0)}(s_{t_k})+G(c)\)</span>。</li>
<li><strong>训练：</strong>将 rollout 样本等分为两个不重叠的 minibatch。</li>
<li>依次处理这两个 minibatch。记当前 minibatch 在 <span class="math">\(\mathcal W\)</span> 上的样本–时步对为 <span class="math">\(B\)</span>。</li>
<li>用当前策略重新计算 <span class="math">\(w(s_t)\)</span>，对下式做一次梯度更新：</li>
</ol>
<div class="math">\[
\mathcal L(B;\theta)=\frac1{|B|}\sum_{s_t\in B}w(s_t)\,
\operatorname{MSE}\!\left(v_\theta(s_t),v_{\rm tgt}^{\rm ART}(s_t)\right).
\]</div>
<p><span class="math">\(G(c)\)</span> 的定义以及 <span class="math">\(w(s_t)\)</span> 中的时步权重和 mask，见 <a href="https://arxiv.org/abs/2610.12572">DiffusionART 原文</a>。</p>
</div>

<p>回忆<a href="#zh-gate-transfer">图 4 的 LoRA gate 实验</a>，参数共享可以让没训练过的时步也受益。在 <a href="https://arxiv.org/abs/2412.03603">HunyuanVideo</a>（13B）上，Flash 每次更新只处理原来 <strong>1/8</strong> 的样本–时步对（2 步而非 16 步），训练 VQ 和 MQ 的变化曲线却和完整 ART 相近（<a href="#zh-hunyuan-art-flash">图 11</a>）。</p>

<figure class="figure-compact insight-plot figure-small" id="zh-hunyuan-art-flash" data-figure="hunyuan_art_flash_comparison" data-paper-figure="8"><img src="/assets/blog/diffusion-rl/insight-1215-fig8.png" width="2340" height="660" alt="HunyuanVideo 上完整 ART 和 Flash 的 VQ、MQ 训练曲线" loading="lazy"><figcaption>图 11　只训练两个高噪声位置与训练全部 16 步的对比。左为视觉质量、右为运动质量，两个 reward 等权。两种方法都生成完整轨迹，横轴为训练 step。</figcaption></figure>

<div hidden="hidden" data-box-start="flash"></div>

<p><strong>Flow-GRPO-Fast 和 ART-Flash 对时步选择一样敏感吗？</strong> 在视频任务中，Flow-GRPO-Fast 选错窗口，reward 可能几乎不涨。相比之下，ART-Flash 在高噪声区内对具体选哪几步不太敏感。我们的实验里，甚至只训练第一步也能取得和全轨迹训练相近的效果。</p>

<div hidden="hidden" data-box-end="flash"></div>

<blockquote class="paper-recipe"><strong>实践配方 · DiffusionNFT</strong>
<ol>
<li>一起调 <span class="math">\(\beta\)</span> 和 EMA 的滞后程度，平衡 guidance 与恢复力对梯度的贡献。</li>
<li>每轮只更新一次时，仔细调 EMA。更新两次时，第二次更新本身就提供恢复力。根据我们的经验，通常只需要一点 EMA 滞后，但早期 reward 可能上升得慢些。</li>
<li>训练顺序可以选择时，先做 NFT，再做少步蒸馏。</li>
</ol>
<strong>实践配方 · DiffusionART</strong>
<ol>
<li>推荐用 DiffusionART-Flash，保留完整 rollout，在噪声水平 <span class="math">\([0.95,1]\)</span> 随机抽两步训练。更新成本大幅降低，reward 提升效率和稳定性相近。DiffusionART算法不需要刻意调参。</li>
<li>缓存反向 rollout 的速度，训练时直接复用，避免第二次更新时为每个 state 额外做一次旧模型 forward。</li>
<li>Prompt 数量很重要。把 rollout 拆成两批时，在每个 prompt 内按轨迹拆，让两个 minibatch 都保留完整的 prompt 覆盖。</li>
</ol></blockquote>
<p>音视频联合生成时，两条流可以分别选时步。MiniMax-H3 的具体配方和六项 reward 曲线见<a href="#zh-mini-h3-flash-rewards">补图 2</a>。</p>

<details class="derivation paper-note" id="zh-minimax-recipe">
<summary>MiniMax-H3 的音视频训练配方和六条 reward 曲线</summary>
<p>在 <a href="https://github.com/vanzll/DiffusionART/blob/main/docs/minimax-h3.md">MiniMax-H3</a> 上用六个音视频 reward 做全参数微调。每轮 rollout 用 32 个 prompt，每个 prompt 生成 8 个片段。分辨率 864 × 480，24 fps，124 帧（约 5 秒），10 步 ODE 去噪。</p>
<p><strong>时步选择。</strong> 每轮在视频前 4 步（<span class="math">\(\sigma\in[0.966,1]\)</span>）和音频前 3 步（<span class="math">\(\sigma\in[0.923,1]\)</span>）中分别随机选 2 步。两条流独立、不放回采样，各自只在选中的时步计算 loss，两个 loss 等权平均。</p>
<p><strong>奖励与更新。</strong> VideoAlign 和 HPSv3 只用于视频，AudioBox 和 CLAP 只用于音频，DeSync 和 ImageBind 两路共用。同一 prompt 的 8 个片段中，各项 reward 分别减去自己的均值，再除以自己的标准差。用标准化后的分数构造两路 ART covariance target：</p>

<div class="math" data-equation="h3-flash-reward-mix">
\[
\begin{aligned}
R_{\rm video}&=\mathrm{VideoAlign}+1.5\,\mathrm{HPSv3}+\mathrm{DeSync}+0.5\,\mathrm{ImageBind},\\
R_{\rm audio}&=0.5\,\mathrm{AudioBox}+\mathrm{CLAP}+\mathrm{DeSync}+0.5\,\mathrm{ImageBind}.
\end{aligned}
\]
</div>

<p>每条流都用全部 8 个样本估计并冻结自己的 covariance guidance，再按每个 prompt 的 4 + 4 个不重叠样本做两次更新。AdamW 学习率为 <span class="math">\(10^{-5}\)</span>，对冻结参考速度的 MSE 系数为 <span class="math">\(10^{-3}\)</span>；这是这次运行实际用的值。</p>

<figure class="figure-compact insight-plot figure-wide" id="zh-mini-h3-flash-rewards" data-figure="mini_h3_flash_rewards" data-paper-figure="13"><img src="/assets/blog/diffusion-rl/insight-1215-fig13.png" width="2340" height="980" alt="MiniMax-H3 的 VideoAlign、HPSv3、AudioBox、CLAP、DeSync 和 ImageBind 曲线" loading="lazy"><figcaption>补图 2　同一次 64 GPU 训练中的六项原始 reward，未做 prompt 组内归一化。横轴为 rollout，context parallelism 为 2。</figcaption></figure>
</details>

<h2 id="zh-recipes" data-section-key="recipes">4. Case Studies：什么时候力的大小才重要？</h2>

<blockquote id="zh-detail-11"><strong>Insight：什么时候一股力的强弱才重要？</strong> 回到我们的心智模型，贯穿全文的是两个问题：每股力有多强？它们如何竞争？正如<a href="#zh-detail-2">讨论相对尺度时</a>看到的，当一股力和另一股力发生竞争时，它的强弱才格外重要。下面看两个实际的例子。</blockquote>

<h3 id="zh-force-competition-role">4.1 如何调节 DiffusionNFT 的 β？</h3>
<p>在 DiffusionNFT 中，<span class="math">\(\beta\)</span> 控制 guidance 的尺度。看一个令人费解的实验：关掉 EMA，这样只有在第二次更新时才会产生恢复力。我们分别在每轮更新一次和两次的情况下改变 <span class="math">\(\beta\)</span>。如果每次rollout只更新一次，两种setting下的reward 上升速度几乎没变；如果每次rollout更新两次（第二次更新是off-policy的），差别就很大了：<span class="math">\(\beta=0.1\)</span> 比 <span class="math">\(\beta=1\)</span> 学得快得多，但也更不稳定（<a href="#zh-force-competition">图 12A</a>）。</p>

<figure class="figure-compact insight-plot figure-wide" id="zh-force-competition" data-figure="force_competition" data-paper-figure="9"><img src="/assets/blog/diffusion-rl/insight-1215-fig9.png" width="2340" height="750" alt="第一次更新的位移相近，第二次更新的梯度竞争不同" loading="lazy"><figcaption>图 12　A：每轮一次更新（实线）和两次不重叠更新（虚线）的 train OCR，横轴为 optimizer step。B：第一次更新后速度变化的 MSE，以及第二次更新时恢复梯度与 guidance 梯度的模长比。</figcaption></figure>

<p><strong>为什么每次rollout多更新一次模型，β 的作用就变了？</strong> 因为off-policy会带来restoration恢复力，从而带来恢复力和reward guidance力的竞争，把绝对尺度变成相对尺度。把<a href="#eq-zh-nft-three-force">三股力的分解</a>同除以 <span class="math">\(2\beta^2\)</span>：</p>

<div class="math" data-equation="mirror-relative-scale" data-paper-equation="26">
\[
\frac{f}{2\beta^2}=
\underbrace{\frac{2r-1}{\beta}(u-v_{\rm old})}_{\text{guidance}}
-\underbrace{(v_\theta-v_{\rm old})}_{\text{restoration}}.
\]
</div>

<p><strong>第一次更新，</strong><span class="math">\(v_\theta=v_{\rm old}\)</span>，没有恢复力。只有 guidance 时，改变它的尺度只是改变整体梯度尺度，而 <a href="https://arxiv.org/abs/1412.6980">Adam</a> 对此近似不敏感。两组实验中模型移动的幅度几乎一样：<span class="math">\(\beta=1\)</span> 和 <span class="math">\(0.1\)</span> 时，速度变化的 MSE 分别为 <strong>0.002318 和 0.002311</strong>（<a href="#zh-force-competition">图 12B</a>）。</p>
<p><strong>第二次更新，</strong>guidance 和恢复力开始竞争。这时 <span class="math">\(\beta\)</span> 决定两者的相对尺度。把 <span class="math">\(\beta\)</span> 从 1 降到 0.1，恢复相对 guidance 的系数缩小到十分之一。测到的梯度模长比也从 <strong>4.85 降到 0.78</strong>。换句话说，<span class="math">\(\beta=1\)</span> 时恢复力更强，<span class="math">\(\beta=0.1\)</span> 时 guidance 更强。这就解释了两次更新时，为什么不同的 <span class="math">\(\beta\)</span> 会带来学习效率和稳定性的差异（见<a href="#zh-nft-anchor-figure">补图 3</a>）。</p>

<details class="derivation paper-note" id="zh-restoration-case">
<summary>如果只看输出力，会得出什么结论？</summary>
<p>只看输出力，恢复力似乎弱到不值得考虑。但在没有 EMA、<span class="math">\(\beta=1\)</span> 的 NFT 上，增加第二次更新后，OCR 首次达到 0.9 所需的 optimizer steps 从 21 增至 320，慢了约 15 倍。看梯度就明白了：恢复力的输出 RMS 只有 guidance 的约九分之一，聚合参数梯度模长却接近它的五倍。</p>

<figure class="figure-compact insight-plot figure-small" id="zh-nft-anchor-figure" data-figure="nft_arxiv_restoration" data-paper-figure="12"><img src="/assets/blog/diffusion-rl/insight-1215-fig12.png" width="2340" height="740" alt="第二次更新的效率差异及恢复力从输出到参数梯度的尺度反转" loading="lazy"><figcaption>补图 3　A：每轮更新一次与两次，达到相同 OCR 阈值所需的步数。B：在第二次更新时比较输出力和聚合梯度，两组分别以 guidance 为 1。</figcaption></figure>
</details>

<h3 id="zh-force-comparison">4.2 如何调节 KL 正则的强度？</h3>
<p>要不要加 KL，和 Diffusion RL 算法是两个垂直维度。同一份 reference 正则可以加在不同的 policy loss 上。这些 loss 的单样本响应率和聚合保留率不同，所以同样大小的输出力，未必能产生同样大的聚合参数梯度。</p>
<p>只有 policy （reward guidance）力时，整体缩放对 AdamW 的影响很小。加上 reference 正则后，问题就变成了：它和 guidance 相比有多强？两股力各自产生了多大的梯度？</p>
<p><a href="#zh-three-layer-probe">表 2</a> 给出了一个大致的量级。NFT guidance 的单样本响应率约为 Flow-GRPO 的 <strong>11 倍</strong>，ART 又约为 NFT 的 <strong>3 倍</strong>。但三者的聚合保留率很接近，都在 <strong>25%–30%</strong>。恢复力和 reference MSE 的响应率更高，聚合后保留的比例也略高，约为 40%。</p>

<figure id="zh-three-layer-probe" class="figure-compact force-summary" data-figure="force_measured_overview">
<div class="force-table-scroll" tabindex="0" role="region" aria-label="五类力、六项测量：三量两率实验结果">
<table class="force-table paper-force-table">
<thead><tr><th scope="col">力 / 来源</th><th scope="col">输出力<br>F</th><th scope="col">单样本梯度<br>P</th><th scope="col">聚合梯度<br>A</th><th scope="col">单样本响应率<br>P/F</th><th scope="col">聚合保留率<br>A/P</th></tr></thead>
<tbody>
<tr data-component="guidance"><th class="force-kind" scope="row">Flow-GRPO Policy Loss</th><td>0.863</td><td>3.29</td><td>0.978</td><td>3.8</td><td>29.7%</td></tr>
<tr data-component="guidance"><th class="force-kind" scope="row">DiffusionNFT Policy Loss</th><td>4.08</td><td>169</td><td>41.7</td><td>41.4</td><td>24.7%</td></tr>
<tr data-component="guidance"><th class="force-kind" scope="row">DiffusionART Policy Loss</th><td>4.30</td><td>553</td><td>150</td><td>128.6</td><td>27.1%</td></tr>
<tr data-component="restore"><th class="force-kind" scope="row">EMA 恢复力</th><td>0.765</td><td>107</td><td>39.8</td><td>139.7</td><td>37.2%</td></tr>
<tr data-component="restore"><th class="force-kind" scope="row">第二次更新恢复力</th><td>0.567</td><td>78.2</td><td>32.7</td><td>137.9</td><td>41.8%</td></tr>
<tr data-component="reference_mse"><th class="force-kind" scope="row">Reference MSE</th><td>0.435</td><td>63.4</td><td>25.8</td><td>145.6</td><td>40.6%</td></tr>
</tbody>
</table>
</div>
<figcaption>表 2　输出力大小并不能给它们对参数的影响排序。F、P、A 的单位均为 10⁻³。表中展示的是本组诊断的相对量级。</figcaption></figure>

<details class="derivation paper-note" id="zh-flow-force-mapping">
<summary>为什么 Flow-GRPO 的单样本响应率比端点回归低这么多？</summary>
<p>固定一个 state <span class="math">\(s_i\)</span>，令非零输出力 <span class="math">\(f_i=-\nabla_{v_\theta}\ell_i\)</span>。它的响应率为：</p>
<div class="math">\[
\frac{\|J_i^\top f_i\|_2}{\|f_i\|_2}
=\left\|\sum_{d=1}^{D}\frac{f_{i,d}}{\|f_i\|_2}\,\nabla_\theta v_{\theta,d}(s_i)\right\|_2.
\]</div>
<p>每个输出坐标都在参数空间里投了一票。每一票都是一个矢量，所以即便只有一个 state，这 <span class="math">\(D\)</span> 票也可能互相抵消。</p>
<p>在 old policy 处，Flow-GRPO 的速度 target 与预测相差一个缩放后的各向同性高斯噪声。各坐标的探索噪声相互独立。Advantage 能缩放或翻转整股力，却不能替某个坐标单独选符号。依赖同一组参数的坐标因此可能互相拉扯。</p>
<p>相比之下，NFT 的 guidance 来自采样终点，ART 的 guidance 来自 reward 与终点的协方差。坐标之间的相关性携带了终点分布的流形信息。直观上，这些方向可能更符合模型能一起改变的模式，坐标间的抵消也就更少。</p>
</details>

<details class="derivation paper-note" id="zh-realized-change">
<summary>为什么恢复力和 reference MSE 能有很高的单样本响应率？</summary>
<p>和随机探索不同，拉回旧模型的力沿着模型已经实现过的位移。一个小的参数变化 <span class="math">\(\Delta\theta\)</span> 在 <span class="math">\(s_i\)</span> 处产生 <span class="math">\(d_i\approx J_i\Delta\theta\)</span>。恢复力沿着 <span class="math">\(-d_i\)</span>，它的响应率为：</p>
<div class="math">\[
\frac{\|J_i^\top d_i\|_2}{\|d_i\|_2}.
\]</div>
<p>这次位移本身就是样本梯度聚合后的结果。响应率高的力往往能在总梯度中占更大的份额，而输出对参数更敏感的方向，也往往对 <span class="math">\(d_i\)</span> 贡献更大。沿这个方向撤回，单位输出力就有可能产生很大的参数梯度，甚至还没到跨 state 聚合这一步。</p>
<p>同样的直觉也适用于 reference MSE，只是它拉回的是固定的参考模型，不是最近的 old policy。连续空间中，不同方向对参数的敏感程度可以相差很大，给 Flow-GRPO 调好的系数未必适合 NFT 或 ART。</p>
</details>

<p id="zh-kl-match"><strong>那么，要把 reference 和 policy 梯度调到同一个量级，系数要多大？</strong> 这里直接用模型输出的 MSE 作为 reference 正则（即这里说的“KL”）。用<a href="#zh-three-layer-probe">表 2</a> 中同一份 reference 梯度来算：</p>
<div class="math">\[
\lambda_{\rm match}=\frac{A_{\rm guidance}}{A_{\rm ref}}
=\begin{cases}
0.978/25.8\approx 0.0379 & \text{Flow-GRPO},\\
41.7/25.8\approx 1.62 & \text{DiffusionNFT},\\
150/25.8\approx 5.81 & \text{DiffusionART}.
\end{cases}
\]</div>
<p>三种算法的聚合保留率相近，差异主要来自截然不同的单样本响应率。这三个数是为了帮助理解而做的离线等模长换算，不是推荐的训练系数。</p>
<blockquote><strong>Insight：对齐梯度，不是对齐 loss。</strong> 只比较 KL 和 policy loss 的数值，跳过了单样本响应和跨 state 聚合这两步。调 <span class="math">\(\lambda\)</span> 时，应该比较的是两股力真正竞争的地方：聚合梯度模长 <span class="math">\(\lambda A_{\rm ref}\)</span> 和 <span class="math">\(A_{\rm guidance}\)</span>。</blockquote>

<h2 id="zh-conclusion">5. 结语</h2>
<p>扩散模型为理解连续生成空间中的策略优化提供了一个很好的载体。我们以高维视觉生成为例，建立了一套统一的心智模型，把模型输出上受到的力，和最终更新策略的梯度联系起来。</p>
<p>基于这套心智模型，我们探究了不同 Diffusion RL 范式的基本思想、优势与局限，也讨论了 off-policy 策略和 KL 调参等共性问题。希望这些 insight 能启发后续关于连续空间策略优化的研究，也能帮助 Diffusion RL 在工业界落地。</p>
