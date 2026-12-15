<p>这篇 blog 关注 diffusion / flow-matching models：以视觉生成为场景，理解这类连续时间生成模型的策略优化，探索高效、稳定的训练配方 （下文把这类基于奖励的优化统称为 <strong>Diffusion RL）</strong>。从奖励信号怎样变成模型更新出发，常见方法可以分成三类：</p>

<ol><li><strong>基于反向过程的 RL</strong>，如 <a href="https://arxiv.org/abs/2505.05470">Flow-GRPO</a>：把去噪过程看成一串 action，用生成结果的 reward 来指导这些 action 的策略更新。</li><li><strong>基于前向过程的 RL</strong>，如 <a href="https://arxiv.org/abs/2509.16117">DiffusionNFT</a>：给生成结果打分，再对它们加噪，把奖励反馈转成前向过程上的回归训练。</li><li><strong>通过奖励模型反传梯度</strong>，如 <a href="https://arxiv.org/abs/2304.05977">ReFL</a>：让奖励梯度穿过生成过程，直接指导模型更新。</li></ol>

<p>前两类通常只需要奖励模型给出分数，不要求它可微，可适用于更多场景（比如Gemini 3.1 Pro这种API reward model）；第三类需要沿奖励计算路径反传梯度 （只适用于自己训练的或者开源的reward model）。<strong><span>本文聚焦前两类问题，以及结合前向和反向范式的范式（如DiffusionART，也就是我之前的工作），洞悉它们的精神，以及局限。</span> 在全文开始之前， 先精炼总结一下本文旨在传达的洞见， 希望能够启发未来的学术研究或者业界落地应用：</strong></p>

<blockquote class="takeaways">
<ul>
<li><strong>对所有Diffusion RL范式适用的一套分析心智模型：</strong> “三量两率+相对尺度”梯度分析法，用以本质地分析所有Diffusion RL算法的性质和Failure Modes。 <a href="#zh-target">§1</a>、<a href="#zh-force-comparison">§3.3.1</a></li>
<li><strong>理解反向RL：</strong>
<ul>
<li>反向去燥是一个特殊的马尔可夫决策过程，Group-based方法的局限如何被这种特殊性放大。 <a href="#zh-detail-5">§2.3</a></li>
<li>训练差的位置的样本如何通过样本间梯度竞争影响反向RL的训练效率 <a href="#zh-detail-4">§2.2</a></li>
<li>收益出现的位置不仅仅是被训练的位置 <a href="#zh-detail-6">§2.4</a></li>
<li>形式化并理解Flow-GRPO-Fast： 训练更正确的位置， 然后把收益带给没被训练到的位置。 <a href="#zh-detail-7">§2.5</a></li>
</ul>
</li>
<li><strong>理解前向RL：</strong>
<ul>
<li>前向RL的本质梳理 <a href="#zh-detail-8">§3.1</a>、<a href="#zh-nft-objective-equivalence">§3.2.1</a></li>
<li>理解前向RL的根本局限： Objectives 里面多出来的一项隐式的自一致性误差 <a href="#zh-detail-9">§3.2.2</a></li>
<li>理解 NFT 的 off-policy 更新为何会产生恢复力，以及它和 on-policy 更新的区别。 <a href="#zh-nft-restoration-role">§3.2.3</a></li>
<li>根据3.2 和 3.3 理解 DiffusionNFT 的负分支、reward centering 和 old-policy anchor。 <a href="#zh-detail-9">§3.2.2</a>、<a href="#zh-nft-restoration-role">§3.2.3</a></li>
</ul>
</li>
<li><strong>从“三量两率”视角理解连续时间-空间生成模型RL里不同力的强弱</strong>
<ul>
<li>以此理解Forward-Process RL的失稳来源， 以及Reverse-Process RL效率低下的原因。 <a href="#zh-force-comparison">§3.3.1</a></li>
<li>加深理解Off-Policy的恢复力如何工作， 以及一些稳定性措施（如KL正则）如何调参。 <a href="#zh-force-competition-role">§3.3.2</a></li>
<li>从这个视角理解DiffusionART 能够高效稳定训练 <a href="#zh-art-longrun">§3.3.1</a></li>
</ul>
</li>
</ul>
</blockquote>

<h2 id="zh-target" data-section-key="target">1. 连续生成过程 RL 的核心心智模型</h2>

<p><strong>所有前向与反向 Diffusion RL算法， 其训练接口都是带符号的MSE loss</strong>。一个 MSE 项的一头是 policy 的输出（通常是去噪速度场 <span class="math">\(v_\theta\)</span>），另一头是无梯度的目标速度场 target <span class="math">\(v_{\rm tgt}\)</span>。设D是输出元素数量（维度），带Diffusion RL 算法的 loss 与它提供的力可以表示为 <span class="math" data-equation="force">\(\ell=\frac{\lambda}{D}\|v_\theta-v_{\rm tgt}\|^2\); \(f=-\nabla_{v_\theta}\ell=\frac{2\lambda}{D}(v_{\rm tgt}-v_\theta)\)</span>。λ是算法决定的带正负符号的系数，λ &gt; 0 把输出拉向 target，λ &lt; 0 把输出推离 target。我们称这个 <span class="math">\(f\)</span> 为输出空间的力，这里的“力”就是 loss 对速度场的<strong>负梯度</strong>；不同Diffusion RL算法， 本质上是在三处的定义不同：1. <span class="math">\(v_\theta\)</span>所作用的状态s 2.  <span class="math">\(v_{\rm tgt}\)</span> 3. λ的值和符号。但相同的地方是：训练可以理解为各个中间 state 上力的聚合作用。</p>

<p><strong>Target 是梯度提供器，不是目的地。</strong> Flow matching 已经给过我们一个例子：同一个含噪 state 对应多个经过它的前向速度场，MSE 的最优预测是它们的条件均值（<a href="https://arxiv.org/abs/2210.02747">Flow Matching</a>），不可能同时到达每个 target。Post-training 构造的 target 也不必是我们最终想要的速度场；它只负责提供改善 reward 的“力”的大小和方向， 并体现在梯度上。</p>

> **Insight：不必到达 target，也能学到有用的变化。** 分析训练时，先看 target 提供了什么力，而不是把拟合它当成最终任务。

<p></p>

<h3 id="zh-detail-1">1.1 从各个 state 的力，到共享参数的合力： 三量两率心智模型</h3>

<p>从各个state的力到共享参数的合力，中间有三层：<strong>输出力 → 单样本参数梯度 → 跨 state 梯度聚合</strong>。固定模型与训练状态 sᵢ（包括 prompt、latent 和 timestep），记 Jᵢ 为输出对参数的 Jacobian，<span class="math">\(f_i\)</span> 为输出空间的力，gᵢ 为参数空间的梯度：</p>

<div class="math" data-equation="chain">
\[
\begin{aligned}
J_i &= \frac{\partial v_\theta(s_i)}{\partial\theta},\\
f_i\;&\longrightarrow\;g_i=J_i^\top f_i
\;\longrightarrow\;\bar g=\frac{1}{N}\sum_{i=1}^{N}g_i.
\end{aligned}
\]
</div>

<p>N 是样本数，固定样本权重已包含在 fᵢ 中。在同一模型和同一批状态上，梯度 <span class="math">\(g\)</span> 的聚合可以被理解为 <strong>向量和， 同理，也可以使用向量分解的心智模型，把一个力分解成多个component， 来分析多个力聚合的时候，有哪些成分（component）会抵消， 哪些成分不会相互抵消</strong>。很大的输出力，经过 Jacobian 可能只留下很小的参数方向；各样本的参数梯度聚合的时候， 模长不能直接相加， 因为它们有不同的方向。相反方向的梯度可能相互抵消。</p>

<p>后面的实验会用到这三个“量”带来的两个“率”，从直觉上：单个 state 的响应率是它自己的梯度模长除以输出力模长，衡量作用到这个state上的力的梯度敏感度。聚合保留率衡量不同state上的同一个源头的力的梯度经过聚合求平均之后， 剩下了多少。</p>

<figure class="figure-compact" data-figure="force_overview"><img src="/assets/blog/diffusion-rl/force_overview.png" alt="图1：梯度映射、聚合与相对尺度" loading="lazy" width="2400" height="864"><figcaption>图1：梯度映射、聚合与相对尺度。上：输出力经 Jacobian 映射，再跨 state 聚合。下：整体缩放保持合力方向，相对加权改变方向；s = g₁ + g₂。分项力的相对尺度决定合力代表谁。</figcaption></figure>

<p></p>

<h3 id="zh-detail-2">1.2 相对尺度比绝对尺度更重要，因为它不会被优化器抹去</h3>

<p><strong>优化器和梯度裁剪处理的是聚合后的合力</strong>。合力的所有分项一起乘同一个正数，合力方向不变；只放大其中一项，通常会改变合力方向。常用的现代优化器，如AdamW和Muon， 对整体尺度都近似不敏感， 所以如果给<span>每一个分项 loss 都乘以同一个正数</span>， 不会显著影响训练，但是梯度聚合前所有分项的相对尺度会直接显著影响训练。</p>

<details class="derivation">
<summary>Adam / AdamW 的整体尺度近似不变性</summary>

<p>记第 n 次更新的聚合 loss 梯度为 hₙ。<a href="https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html">AdamW</a> 用它的一阶、二阶移动平均构造更新（所有乘除与平方都逐元素进行）：</p>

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

<p>其中 <span class="math">\(\widehat m_n=m_n/(1-\beta_1^n)\)</span>、<span class="math">\(\widehat q_n=q_n/(1-\beta_2^n)\)</span> 是偏差修正，ηₙ 是学习率，λ_w 是独立的 weight decay。若整段梯度历史都乘同一个正数 c，一阶矩乘 c，二阶矩乘 c²，更新中的 <span class="math">\(c/\sqrt{c^2}\)</span> 就抵消了。这直觉上解释了整体尺度的近似不敏感；但 <span class="math">\(h_n\)</span> 是聚合后的梯度，而内部的梯度成分的占比是 AdamW 无法看到的。</p>

<p>具体地，从零矩状态出发，递推得到 <span class="math">\(m'_n=c m_n\)</span>、<span class="math">\(q'_n=c^2q_n\)</span>；偏差修正也保留这个关系。于是缩放后的更新比值为 <span class="math">\(\widehat m'_n/(\sqrt{\widehat q'_n}+\epsilon)=\widehat m_n/(\sqrt{\widehat q_n}+\epsilon/c)\)</span>。忽略 ε 时严格抵消；保留 ε 时近似成立。</p>

<p>Muon 对矩阵更新方向做近似正交化，也有类似的整体尺度不敏感性。</p>

</details>

<p>因此，<strong>同样参与 loss，不等于同样影响更新</strong>。许多强而不相关的方向，还会稀释一个有用方向在合力中的占比。</p>

<blockquote><strong>Insight：并不是每个力都对reward有用，而有用方向必须在合力中活下来，并且尽量在总梯度占据主导。</strong> 分析 Diffusion RL，可以使用“向量分解与向量和”的心智模型，要看各个 state 上的 action 被怎样推拉、这些力怎样映射到参数，以及聚合之后谁主导、什么力成分被抵消。这是后文理解 Reverse RL 和 Forward RL 的共同起点。</blockquote>

<h2 id="zh-reverse" data-section-key="reverse">2. Reverse RL：为什么训练更少的 action，反而会学得更好？</h2>

<h3 id="zh-detail-3">2.1 Preliminary：Reverse-Process RL</h3>

**从确定的去噪，到可计算概率的 action。** 全文规定 t=1 是噪声端，t=0 是数据端，去噪从 1 走向 0。为与前文“拉向生成目标”的方向一致，这里 vθ 表示生成方向的速度；它与 <a href="https://arxiv.org/html/2505.05470v1#S4.SS2">Flow-GRPO 原文</a>沿加噪时间定义的速度差一个负号。令 r=1−t 为向前增长的生成时间。原来的 ODE 是确定的；Flow-GRPO 加入随机探索，同时修正漂移：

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

<p>c 是 prompt，Wᵣ 是 Wiener 过程，σₜ 控制探索强度；精确速度场下，这个连续时间 SDE 与 ODE 的边缘分布一致。第 k 个转移的噪声时间为 tₖ，步长 <span class="math">\(\delta_k=t_k-t_{k+1}>0\)</span>。Euler–Maruyama 离散化后，state <span class="math">\(s_{i,k}=(c,t_k,x_{i,k})\)</span> 的 action <span class="math">\(a_{i,k}=x_{i,k+1}\)</span> 就有高斯概率密度：</p>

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

<p>以下只讨论 <span class="math">\(0<t_k<1\)</span>、σₜ>0 的随机转移；确定性端点不能直接代入这个密度。固定采样出来的 state 和 action，对 D 维 action，log density 是：</p>

<div class="math" data-equation="reverse-density">
\[
\log\pi_\theta(a_{i,k}\mid s_{i,k})
=-\frac{D}{2}\log(2\pi\sigma_{t_k}^2\delta_k)
-\frac{\|a_{i,k}-\mu_\theta(s_{i,k})\|^2}{2\sigma_{t_k}^2\delta_k}.
\]
</div>

**终点 reward 怎样训练每个 action？** 同一 prompt 采样 G 条轨迹。终点 reward 在组内减均值、除标准差，得到固定的 advantage Aᵢ，再用新旧策略的密度比构造 PPO 裁剪 loss。G 是轨迹组大小，k 是时步编号，m 是训练时步数。这里先不展开参考策略正则项：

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

<p>正 advantage 拉向采样 action 对应的 velocity target，负 advantage 推离它；<strong>力的相对尺度还乘着 wₖ，并不只是 advantage。</strong></p>

<h3 id="zh-detail-4">2.2 哪些action真正在控制更新？</h3>

<p>上面的 MSE 已经给出了线索：即使同一条轨迹的 Aᵢ 相同，不同 timestep 仍有不同的 wₖ、target 残差和 Jacobian。根据 <a href="#eq-zh-chain">梯度映射与聚合公式</a>，最终的合力取决于这些分项向量。我们直接测量谁在合力中留下了方向。</p>

<p>我们测了各训练denoising timestep的action的梯度模长，以及它与合力的 cosine。在一个 microbatch 的探针实验中，最后一个位置与合力的平均 cosine 为 0.948，第一个接近零。后期位置基本决定了合力方向。</p>

<figure id="zh-reverse-gradients" class="figure-compact" data-figure="reverse_gradients"><img src="/assets/blog/diffusion-rl/reverse_gradients_compact.png" alt="图2：逐位置梯度模长与合力方向" loading="lazy" width="2400" height="810"><figcaption>图2：逐位置梯度模长与合力方向。浅线为 43 次探针测量，粗线为均值；测量对象是第一个 microbatch 的梯度，cosine 相对于该 microbatch 的合力。位置 0 → 8 对应从高噪声到低噪声。</figcaption></figure>

<p>全文规定去噪从 t=1 走向 t=0，越靠近 1，越代表高噪声。</p>

<p>相邻位置的平均 cosine 只有 0.003，说明平均协同很弱，<span>但平均值接近零不代表每一对都正交。</span>但更重要的现象是，早期方向虽然也被训练，合力却几乎没有沿着它们走。</p>

<blockquote><strong>Observation：覆盖不等于贡献。</strong> 训练一个 action，不保证它的方向有影响。在这组探针里，早期 action 也参与了训练，但后期梯度完全主导了合力。</blockquote>

<p><strong>分母给低噪声 action 更大的相对权重。</strong> Flow-GRPO 原文使用 <span class="math">\(\sigma_t=\alpha\sqrt{t/(1-t)}\)</span>，α 是固定探索系数。代入 <a href="#eq-zh-reverse-mse" data-equation-ref="reverse-mse">MSE 权重</a>：</p>

<div class="math" data-equation="reverse-weight">
\[
w_k=\frac{\delta_k(1+\alpha^2/2)^2}{2\alpha^2}\frac{1-t_k}{t_k}.
\]
</div>

<p>在 old policy 处、步长和 advantage 相同时，采样 target 到预测的典型距离正比于 <span class="math">\(\sigma_t\)</span>，而 <span class="math">\(w_k\propto1/\sigma_t^2\)</span>。所以典型输出力（权重乘以距离）反而正比于 <span class="math">\(1/\sigma_t\)</span>， 也就是t更小的位置典型输出力的大小越大。实测合力严重倾向后期低噪声区域action，正是这种隐式加权值得警惕的表现。</p>

<h3 id="zh-detail-5">2.3 理解去噪过程：一个特殊的马尔可夫决策过程（MDP）</h3>

一张几乎生成完的图，下一步可能很难改变其质量，却仍然收到整条轨迹的 advantage。

<p><strong>这时，Group-based方法的训练信号主要在奖励“这个 action 接手了什么状态”，而不是“这个 action 做出了什么贡献”。这是直觉解释， 下面从理论层面解释：</strong></p>

<p></p>

<p><strong>Group advantage 多带了什么？</strong> 对只有终点 reward 的去噪 MDP，记第 i 条轨迹在第 k 步的 state、action 为 sᵢ,ₖ、aᵢ,ₖ，终点 reward 为 Rᵢ。采用标准强化学习中 MDP 对应的价值函数概念 <span class="math">\(V(s)\)</span> 和 <span class="math">\(Q(s,a)\)</span>：Qₖ(s,a) 是采取这个 action、再按 rollout policy 继续生成后的期望 reward；Vₖ(s) 是在同一 state 下，对该 policy 的不同 action 取平均。真正属于当前 action 的 advantage，与 prompt group 给出的信号分别是：</p>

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

<p><strong>不同轨迹已经携带的价值差异越大，group baseline 对各个 state 的错配就越大。</strong></p>

**实验：固定 state，再看动作还能改变多少。** 在选定时步，保留同一 prompt 下的 P 个 prefix（各固定一个 state），每个分叉 M 次并打分。同 prefix 的分支构成一组；只在第 1 或第 8 步随机采样不同 action，其余位置用 ODE。终点 reward 记为 Rₚ,ⱼ⁽ᵏ⁾。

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

早期的组内 / 组间 STD 为 **0.4543 / 0.3651**；晚期变为 **0.1709 / 0.5179**，相对大小反转。

<figure id="zh-shared-noise" class="figure-compact" data-figure="prefix_spread"><img src="/assets/blog/diffusion-rl/prefix_spread_compact.png" alt="图3：Prefix reward spread 与共享 initial noise 的学习曲线" loading="lazy" width="2400" height="990"><figcaption>图3：左，同 prefix 内的 reward STD 均值，与不同 prefix 平均 reward 的 STD；Early / Late 对应第 1 / 8 步分叉。右，组内共享 vs 独立 initial noise，全部时步训练。</figcaption></figure>

<p>各 prefix 的平均 reward 估计其在 probe 策略下的 V，因此组间 STD 的平方对应 <a href="#eq-zh-credit-variance">state-value 方差</a> 估计。结果支持：<strong>去燥晚期 state 价值差异更大，用一个 group mean 替代各自的 V，错配也更重。回到之前的直觉语言： RL优化的是action，但是越到去燥晚期， group based方法分配给某个(s,a) 的credit 越倾向于state本身的credit， 而非action，导致低噪声区域的group-based credit assignment 天然更差。</strong></p>

<p></p>

<p>Diffusion RL 和 LLM RL 还有一个区别是，在第一个 action 之前，initial noise 就已带来不同的起点价值。我们的实验发现，不同 initial noise 的价值差异在视频里面更为明显。根据<a href="#eq-zh-credit-variance" data-equation-ref="credit-variance">状态价值方差公式</a>，这会增加 advantage 估计误差，使得 credit assignment 变弱。让一个 prompt group 共享一个 initial noise 是一个解决方案。<a href="#zh-shared-noise">图3右</a>展示了这一对照：在 logged step 240，共享 initial noise 的 eval 为 <strong>0.656</strong>，独立 noise 对照为 <strong>0.527</strong>，支持先控制起点差异，再比较 action 的贡献。</p>

<p><strong>把Group-based baseline换成 state baseline，会发生什么？</strong> 我们保留 Flow-GRPO 的 PPO 裁剪目标，用 critic 预测各个 state 的价值，将 advantage 改为基于 <span class="math">\(R_i-\widehat V_k(s_{i,k})\)</span> 的估计。这个历史版本的早期 train、eval reward 都升得更快：logged step 240，eval 从 group-advantage 对照的 <strong>0.527</strong> 提高到 <strong>0.664</strong>。但是critic的训练有额外开销，影响scalability。这里的实验只是揭示group-based 方法价值错配以及与噪声时间步的关系。</p>

<figure class="figure-compact" data-figure="critic_advantage"><img src="/assets/blog/diffusion-rl/critic_advantage.png" alt="图3b：Group advantage 与 critic advantage 的学习曲线" loading="lazy" width="2400" height="900"><figcaption>图3b：Group advantage 与 PPO-style critic advantage。两者均为 SD3.5-M、GenEval、K=24、10-step SDE rollout、LR=3e-4，无外部 CFG、KL=0；critic 版本关闭 initial-noise selection，使用 centering/STD normalization、5 轮 warmup、15 轮 ramp 和 ranking loss。左为 train，右为 eval；横轴为日志 step，保留取回曲线的实际终点，不平滑。</figcaption></figure>

<p></p>

<p><strong>讨论：与LLM这种离散token空间RL的联系和区别。</strong> LLM 也有关键决策和无关紧要的动作，但 token 位置通常不足以识别关键决策。Diffusion 多了一个结构线索：噪声时间 t 告诉我们样本形成到了哪个阶段，可以据此寻找更可能具有强 action credit 的训练位置。</p>

<p>把这点接回上一节，矛盾就清楚了：<strong>实际主导更新的 action，未必是能有效改变 reward 的 action，或者说 credit assignment 更差。</strong> 如果后期信号更多混入继承的 state 质量，却又被 loss 的隐式 weighting 放大，合力就可能偏向信息较弱的方向。这是高噪声训练窗口值得尝试的原因：既少做 backward，也让更有 action credit 的方向获得影响力。</p>

<blockquote id="zh-noise-time-clue"><strong>Insight：</strong>高 reward 不等于高 action credit。 Prompt-group advantage 混合了“接手的 state 有多好”与“当前 action 改善了多少”。去噪后期，前者可能更强、后者却更弱；Flow-GRPO 的低噪声加权还可能让这些 credit 较弱的动作主导更新。反过来，Diffusion 的噪声时间提供了一个结构线索：选择高噪声训练窗口，可能同时减少计算，并让更有 reward 杠杆的动作在聚合梯度中获得更大影响力。</blockquote>

<h3 id="zh-detail-6">2.4 训练的位置，不一定是收益出现的位置</h3>

<p>我们做一个很tricky的实验： 利用LoRA training的特性来分离“哪些timestep被送进去训练”和“训练影响到哪些timestep”。 <em>只在某一步训练 LoRA</em>，但根据全局参数共享，同一套参数也能作用于其他时步。<em>推理时，通过逐时步开启或关闭 LoRA，控制这次训练得到的函数变化在哪里生效</em>。具体地， 我们做两组实验， 分别只训练第一个timestep（即非常高噪声的区域）和第八个timestep（非常低噪声的区域），对于两组训练结果， 在eval推理的时候分别比较：</p>

<p></p>

<ul><li><strong>全部timestep都关闭LoRA</strong>：相当于没有训练。</li><li><strong>只开七个未训练位置</strong>：<span>训练第 1 步的组开第 2–8 步，训练第 8 步的组开第 1–7 步。</span></li><li><strong>只开第 1 步或只开第 8 步：</strong>如果只让被训练的timestep影响到那一个timestep，会如何？</li><li><strong>全部开启</strong>：探究被训练timestep对全部timestep的共同作用效果。</li></ul>

<figure class="figure-compact" data-figure="gate_transfer"><img src="/assets/blog/diffusion-rl/gate_matrix_ocr_updated.png" alt="图4：只训练第一步或第八步，比较七个未训练位置启用 LoRA 的 OCR 收益" loading="lazy" width="4800" height="1860"><figcaption>图4：120 rollout 后的 LoRA 时步干预。左只训练第 1 步，七个未训练位置为第 2–8 步；右只训练第 8 步，七个未训练位置为第 1–7 步。纵轴为相对全部关闭 LoRA 的 OCR 增量，误差线为64条固定 prompts 上配对差值的一个标准误。两组 all-off 基线均为0.064。</figcaption></figure>

<p>有如下几个有信息量的观察：</p>

<ul><li>只训练第一个timestep的时候：<ul><li>推理时关闭第一个timestep的LoRA，开启2-8 timestep的LoRA， 分数仍然大幅上涨， 逼近于默认全部timestep LoRA都开启的情况。</li><li>推理时只开启第一个timestep的LoRA，关闭2-8 timestep的LoRA， 分数仍然上涨但是幅度很小，效果不太好。</li></ul>

</li><li>只训练第八个timestep的时候：<ul><li>推理时只开启第八个或第一个timestep的LoRA，<span>OCR 相对全关分别为 +0.074 和 −0.006。</span></li><li>推理时关闭第八个timestep的LoRA，开启1-7 timestep的LoRA，分数显著上涨。但是涨幅仍远远不如 训练Step 1，推理开启step 2-8的LoRA 实验。</li></ul>

</li><li>两组实验里面推理开启全部LoRA都是效果最好的。</li></ul>

<p>能得到的结论有：</p>

<ul><li>如果两组实验都只让被训练的timestep影响自身timestep， 隔离对其他timestep的影响： 两组的上涨都很少，但Step 1 组上涨远超 Step 8组。<span>这组门控下，第 8 步训练在自身位置产生的收益更弱。</span></li><li>如果两组实验都只让被训练的timestep影响1-8中间的其他timestep，但不影响自身timestep： Step 1 组的reward上涨逼近最高（默认所有timestep都被影响的情况）， 但Step8组有上涨但涨幅明显更低。 <span>这说明两种训练都能惠及未训练位置，只是这组对照里，第一步训练带来的收益更大。</span></li></ul>

> **Insight：选择训练时步，是选择梯度来源，不是限定收益出现的位置。** 有效的动作信号可以通过共享参数，在其他时步生效。

<p></p>

<h3 id="zh-detail-7">2.5 理解 Flow-GRPO-Fast：更高效的Reverse RL算法， 缓解信用分配问题</h3>

前面的矛盾是：低噪声 action 容易接收到 state 已经携带的 reward，却可能主导更新。**Flow-GRPO Fast 在固定高噪声区域内随机选少数几个训练位置，把有限的 backward 留给更可能改变结果的 action。** 每轮选中的位置可以不同，不必训练整个高噪声区域。

<p>设完整轨迹有 N 个转移，固定高噪声候选区域 <span class="math">\(\mathcal H_\tau=\{k:\tau\leq t_k&lt;1\}\)</span>，其中 τ&gt;0 是噪声时间阈值；只考虑前文可计算随机转移密度的位置。<span>从候选区域中均匀、无放回地选 m 个位置，不要求连续。</span>选中位置随机探索，其他位置确定性生成；保留前面的 group advantage 与 PPO ratio，只在选中的位置上训练：</p>

<div class="math" data-equation="fast-window">
\[
\begin{aligned}
\mathcal W&\sim\mathrm{Unif}\{U\subseteq\mathcal H_\tau:\ |U|=m\},\\
L_{\rm Fast}&=-\frac{1}{Gm}\sum_{i=1}^{G}\sum_{k\in\mathcal W}
\min\!\left(\rho_{i,k}A_i,\operatorname{clip}(\rho_{i,k},1-\varepsilon,1+\varepsilon)A_i\right).
\end{aligned}
\]
</div>

**伪代码：Flow-GRPO Fast 的高噪声训练核心**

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

<p><strong>选时步是硬加权，调整 timestep weighting 是软加权：两者都在分配哪些 action 能影响合力。</strong> 硬加权把窗口外的权重置零，还能跳过对应的训练 forward/backward；每条轨迹的训练样本从 N 个减到 m 个。2.4 的 LoRA 实验也说明，高噪声位置学到的函数变化可以在低噪声位置产生收益，不必逐步训练才能逐步受益。</p>

<p>软加权可以只在裁剪后的 PPO loss 外乘固定的时步权重，不改转移概率和 ratio。下面“改分母”的三种力是 old 锚点处的比较，不意味着训练全程的 PPO 目标都相同。</p>

<p id="zh-video-credit"><strong>视频任务会放大 credit assignment 的问题。</strong>当有效 action credit 集中在极高噪声区域时，其他位置的更新很难改善 reward。Flow-GRPO Fast 虽然减少了训练步数，但如果窗口没有选对，credit assignment 仍可能差到几乎无法训练。因此，高噪声区域的选择可以决定训练是否有效，而不只是节省多少计算。</p>

<p><strong>在选中的窗口内，还可以进一步做 timestep weighting。</strong> 沿用前面的采样公式：σₜₖ 控制探索强度，δₖ 是步长，ξᵢ,ₖ 是标准高斯噪声。因此 action 与均值 μ_old 的差，就是 <span class="math">\(\sigma_{t_k}\sqrt{\delta_k}\,\xi_{i,k}\)</span>。</p>

<p>MSE 求导给出这个残差；从转移均值换到 velocity，再乘 <span class="math">\(\delta_k b_{t_k}\)</span>。把 advantage Aᵢ 和选定的分母乘进去，就得到 current=old 时的输出力：</p>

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

<p>bₜ 是前面 SDE 中 velocity 的系数，在本文的噪声日程下为常数。固定步长时，σₜₖ 随噪声时间 t 增大，因而：</p>

- **去掉分母：力随 σₜₖ 增大，强调高噪声。**
- **分母用标准差的一次方：消除噪声尺度的偏重，让训练时步在这一尺度上平权。**
- **保留方差分母：力随 1/σₜₖ 增大，强调低噪声。**

<figure class="figure-compact" data-figure="reverse_learning"><img src="/assets/blog/diffusion-rl/reverse_learning_compact.png" alt="图5：分母对照与 Flow-GRPO Fast 对比 Naive Flow-GRPO" loading="lazy" width="2400" height="930"><figcaption>图5：左，全部时步训练，去掉方差分母更早取得 reward 提升；右，Flow-GRPO Fast 的早期 3 步窗口与 Naive Flow-GRPO 对比。横轴为日志 step，纵轴为 GenEval score；展示归档原始 eval 点，不平滑。</figcaption></figure>

<p>图5右的 Fast 还改变了探索的位置，所以差距不能只归因于少做几步 backward。</p>

<blockquote><strong>Insight：让对 reward 更有因果贡献的 action，在总梯度里占更大比重。</strong> Flow-GRPO-Fast 通过只训练高噪声 action，集中保留这些有效信号， 系统性地改善信用分配问题；共享参数更新再把它们带到未训练的 state，让低噪声速度场也受益。</blockquote>

<p>注意，它能有效的本质是得益于Diffusion去燥过程这个MDP的特殊（<a href="#zh-noise-time-clue">结构线索，见2.3</a>），让我们有了一些可利用的先验信息， 缓解信用分配问题。但仍然不是从根源解决Reverse-Process RL信用分配的根本局限。并且， 也不能在所有场景下一味无脑地只训练高噪声，还需要尊重reward model的性质：因为我们优化的是<span class="math">\(R(x_0)\)</span>， 而timestep t 能告诉我们的是<span class="math">\(x_0\)</span>。所以需要分析<span class="math">\(R(x_0)\)</span>会响应<span class="math">\(x_0\)</span>的哪些成分。我们的经验是：高噪声区域很大程度上决定了<span class="math">\(x_0\)</span>欧氏空间的大体位置， 这个信息几乎一定是会引起reward model的高度响应的，所以Flow-GRPO-Fast思路几乎可以快速提升reward到一定水平。 但部分Reward Model 对<span class="math">\(x_0\)</span> 欧氏空间位置的细小变化仍然敏感，所以在这种情况下适当加入中低噪声的action训练， 对提高reward上限有帮助。</p>

<p>视频上的经验是先试噪声水平高于 0.95 的窗口，再按 reward 调整。若能直接在大规模训练中估计每个 action 的贡献，还需要为每个任务手选窗口吗？可微 reward 的 ReFL 则不同：它可以对晚期一步预测的干净图像直接反传，不需要从终点分数反推每一步的贡献。</p>

<h2 id="zh-forward" data-section-key="forward">3. 理解 Forward Process RL</h2>
<p>Diffusion RL，顾名思义，由两部分组成：Diffusion 和 RL。Reverse RL 在模型自己探索到的 state 上强化自己产生的 action，和传统 RL 的精神比较重合，笔者称之为“RL 派”；而笔者认为 Forward RL 从精神上更贴近 Diffusion 本质，笔者称之为“Diffusion 派”。它给生成终点打分，再重新加噪，<strong>用类似于 Diffusion 预训练的思想</strong>把反馈转成加噪点上的回归训练。Forward RL 相比于 Reverse RL，需要或者说拥有更美妙的数学性质支撑，但是美妙的数学性质在实际训练中往往也意味着更大的挑战。这个章节尽量用通俗易懂的语言，详细剖析 Forward RL 的动机和本质、笔者认为它在实际场景中的局限，以及克服这些局限的配方。</p>
<h3 id="zh-detail-8">3.1 Preliminary：the basic idea of Forward Process RL ---Endpoint Regression</h3>

<p><strong>首先从Endpoint-regression的基础思路出发：让高分图更常出现。</strong> 假设同一 prompt 下，每个终点都有一个非负权重 <span class="math">\(R(x_0,c)\)</span>，分数越高，权重越大。我们想拟合的正分布就是 <span class="math">\(p_+(x_0\mid c)=R(x_0,c)\,p_{\rm old}(x_0\mid c)/\bar R_c\)</span>，其中 <span class="math">\(\bar R_c=\mathbb E_{p_{\rm old}}[R\mid c]&gt;0\)</span>。如果能从 <span class="math">\(p_+\)</span> 采样，剩下的事就很熟悉了：像Flow-matching预训练一样训练它们， 给图重新加噪，再用 MSE 回归 <span class="math">\(u=x_0-\epsilon\)</span>。</p>

<p>首先约定，冻结 rollout policy，记它通过反向去噪生成的终点分布为 <span class="math">\(p_{\rm old}(x_0\mid c)\)</span>，c 是 prompt。沿用生成方向的速度约定，t 从 1 降到 0。直线加噪路径及其样本 target 为：</p>

<div class="math" data-equation="forward-path">
\[
x_t=(1-t)x_0+t\epsilon,\qquad u=x_0-\epsilon.
\]
</div>

<p>x₀ 是生成终点，ε 是重新采样的 noise。这里的含噪 state 来自 endpoint 的重新加噪，<strong>不是原来 reverse rollout 经过的 state</strong>。</p>

<p>如果终点来自正分布，同一个含噪 state <span class="math">\(s=(x_t,t,c)\)</span> 仍可以来自不同的终点和噪声。MSE 在这里拟合的是它们的速度均值 <span class="math">\(v_{\rm fwd}^{+}(s)=\mathbb E_{+}[u\mid s]\)</span>。理想情况下，沿这个场从噪声精确积分到终点，得到的就是 <span class="math">\(p_+\)</span>。</p>

<p>可是手里只有旧模型p_old生成的图，怎么办？这时候用到一个很巧妙的思路：<strong> 重要性采样</strong>。不用另训一个模型来采样，把每张图的回归 loss 乘上它的权重 <span class="math">\(R\)</span>，就能用旧样本算出同一个目标的估计，不过和真实值差一个乘数。下面把这个 importance sampling 等式写出来。</p>

<p>固定 prompt c，但不固定 xₜ。对每个 endpoint，按既定训练分布采样 t，并独立采样 <span class="math">\(\epsilon\sim\mathcal N(0,I)\)</span>，构造 <span class="math">\(x_t=(1-t)x_0+t\epsilon\)</span>。记 <span class="math">\(h_\theta(x_0)=\mathbb E_{t,\epsilon}\!\left[\frac12\|v_\theta(x_t,t,c)-(x_0-\epsilon)\|^2\right]\)</span>：它是这个 endpoint 重新加噪后的平均 MSE，隐含固定的 c。问题可以写成：</p>

<div class="math problem-formulation" data-equation="forward-regression-goal">
\[
\begin{aligned}
\text{Goal:}\quad&
L_+(\theta\mid c)=
\mathbb E_{x_0\sim p_+=(R/\bar R_c)p_{\rm old}}
[h_\theta(x_0)],\\
\text{What we can do:}\quad&\text{sample }x_0\sim p_{\rm old}(\cdot\mid c).
\end{aligned}
\]
</div>

<p><strong>解法：对 L₊ 进行代数变换。</strong>将 h 当作整体，代入正分布定义，再提出与 x₀ 无关的归一化常数：</p>

<div class="math" data-equation="forward-weighted-estimator">
\[
\begin{aligned}
L_+(\theta\mid c)
&=\mathbb E_{x_0\sim p_+(\cdot\mid c)}[h_\theta(x_0)]\\
&=\int h_\theta(x_0)\,p_+(x_0\mid c)\,dx_0\\
&=\int h_\theta(x_0)\,\frac{R(x_0,c)}{\bar R_c}
             \,p_{\rm old}(x_0\mid c)\,dx_0\\
&=\frac1{\bar R_c}\int R(x_0,c)\,h_\theta(x_0)
             \,p_{\rm old}(x_0\mid c)\,dx_0\\
&=\frac1{\bar R_c}\mathbb E_{x_0\sim p_{\rm old}(\cdot\mid c)}
        [R(x_0,c)\,h_\theta(x_0)].
\end{aligned}
\]
</div>

<p><strong>这个乘数是多少？要看我们是在看整个 prompt 的目标，还是模型在某个 state 收到的反馈。</strong> 记 <span class="math">\(\ell_\theta=\tfrac12\|v_\theta(s)-u\|^2\)</span> 为一次重新加噪的 MSE。下面两行是同一个重要性采样等式（第二行取 <span class="math">\(q(s)&gt;0\)</span>）：旧终点和高分加权后的终点都按同样的方式加噪，分别记这两个采样过程为 old 和 <span class="math">\(+\)</span>。</p>

<div id="zh-forward-conditional-weight" class="math">\[
\begin{aligned}
\text{固定 prompt }c:\quad
\mathbb E_{\rm old}[R\,\ell_\theta\mid c]
  &=\bar R_c\,\mathbb E_{+}[\ell_\theta\mid c],\\
\text{固定 state }s=(x_t,t,c):\quad
\mathbb E_{\rm old}[R\,\ell_\theta\mid s]
  &=q(s)\,\mathbb E_{+}[\ell_\theta\mid s],
\qquad q(s)=\mathbb E_{\rm old}[R\mid s].
\end{aligned}
\]</div>

<p>第一行对这个 prompt 的所有终点取平均，所以乘数是 <span class="math">\(\bar R_c\)</span>。第二行只看同一个 <span class="math">\(s\)</span>：能加噪到这里的终点，其平均权重是 <span class="math">\(q(s)\)</span>，不一定等于整个 prompt 的均值。因此，固定这个 state 后，把旧终点分布变成正分布的权重是 <span class="math">\(R/q(s)\)</span>，而训练实际乘的是 <span class="math">\(R\)</span>。<strong>反映到训练上，这个 state 收到的正分支拉力，正是向正分布的前向场回归的拉力乘以 <span class="math">\(q(s)\)</span>。</strong> 单看正分支，这只是缩放；等到<a href="#zh-detail-9">正负两支合起来</a>，两股力各自乘了多少就很重要了。</p>

<p>到这里，配方里只有正权重：旧模型出图，给图打分，重新加噪，按分数加权做回归。<strong>看起来，分数低的图少学一点就够了，为什么还要把它推开？</strong> 先看 NFT 实际怎么做。</p>

<p><strong><a href="https://arxiv.org/html/2509.16117v1#S3">DiffusionNFT</a> 如何实现Forward RL？</strong>每轮先用冻结的 old policy，为每个 prompt 生成 K 个 endpoint 并打分。它不直接使用 raw reward，而是先减去 group 平均 reward，再缩放、截断，映射到 [0,1] 作为一个样本的组内&quot;goodness&quot; （好坏度）：<span class="math">\(r_i=\frac12[1+\operatorname{clip}((R_i-\widehat R_c)/Z_c,-1,1)]\)</span>。这里 <span class="math">\(\widehat R_c\)</span> 是 group 均值，<span class="math">\(Z_c&gt;0\)</span> 控制尺度。高于均值的样本 r&gt;0.5，低于均值的样本 r&lt;0.5；接下来，用 r 和 1−r 分别给正、负分支加权。</p>

<p>前面的端点回归直接用奖励权重 <span class="math">\(R\)</span>；NFT 用的是组内 goodness <span class="math">\(r\)</span>。同一张图换一组同伴，goodness 可能会变。下面写终点分布时，用 <span class="math">\(r(x_0,c)=\mathbb E[r_i\mid x_i=x_0,c]\)</span> 表示它对同组其余采样的平均；实际训练仍乘这个样本的 <span class="math">\(r_i\)</span>。重要性采样的式子没变，只是换了权重：从这里起，固定 prompt 时的乘数是平均 goodness <span class="math">\(\bar r_c\)</span>，固定 state 时则是 <span class="math">\(q(s)=\mathbb E_{\rm old}[r\mid s]\)</span>。</p>

<div class="math" data-equation="nft-endpoint-tilt">
\[
\begin{aligned}
p_+(x_0\mid c)&\propto r(x_0,c)\,p_{\rm old}(x_0\mid c)
\ \Longrightarrow\ p_+(x_0\mid c)=\frac{r(x_0,c)}{\bar r_c}\,p_{\rm old}(x_0\mid c),\\
p_-(x_0\mid c)&\propto [1-r(x_0,c)]\,p_{\rm old}(x_0\mid c)
\ \Longrightarrow\ p_-(x_0\mid c)=\frac{1-r(x_0,c)}{1-\bar r_c}\,p_{\rm old}(x_0\mid c).
\end{aligned}
\]
</div>

<details class="derivation" id="zh-forward-normalization-proof">
<summary>展开推导：分母为什么是平均 goodness？</summary>
<p>概率密度的积分必须等于 1，所以重加权之后要除以总权重：</p>
<div class="math" data-equation="nft-endpoint-normalization">
\[
\begin{aligned}
\int r(x_0,c)\,p_{\rm old}(x_0\mid c)\,dx_0
&=\mathbb E_{p_{\rm old}}[r\mid c]=\bar r_c,\\
\int [1-r(x_0,c)]\,p_{\rm old}(x_0\mid c)\,dx_0
&=1-\bar r_c.
\end{aligned}
\]
</div>
<p>分别除以这两个归一化常数，就得到上面的正负分布。</p>
</details>

<p>训练时，把生成的 x₀ 重新直线加噪，得到 xₜ 和 Flow Matching target <span class="math">\(u=x_0-\epsilon\)</span>。在同一个 state 上，分别计算冻结的 <span class="math">\(v_{\rm old}\)</span> 和待训练的 <span class="math">\(v_\theta\)</span>。NFT 并不分别训练两个模型，而是围绕 old 输出，用同一个 current 输出构造两个镜像分支：</p>

<div class="math" data-equation="mirror-branches">
\[
\begin{aligned}
v_\pm(x_t,t,c)
&=v_{\rm old}(x_t,t,c)\\
&\quad\pm\beta\bigl[v_\theta(x_t,t,c)-v_{\rm old}(x_t,t,c)\bigr].
\end{aligned}
\]
</div>

<p><span class="math">\(\beta>0\)</span> 控制两支偏离 old 的幅度。同一张图、同一个 <span class="math">\(u\)</span>，两支都最小化正的平方误差；由于 <span class="math">\(v_-\)</span> 随 current 向相反方向移动，让负支靠近 <span class="math">\(u\)</span>，在 <span class="math">\(v_\theta=v_{\rm old}\)</span> 的锚点，给 current 的就是远离同一 target 的推力。loss 为：</p>

<div class="math" data-equation="nft-objective">
\[
\begin{aligned}
L_{\rm NFT}(\theta\mid c)
&=\mathbb E_{\substack{x_0\sim p_{\rm old}(\cdot\mid c)\\
t\sim\rho,\;\epsilon\sim\mathcal N(0,I)}}\!\Bigl[
r\,\|v_+(x_t,t,c)-(x_0-\epsilon)\|^2\\
&\hspace{5em}+(1-r)\,\|v_-(x_t,t,c)-(x_0-\epsilon)\|^2\Bigr].
\end{aligned}
\]
</div>

<p>优化完这批样本后，NFT 用 EMA 更新 old：<span class="math">\(\theta_{\rm old}\leftarrow\eta\theta_{\rm old}+(1-\eta)\theta\)</span>，再用它生成下一批样本、构造下一轮的 anchor。η 越大，old 跟随 current 越慢。</p>

<p id="zh-nft-questions">对照刚才只用正权重的配方，NFT 多做了三件事：<strong><span id="zh-nft-question-negative">为什么要有负分支，而不只拉近高分样本？</span><span id="zh-nft-question-goodness">为什么 goodness 要以 0.5 为中心？</span>为什么还要让 old policy 滞后于 current？</strong> 我们<span id="zh-nft-question-mirror">先把镜像写法还原成一个普通的 MSE</span>，再逐个回答。</p>

<h3 id="zh-nft-demystifying">3.2 Demystifying Forward Process RL and NFT-style training</h3>

<h4 id="zh-nft-objective-equivalence">3.2.1 DiffusionNFT objective 的等价转化</h4>

<p>下面拆的是一次真实训练用的 loss：逐样本公式里的 <span class="math">\(r\)</span> 简记这张图在本组拿到的 <span class="math">\(r_i\)</span>。冻结 target 时也冻结这个分数；为简洁，target 的参数和期望下标不再写出同组其他样本。</p>

<p>令 <span class="math">\(a=(2r-1)/\beta\)</span>，冻结 target 为 <span class="math">\(v_{\rm tgt}(x_0,t,\epsilon,c)=a(x_0-\epsilon)+(1-a)v_{\rm old}(x_t,t,c)\)</span>。展开两个平方、再配方，可以推出：</p>

<div class="math key-equation" data-equation="nft-frozen-target">
\[
\begin{aligned}
L_{\rm NFT}(\theta\mid c)
&=\beta^2\,
\mathbb E_{\substack{x_0\sim p_{\rm old}(\cdot\mid c)\\
t\sim\rho,\;\epsilon\sim\mathcal N(0,I)}}\!
\left[\|v_\theta(x_t,t,c)-v_{\rm tgt}(x_0,t,\epsilon,c)\|^2\right]
+\mathrm{const}_1\\
&=\beta^2\,
\mathbb E_{\substack{x_0\sim p_{\rm old}(\cdot\mid c)\\
t\sim\rho,\;\epsilon\sim\mathcal N(0,I)}}\!\Bigl[
a\,\|v_\theta(x_t,t,c)-(x_0-\epsilon)\|^2\\
&\hspace{5em}+(1-a)\,\|v_\theta(x_t,t,c)-v_{\rm old}(x_t,t,c)\|^2\Bigr]
+\mathrm{const}_2.
\end{aligned}
\]
</div>

<details class="derivation" id="zh-nft-target-proof">
<summary>展开推导：两个镜像分支如何合成一个 target？</summary>
<p>固定 prompt c 和一次采样 <span class="math">\((x_0,t,\epsilon)\)</span>，其中 <span class="math">\(x_0\sim p_{\rm old}(\cdot\mid c)\)</span>、<span class="math">\(t\sim\rho\)</span>、<span class="math">\(\epsilon\sim\mathcal N(0,I)\)</span>，并令 <span class="math">\(x_t=(1-t)x_0+t\epsilon\)</span>。记 <span class="math">\(d=v_\theta(x_t,t,c)-v_{\rm old}(x_t,t,c)\)</span>、<span class="math">\(e=(x_0-\epsilon)-v_{\rm old}(x_t,t,c)\)</span>。下面只为展开代数而用 d、e 简写；r 和 old 输出保持冻结。两支残差分别是 βd−e 与 −βd−e，先展开平方，再用 <span class="math">\(a=(2r-1)/\beta\)</span> 配方：</p>
<div class="math" data-equation="nft-square-completion">
\[
\begin{aligned}
\ell_{\rm NFT}(\theta;x_0,t,\epsilon,c)
&=r\|\beta d-e\|^2+(1-r)\|-\beta d-e\|^2\\
&=r\bigl(\beta^2\|d\|^2-2\beta\langle d,e\rangle+\|e\|^2\bigr)\\
&\quad+(1-r)\bigl(\beta^2\|d\|^2+2\beta\langle d,e\rangle+\|e\|^2\bigr)\\
&=\beta^2\|d\|^2-2\beta(2r-1)\langle d,e\rangle+\|e\|^2\\
&=\beta^2\bigl(\|d\|^2-2a\langle d,e\rangle+a^2\|e\|^2\bigr)
+(1-\beta^2a^2)\|e\|^2\\
&=\beta^2\|d-ae\|^2
+\underbrace{\bigl[1-(2r-1)^2\bigr]\|e\|^2}_{\text{independent of }\theta},\\
d-ae&=v_\theta(x_t,t,c)-v_{\rm tgt}(x_0,t,\epsilon,c),\\
a\|d-e\|^2+(1-a)\|d\|^2
&=a\bigl(\|d\|^2-2\langle d,e\rangle+\|e\|^2\bigr)
+(1-a)\|d\|^2\\
&=\|d\|^2-2a\langle d,e\rangle+a\|e\|^2\\
&=\|d-ae\|^2+a(1-a)\|e\|^2,\\
\ell_{\rm NFT}
&=\beta^2\bigl[a\|d-e\|^2+(1-a)\|d\|^2\bigr]\\
&\quad+\underbrace{(1-\beta^2a)\|e\|^2}_{\text{independent of }\theta}.
\end{aligned}
\]
</div>
<p>这里 <span class="math">\(d-e=v_\theta(x_t,t,c)-(x_0-\epsilon)\)</span>，d 则是 current 与 old 的差。对相同的 x₀、t、ε 采样取期望，就得到正文最后一行。两次变换的常数不同，但都与 θ 无关：<span class="math">\(\mathrm{const}_2=\mathrm{const}_1-\beta^2\mathbb E[a(1-a)\|e\|^2]\)</span>，其中期望沿用相同的采样分布。</p>
</details>

<p>所以，两个分支并不意味着 current 要学两个模型。对一个样本，它们合起来只给出一个 target：从 old 出发，沿 <span class="math">\(u-v_{\rm old}\)</span> 移动 <span class="math">\((2r-1)/\beta\)</span> 倍。高分样本的 target 朝着 <span class="math">\(u\)</span>，低分样本的 target 朝相反方向。<strong>先把这些设计放在一边：最初那个只用正权重的端点回归，本身有什么问题？</strong></p>

<h4 id="zh-detail-9">3.2.2 Forward RL 的根本局限</h4>

<p><strong>没有奖励偏好可学，模型还会学什么？</strong> 我们把朴素端点回归里的训练权重全部设成 1。模型给自己出图，我们用新采样的独立噪声给这些图加噪，再做普通的 Flow Matching 回归。OCR 分数只用来观察，不进入 loss。直觉上，没有哪张图比另一张更值得强化，模型用自己的图训练自己，应该变化不大。</p>

<figure id="zh-clean-self-reflow" class="figure-compact" data-figure="clean_self_reflow"><img src="/assets/blog/diffusion-rl/clean_reflow.png" alt="训练权重恒为 1；仅做 self-reflow 时，训练样本的 OCR 得分在最初几次更新内降至零附近。" width="1920" height="1320" loading="lazy"><figcaption><strong>Self-reflow 对照。</strong> 曲线是每轮生成图像的 OCR 得分，不是训练权重。对独立评估集，第 0 次更新时 OCR 为 0.125，第 30 次更新时为 0。</figcaption></figure>

<p>图里的 OCR 却很快降到了零附近。为什么？<strong>训练用的是自己的终点，却不是生成这些终点时走过的路。</strong> 固定一个重新加噪后的 state <span class="math">\(s=(x_t,t,c)\)</span>，记旧模型在这里实际给出的反向速度为 <span class="math">\(v_{\rm old}(s)\)</span>。来自不同终点与噪声配对的样本 target <span class="math">\(u\)</span> 取条件平均，则得到直线加噪诱导的理想场 <span class="math">\(v_{\rm fwd}^{\rm old}(s)=\mathbb E[u\mid s]\)</span>。在更新前，两者之差就是普通 MSE 的平均拉力方向。</p>

<div class="math">\[
\left.\mathbb E_{\rm old}[-\nabla_{v_\theta}\ell_\theta\mid s]\right|_{v_\theta=v_{\rm old},\,R=1}
=v_{\rm fwd}^{\rm old}(s)-v_{\rm old}(s)
\equiv\Delta_{\rm fwd}(s).
\]</div>

<p>这就是 <strong>self-reflow</strong>：没有奖励差异，普通回归仍在拉近这两个场。论文图 5A 中，训练 OCR 从 0.125 在五次更新内跌至接近零。注意，对照用的是朴素回归的 <span class="math">\(R=1\)</span>，不是给 NFT 输入恒定奖励。后一种情况下，减去组均值后每张图的 <span class="math">\(r=0.5\)</span>，在 current=old 处两支逐样本抵消，连这股力也没有。微调时每轮样本少、梯度方差高，这股和奖励区分无关的力就尤其值得留意。</p>

<p><strong>终点分布相同，不代表中间的分布演化相同。</strong> 微调改变了真实的反向去噪 dynamics；把这段从 t=1 到 0 的分布演化反过来看，并不保证与终点重新直线加噪得到的演化一致，两者甚至可能相差很远。在这个意义上，Reverse Process RL尊重了当前模型的反向过程，而不是把直线加噪默认当作它的逆过程。</p>

<p><strong>现在再看：为什么要有负分支？</strong> <a href="#zh-nft-center-figure">图 6A</a> 中，只训练正支或只训练负支都没有学起来，两支合用才提高了 train GenEval。两支各自提供了什么？把正、旧、负三种终点按同一规则加噪，记各自的条件平均为 <span class="math" data-equation="nft-ideal-fields">\(v_{\rm fwd}^{b}(s)=\mathbb E_{Q_b}[u\mid s]\)</span>。若 <span class="math">\(0&lt;q(s)&lt;1\)</span>，从理想 old 场拉向正场，和从它推离负场，都沿着 <span class="math">\(g(s)=\operatorname{Cov}_{Q_{\rm old}}(r,u\mid s)\)</span>：</p>

<div class="math key-equation" data-equation="nft-ideal-collinearity">\[
q(s)(v_{\rm fwd}^{+}-v_{\rm fwd}^{\rm old})
=g(s)
=(1-q(s))(v_{\rm fwd}^{\rm old}-v_{\rm fwd}^{-}).
\]</div>

<details class="derivation" id="zh-forward-collinearity-proof">
<summary>展开推导：reward 重加权为什么得到共线的三个理想场？</summary>
<p>加噪规则与 noise 分布不变，所以正分布的联合权重相对旧分布仍是 <span class="math">\(r/\bar r_c\)</span>。固定 s 后，Bayes 公式再除以该权重的条件均值 <span class="math">\(q(s)/\bar r_c\)</span>，prompt 级常数便消去；负分布同理。下面省略 q、g 和速度场的 s 参数，期望均在旧分布下：</p>
<div class="math" data-equation="nft-conditional-tilt">
\[
\begin{aligned}
Q_+(\cdot\mid s)&=\frac{r/\bar r_c}{q/\bar r_c}\,Q_{\rm old}(\cdot\mid s)
=\frac rq\,Q_{\rm old}(\cdot\mid s),\\
Q_-(\cdot\mid s)&=\frac{(1-r)/(1-\bar r_c)}{(1-q)/(1-\bar r_c)}\,Q_{\rm old}(\cdot\mid s)
=\frac{1-r}{1-q}\,Q_{\rm old}(\cdot\mid s),\\
q v_{\rm fwd}^{+}&=\mathbb E[ru\mid s],\qquad
(1-q)v_{\rm fwd}^{-}=\mathbb E[(1-r)u\mid s],\\
q(v_{\rm fwd}^{+}-v_{\rm fwd}^{\rm old})
&=\mathbb E[ru\mid s]-q\mathbb E[u\mid s]=g,\\
(1-q)(v_{\rm fwd}^{\rm old}-v_{\rm fwd}^{-})
&=(1-q)\mathbb E[u\mid s]-\mathbb E[(1-r)u\mid s]\\
&=\mathbb E[ru\mid s]-q\mathbb E[u\mid s]=g.
\end{aligned}
\]
</div>
<p>这也说明概率加权估计的对象：ru 的条件均值是 <span class="math">\(qv_{\rm fwd}^{+}\)</span>，不是直接等于正场。要得到正场还需除以 q；有限样本中，用两个样本均值之比估计它，并不自动无偏。</p>
</details>

<p>现在用上<a href="#zh-forward-conditional-weight">§3.1 的那个乘数</a>。先看 <span class="math">\(v_\theta=v_{\rm old}\)</span> 的锚点：模型从实际反向速度 <span class="math">\(v_{\rm old}(s)\)</span> 出发，而不是从理想前向速度出发。正支用 <span class="math">\(r\)</span> 加权，收到的是 <span class="math">\(q(s)\)</span> 倍的拉力；负支用 <span class="math">\(1-r\)</span> 加权，收到的是 <span class="math">\(1-q(s)\)</span> 倍的推力。把这两股力分别写开（省略共同的正系数）：</p>

<div class="math">\[
\begin{aligned}
\text{正支：}\quad q(s)\,[v_{\rm fwd}^{+}(s)-v_{\rm old}(s)]
 &= g(s)+q(s)\,\Delta_{\rm fwd}(s),\\
\text{负支：}\quad [1-q(s)]\,[v_{\rm old}(s)-v_{\rm fwd}^{-}(s)]
 &= g(s)-[1-q(s)]\,\Delta_{\rm fwd}(s).
\end{aligned}
\]</div>

<p><strong>两份 reward guidance 同向相加。自一致性力虽然一拉一推，却未必一样大：</strong>两支合起来还剩 <span class="math">\((2q(s)-1)\Delta_{\rm fwd}(s)\)</span>。所以，前向场与反向场之间的差距解释了<strong>为什么会有这股力</strong>；同一个 state 上正负两支的权重不等，解释了<strong>为什么它没有抵消干净</strong>。图 6C 画的就是这个区别。</p>

<figure id="zh-nft-center-figure" class="figure-compact figure-wide" data-figure="nft_branch_center_geometry"><img src="/assets/blog/diffusion-rl/nft_branch_center_geometry.png" alt="图6：A 正负分支消融；B goodness 中心消融；C 前向反向自一致性力的几何分解" loading="lazy" width="5500" height="1684"><figcaption>图6. <strong>A：</strong>单独训练正支或负支失败，联合训练提高 train GenEval。<strong>B：</strong>goodness 中心为 0.50 时 held-out OCR accuracy 持续提升；偏移到 0.45 或 0.55 后很快降至接近零，横轴为 rollout。<strong>C：</strong>实线为正负分支的力，虚线拆出 reward 与自一致性分量；后者只能部分抵消。Δ 是理想 reward guidance 方向。</figcaption></figure>

<p>把上面两行相加，就是<a href="#eq-zh-nft-frozen-target" data-equation-ref="nft-frozen-target">等价目标</a>在 current=old 处的条件平均力。这时回到 old 的那项梯度为零，只需看拟合项 <span class="math">\(\ell_{\rm fit}=\beta^2a\|v_\theta-u\|^2\)</span> 的输出力 <span class="math">\(f_{\rm fit}=-\nabla_{v_\theta}\ell_{\rm fit}\)</span>：</p>

<div class="math" data-equation="consistency">
\[
\begin{aligned}
\left.\frac1{2\beta}\mathbb E[f_{\rm fit}\mid s]\right|_{v_\theta=v_{\rm old}}
&=\mathbb E[(2r-1)(u-v_{\rm old})\mid s]\\
&=\underbrace{2g(s)}_{\text{reward covariance}}\\
&\quad+\underbrace{(2q(s)-1)\Delta_{\rm fwd}(s)}_{\text{forward--reverse consistency}}.
\end{aligned}
\]
</div>

<details class="derivation" id="zh-nft-consistency-proof">
<summary>展开推导：实际力如何多出自一致性项？</summary>
<p>固定 s，从<a href="#zh-nft-objective-equivalence">等价目标</a>里的拟合项 <span class="math">\(\ell_{\rm fit}=\beta^2a\|v_\theta-u\|^2\)</span> 求导；r、a、u 均冻结。求导后再代入 current=old，并记 <span class="math">\(e=u-v_{\rm old}\)</span>，把 <span class="math">\(\mathbb E[re\mid s]\)</span> 拆成 covariance 与均值乘积：</p>
<div class="math" data-equation="nft-consistency-proof">
\[
\begin{aligned}
\nabla_{v_\theta}\ell_{\rm fit}
&=2\beta^2a(v_\theta-u)=2\beta(2r-1)(v_\theta-u),\\
-\left.\frac1{2\beta}\nabla_{v_\theta}\mathbb E[\ell_{\rm fit}\mid s]\right|_{v_\theta=v_{\rm old}}
&=\mathbb E[(2r-1)e\mid s]\\
&=2\mathbb E[re\mid s]-\mathbb E[e\mid s]\\
&=2\bigl(\operatorname{Cov}(r,e\mid s)+q\mathbb E[e\mid s]\bigr)
-\mathbb E[e\mid s]\\
&=2\operatorname{Cov}(r,e\mid s)+(2q-1)\mathbb E[e\mid s],\\
\mathbb E[e\mid s]&=\mathbb E[u\mid s]-v_{\rm old}(s)=\Delta_{\rm fwd}(s),\\
\operatorname{Cov}(r,e\mid s)
&=\operatorname{Cov}(r,u-v_{\rm old}(s)\mid s)=g(s),\\
\mathbb E[(2r-1)e\mid s]&=2g+(2q-1)\Delta_{\rm fwd}.
\end{aligned}
\]
</div>
<p>减去一个固定向量不改变 covariance，所以 reward 项仍是 g。正支单独给出 <span class="math">\(\mathbb E[re\mid s]=g+q\Delta_{\rm fwd}\)</span>；负支给出 <span class="math">\(-\mathbb E[(1-r)e\mid s]=\mathbb E[re\mid s]-\mathbb E[e\mid s]=g-(1-q)\Delta_{\rm fwd}\)</span>。相加后，两份 g 同向，gap 只抵消到 <span class="math">\((2q-1)\Delta_{\rm fwd}\)</span>。</p>
</details>

<p>NFT 不用计算 <span class="math">\(q(s)\)</span>、<span class="math">\(g(s)\)</span> 或理想前向场。在 current=old 处，只有正分支时，无论样本好坏，都往 u 拉；低分样本只是拉得弱。只有负分支时，无论样本好坏，都推离 u；高分样本只是推得弱。两支合用，对一个样本，它只算 <span class="math">\((2r-1)(u-v_{\rm old})\)</span>（略去共同系数）：高于组均值就拉，低于组均值就推。<span class="math">\(r\)</span> 是 <span class="math">\(q(s)\)</span> 的条件无偏估计，但这不等于每个 state 上的残差都为零。</p>

<p id="zh-nft-center-ablation">回看 NFT 的 goodness 计算，框中的 <span class="math">\(0.5\)</span> 决定了推拉的中心：</p>

<div class="math" data-equation="nft-center-balance">
\[
r_i=\boxed{0.5}+\frac12\operatorname{clip}\!\left(
\frac{R_i-\widehat R_c}{Z_c},-1,1\right).
\]
</div>

<p><strong>把 goodness 的中心从 0.5 挪开，到底改了哪股力？</strong> 在同一批 state 上看，假如每个 <span class="math">\(r_i\)</span> 都加上 <span class="math">\(\delta\)</span>，且不发生额外截断，给所有样本加同一个数不会改变它们与 <span class="math">\(u\)</span> 的协方差。所以 reward guidance 不变。但 <span class="math">\(q(s)\)</span> 也跟着加了 <span class="math">\(\delta\)</span>，一致性项的系数就从 <span class="math">\(2q(s)-1\)</span> 变成 <span class="math">\(2q(s)-1+2\delta\)</span>。换句话说，挪一下中心，<strong>没有多得到一分 reward 信号，改的是自一致性力</strong>：按前面省略共同系数的写法，平均力多了 <span class="math">\(2\delta\,\Delta_{\rm fwd}(s)\)</span>。</p>

<p>忽略截断，以 0.50 为中心时 <span class="math">\(\sum_i(2r_i-1)=0\)</span>；这不保证每个 state 的 <span class="math">\(q(s)=0.5\)</span>，也不保证不同方向的梯度之和为零。再看实验，要区分两组证据：</p>

<ul><li><strong>较大偏移，看轨迹。</strong><a href="#zh-nft-center-figure">图 6B</a>（论文图 4A）的 held-out OCR 在中心为 0.50 时持续上升，改为 0.45 或 0.55 后很快降至接近零。</li><li><strong>只偏移 0.01，看同一步的读数。</strong>论文表 1 固定 SD3.5-Medium 的其余训练配置，用 1018 条评估 prompt、40 步生成。三组初始 held-out OCR 都是 0.1286；到 rollout 240，中心 0.49、0.50、0.51 分别得到 <strong>0.0732、0.9758、0.0000</strong>。这组对照说明微小偏移也会改变结果，不给出各组何时开始下降。</li></ul>

<blockquote><p><strong>端点回归不只是在学奖励。</strong> 即使没有奖励差异，它也会要求反向场拟合重新加噪的前向场。双分支与 centering 让这股力有机会抵消；它们并不保证逐 state 抵消。</p></blockquote>

<p>还剩最后一个问题：<strong>前两项设计改的是 guidance；让 old policy 滞后，又改了什么？</strong> EMA 不会从 guidance 里减掉自一致性项。它让 current 移动后仍有一个不同于自己的 old 作为参照，下一节就看这个参照怎样产生恢复力。</p>

<h4 id="zh-nft-restoration-role">3.2.3 Restoration 的作用</h4>

<p>3.2.1 将NFT的目标分解为了两项， 上一个小章节研究了第一项里面的问题， 而第二项是对它的弥补。 令 d 为 current−old，e 为 u−old，输出空间的力为：</p>

<div class="math" data-equation="mirror-force">
\[
\begin{aligned}
d&=v_\theta-v_{\rm old},\qquad e=u-v_{\rm old},\\
f&=\underbrace{2\beta(2r-1)e}_{\text{feedback guidance}}
-\underbrace{2\beta^2d}_{\text{restoration}}.
\end{aligned}
\]
</div>

<details class="derivation" id="zh-nft-restoration-proof">
<summary>展开推导：恢复力如何从 NFT loss 中出现？</summary>
<p>沿用 3.2.1 的平方展开。r、u 与 old 输出均冻结，所以对 current 输出求导时，只有 d 随之变化：</p>
<p>具体地，<span class="math">\(\nabla_{v_\theta}\|d\|^2=2d\)</span>、<span class="math">\(\nabla_{v_\theta}\langle d,e\rangle=e\)</span>，而 <span class="math">\(\nabla_{v_\theta}\|e\|^2=0\)</span>。逐项求导，再取负号，就是下面的力。</p>
<div class="math" data-equation="nft-restoration-proof">
\[
\begin{aligned}
\ell_{\rm NFT}
&=\beta^2\|d\|^2
-2\beta(2r-1)\langle d,e\rangle+\|e\|^2,\\
\nabla_{v_\theta}\ell_{\rm NFT}
&=2\beta^2d-2\beta(2r-1)e,\\
f=-\nabla_{v_\theta}\ell_{\rm NFT}
&=\underbrace{2\beta(2r-1)e}_{\text{feedback guidance}}
-\underbrace{2\beta^2d}_{\text{restoration}}.
\end{aligned}
\]
</div>
<p>恢复力来自 loss 中的二次项，不是 EMA 额外添加的正则项。在 current=old 时 d=0，它为零；current 移动而参考冻结时，它就指向 old。取期望和逐元素平均会保留这个分解。</p>
</details>

<p>第一项仍是刚才的推拉；第二项不看样本好坏，总指回 old。它并没有从 guidance 里减掉 <span class="math">\((2q-1)\Delta_{\rm fwd}\)</span>。只要 old 还没崩溃，回拉就可能压住有害的偏移，但它同样可能压住有益的更新。</p>

<p id="zh-nft-three-components"><strong>进一步拆开 loss：MSE 是接口，背后是三股力。</strong>固定一次采样及其 state s，令 <span class="math">\(v_{\rm fwd}^{\rm old}(s)=\mathbb E_{Q_{\rm old}}[u\mid s]\)</span>。把这个理想 old forward 场加进前面的 reward 加权回归，便得到：</p>

<div class="math" data-equation="nft-three-loss">
\[
\boxed{\begin{aligned}
\ell_{\rm NFT}
&=\underbrace{\beta(2r-1)\!\left[\|v_\theta-u\|^2-\|v_\theta-v_{\rm fwd}^{\rm old}\|^2\right]}_{\ell_{\rm guidance}}\\
&\quad+\underbrace{\beta(2r-1)\!\left[\|v_\theta-v_{\rm fwd}^{\rm old}\|^2-\|v_\theta-v_{\rm old}\|^2\right]}_{\ell_{\rm consistency}}\\
&\quad+\underbrace{\beta^2\|v_\theta-v_{\rm old}\|^2}_{\ell_{\rm restoration}}+C.
\end{aligned}}
\]
</div>

<p>这是逐样本等式，C 与 θ 无关；u、r、old 和理想 forward 场都停止梯度。总体 loss 对前述 <span class="math">\(x_0\sim p_{\rm old}(\cdot\mid c),\ t\sim\rho,\ \epsilon\sim\mathcal N(0,I)\)</span> 取期望。分别求负梯度，就能直接看到每项把 current 往哪里推：</p>

<div class="math" data-equation="nft-three-force">
\[
\boxed{\begin{aligned}
f=-\nabla_{v_\theta}\ell_{\rm NFT}
&=\underbrace{2\beta(2r-1)(u-v_{\rm fwd}^{\rm old})}_{\text{reward guidance}}\\
&\quad+\underbrace{2\beta(2r-1)(v_{\rm fwd}^{\rm old}-v_{\rm old})}_{\text{self-consistency}}\\
&\quad+\underbrace{2\beta^2(v_{\rm old}-v_\theta)}_{\text{restoration}}.
\end{aligned}}
\]
</div>

<p><strong>第一项从理想 old forward 场指向样本目标 u；第二项纠正实际 old 与理想 forward 场之间的 gap；第三项把 current 拉回实际 old。</strong>前两项随 2r−1 改变方向。<strong>在 on-policy 的 current=old 处，恢复项为零，只剩 reward guidance 与 consistency。</strong>前两项写成平方距离之差，是为了分离作用力，并不要求它们各自是非负 loss。</p>

<p><strong>有了旧数据，就有了恢复力吗？</strong>实验 1 保留 EMA rollout，只在构造训练 target 时把 old 的输出换成停止梯度的 current，训练又崩了（图7b）。仅用旧数据并不够；结合上面的力分解，这个对照支持 old anchor 的恢复作用。</p>

<p><strong>实验 2 说明：不使用 EMA，第二次更新也会产生恢复力。</strong>第一次更新从 current=old 出发，恢复项为零；参数移动后，第二次更新的 <span class="math">\(v_\theta^{(1)}\)</span> 已脱离冻结的 <span class="math">\(v_{\rm old}\)</span>，于是它的力可拆成 guidance 与返回 old 的 restoration（<a href="#eq-zh-mirror-force">恢复力分解</a>、图8）。第二次用的是另一半样本，不需要是和第一批同样的样本；共享参数已经移动，所以这些 state 同样会感受到偏移。</p>

<figure class="figure-compact" data-figure="nft_arxiv_restoration"><img src="/assets/blog/diffusion-rl/nft_arxiv_restoration.png" alt="图7：恢复消融、梯度峰值与力的尺度反转" loading="lazy" width="2400" height="1048"><figcaption>图7. 左：β=1、无 EMA，一次更新与两次 disjoint 更新首次达到 OCR=0.9 分别需要21与320个 optimizer steps，后者约慢15.2倍；灰色虚线为一次更新崩溃前的 pre-clipping 参数梯度模长。中：保留 EMA rollout、移除训练 anchor，train GenEval 仍崩溃。右：前18个 rollout 的第二次更新中，恢复输出力 RMS 小9.4倍，参数梯度模长大4.9倍，均为均值之比。</figcaption></figure>

<p><strong>反直觉的是，恢复力在输出空间更小，在参数空间却更强（<a href="#zh-detail-11">3.3节</a>来系统性探究这个现象）。</strong>把第二次更新的力分解，在相同 current 参数与 state 上测量：前18个 rollout 中，恢复输出力的平均 RMS 小约9.4倍，聚合参数梯度模长却大约4.9倍（图7c）。这不是 Adam 实际走出的步长比。在这个对照中，两次更新的训练没有在同一观察窗口内崩溃，却花了更多 optimizer steps 才达到相同的 OCR 阈值。</p>

<blockquote id="zh-detail-10"><p><strong>对于这里的 NFT 式回归，关键不是数据有多旧，而是求梯度时 current 是否已经脱离 loss 中的 old anchor。</strong>旧数据本身并不会在梯度里生成一个指回 old 的向量。NFT 的恢复力来自<a href="#eq-zh-mirror-force">正平方项</a>；EMA 跨 rollout 保留滞后的参照，同一 rollout 内用两份不重叠的 minibatch 依次更新，也会在第二步激活它。这是这种 loss 的性质，不是所有 off-policy 算法的共同性质。</p></blockquote>

<p id="zh-repulsion-discussion"><strong>Discussion：Reverse RL 的第二次更新，也会产生这种恢复力吗？</strong>不会自动产生 NFT 那样统一返回 old 的恢复项。回到<a href="#eq-zh-reverse-mse" data-equation-ref="reverse-mse">Reverse RL 的局部 MSE</a>：正 advantage 用正 MSE 拉近 target，负 advantage 用负 MSE 推远 target。NFT 的负支却是用正 MSE 拉向镜像 target。两种“推远”在 old 处可以给出相同梯度，离开 old 后却不同。</p>

<p>固定同一个 state、old 输出与 target u，沿用 <span class="math">\(e=u-v_{\rm old}\)</span>、<span class="math">\(d=v_\theta-v_{\rm old}\)</span>。取 β=1、略去共同的正权重，比较两种实现：</p>

<div class="math">
\[
\begin{aligned}
\ell_{\rm repel}&=-\|v_\theta-u\|^2,
&f_{\rm repel}&=-2e+\underbrace{2d}_{\text{away from old}},\\
\ell_{\rm mirror}&=\|v_\theta-(2v_{\rm old}-u)\|^2,
&f_{\rm mirror}&=-2e-\underbrace{2d}_{\text{toward old}}.
\end{aligned}
\]
</div>

<div class="figure-pair geometry-comparison">
<figure class="figure-compact figure-schematic" data-figure="nft_second_update_geometry"><img src="/assets/blog/diffusion-rl/nft_second_update_geometry.png" alt="图8：两次MSE下降方向及第二次更新的guidance与restoration分解" loading="lazy" width="2400" height="2871"><figcaption>图8. 蓝色是第一步的 MSE 下降方向；橙色实线是模型移动后的第二步方向，虚线拆成原 guidance 与返回 old 的 restoration。示意固定一个 state 和 target，不要求实际训练重复同一批样本。</figcaption></figure>
<figure class="figure-compact figure-schematic" data-figure="repulsion_geometry"><img src="/assets/blog/diffusion-rl/repulsion_geometry.png" alt="图8b：负MSE的两次下降方向均远离v tgt，偏移分力推离old" loading="lazy" width="2400" height="2871"><figcaption>图8b. 负 MSE：两次下降方向都远离 v_tgt，偏移分力也推离 old。沿用图8的布局与样式，只反转梯度方向。箭头是可平移的输出力向量。</figcaption></figure>
</div>

<p>在 <span class="math">\(d=0\)</span> 时，两者的力都是 <span class="math">\(-2e\)</span>；移动之后，负 MSE 放大偏移，镜像正 MSE 却拉回偏移。NFT 正负两支的二次项同号，因而共享<a href="#eq-zh-mirror-force">返回 old 的恢复项</a>。Flow-GRPO 的局部 MSE 则随 advantage 变号，跨样本的偏移分量可能相互抵消，并不保证恰好为零。</p>

<blockquote><strong>Insight：相同的第一次更新梯度，可以隐藏相反的后续动力学。如果当前算法不是纯on-policy更新，那么设计梯度提供器时</strong>，不只要看它现在把模型推向哪里，还要看模型移动后，它会是放大这次偏移，还是恢复这次偏移。</blockquote>

<p><strong>能不能不靠恢复力，直接消掉自一致性力？</strong> 理想做法是在每个 state 上无偏地去掉残差，留下奖励协方差。但算 <span class="math">\(\Delta_{\rm fwd}(s)\)</span> 需要理想前向场 <span class="math">\(\mathbb E_{\rm old}[u\mid x_t,t,c]\)</span>；同一 prompt 的一组终点是边际样本，不是给定这个 <span class="math">\(x_t\)</span> 的后验样本。单个 <span class="math">\(u\)</span> 虽然是条件均值的无偏样本，却不能同时充当基线与奖励配对来估计协方差。若真能逐 state 无偏消除，稳定训练还需不需要恢复，仍是开放问题。</p>

<p><strong>若仍需恢复，能否让它在需要时变强，而不是手调 EMA 的滞后程度？</strong> DiffusionART 走的是这条路：它用 prompt 组的奖励与终点协方差构造 guidance，避开显式的前向场回归，但没有无偏求出 state 后验协方差。<a href="#zh-detail-11">下一节</a>先看一个可测的问题：为什么第二次更新时，输出空间里很小的恢复力，到了参数空间却能主导更新？</p>

<h3 id="zh-detail-11">3.3 理解哪种力会很强</h3>

<h4 id="zh-force-comparison">3.3.1 五类力，经过三层后还剩多少？</h4>

<p>回到<a href="#eq-zh-chain">三层心智模型</a>，分析一股力的训练行为， 我们需要分析它的三层转化（<em>即三个量 + 两个率</em>）： 1. 作用到每个state上面的力的大小， 2. 每个state上这个力转化为该state上的梯度的转化率 3. 各个state的梯度聚合在一起， 形成总梯度。我们可以通过测三个量来分析它们：<strong>输出力大小 F → 单样本参数梯度大小 P → 跨 state 聚合梯度大小 A</strong>。两个箭头分别定义两个<em>率</em>：<strong>单样本响应率 = P/F</strong>：单位输出力能产生多大的参数梯度；以及<strong>聚合保留率 = A/P</strong>：各 state 的参数梯度相加后保留了多少。</p>

<details class="derivation" id="zh-force-conversion-proof">
<summary>回忆：三量两率如何连起来？</summary>
<p>沿用前文的输出力 <span class="math">\(f_i\)</span> 与单 state 参数方向 <span class="math">\(g_i=J_i^\top f_i\)</span>，三个量与两个率统一写为：</p>
<div class="math" data-equation="conversion">
\[
\begin{aligned}
F&=\frac1N\sum_i\|f_i\|,\qquad
P=\frac1N\sum_i\|g_i\|,\qquad
A=\left\|\frac1N\sum_i g_i\right\|,\\
\underbrace{\frac{P}{F}}_{\text{单样本响应率}}
&=\frac{\sum_i\|g_i\|}{\sum_i\|f_i\|},\qquad
\underbrace{\frac{A}{P}}_{\text{聚合保留率}}
=\frac{\|\sum_i g_i\|}{\sum_i\|g_i\|},\\
\frac{A}{F}&=\frac{P}{F}\times\frac{A}{P}.
\end{aligned}
\]
</div>
<p>统一模长与归约、分母非零时，上式严格成立。P/F 是按输出力模长加权的单样本响应率。</p>
</details>

<p>实践中会遇到五类力。其中恢复力有两种来源，所以表里分成六行：</p>

<ul><li><strong>Reverse RL （如FlowGRPO）的 policy 力：</strong>在 old 锚点沿随机 action 残差推拉；advantage 决定正负与尺度。</li><li><strong>Forward RL （如DiffusionNFT）的 guidance 力：</strong>来自 endpoint 的回归请求。排除 current–old 恢复项后，仍包含 reward covariance 和<a href="#zh-detail-9">前向–反向 consistency</a>。</li><li><strong>混合前向与反向的 guidance（DiffusionART）：</strong>在同一 prompt 内估计 reward 与 endpoint 的协方差，再把这个方向加到实际 rollout 的速度上。</li><li><strong>Off Policy策略产生的恢复力：</strong>撤销 current 相对 old 的变化。这里区分 EMA 的滞后 old，以及第二次更新时冻结的 old。</li><li><strong>KL／reference 力：</strong>限制 current 偏离 base model 太远的力。</li></ul>

<p>在同一个算法pipeline 里面， 我们可以根据<a href="#zh-detail-1">前文的&quot;矢量和&quot;心智模型</a> 来分解不同的力， 然后独立分析每份力的“三个量和两个率”。下表直接给出我们的实验结果：</p>

<figure id="zh-three-layer-probe" class="figure-compact force-summary" data-figure="force_measured_overview">
<div class="force-table-scroll" tabindex="0" role="region" aria-label="五类力、六项测量：三量两率实验结果">
<table class="force-table">
<thead><tr><th scope="col">力</th><th scope="col">测量来源</th><th scope="col">输出力<br>F</th><th scope="col">单样本梯度<br>P</th><th scope="col">聚合梯度<br>A</th><th scope="col">单样本响应率<br>P/F</th><th scope="col">聚合保留率<br>A/P</th></tr></thead>
<tbody>
<tr data-run="9mau8hwi" data-component="guidance"><th class="force-kind" scope="row">Flow-GRPO<br>guidance</th><td>Flow-GRPO</td><td>0.863</td><td>3.29</td><td>0.978</td><td>3.8</td><td>29.7%</td></tr>
<tr data-run="26rilzmp" data-component="guidance"><th class="force-kind" scope="row">DiffusionNFT<br>guidance</th><td>NFT</td><td>4.08</td><td>169</td><td>41.7</td><td>41.4</td><td>24.7%</td></tr>
<tr data-component="guidance"><th class="force-kind" scope="row">DiffusionART<br>guidance</th><td>ART</td><td>4.30</td><td>553</td><td>150</td><td>128.6</td><td>27.1%</td></tr>
<tr data-run="26rilzmp" data-component="restore"><th class="force-kind" scope="row">EMA 恢复力</th><td>NFT</td><td>0.765</td><td>107</td><td>39.8</td><td>139.7</td><td>37.2%</td></tr>
<tr data-run="adnxitig" data-component="restore"><th class="force-kind" scope="row">第二次更新<br>恢复力</th><td>NFT 双更新</td><td>0.567</td><td>78.2</td><td>32.7</td><td>137.9</td><td>41.8%</td></tr>
<tr data-run="9mau8hwi" data-component="reference_mse"><th class="force-kind" scope="row">Reference MSE</th><td>Flow-GRPO</td><td>0.435</td><td>63.4</td><td>25.8</td><td>145.6</td><td>40.6%</td></tr>
</tbody>
</table>
</div>
<figcaption>表1：论文表2的六项测量。F、P、A 的单位均为 10⁻³，输出取 L2 模长，参数梯度在 Adam／裁剪前测量。各行来自相应探针，不是算法的固定常数。</figcaption>
</figure>

<blockquote class="observation">
<p><strong>Observation：</strong>同样大小的输出力，哪一种更能推动参数？从 Flow-GRPO 到 NFT，再到 ART，单样本响应率从 <strong>3.8 → 41.4 → 128.6</strong>，而聚合保留率都在 25% 到 30% 左右。三种 guidance 的差距主要在单个 state 内就已出现。两种恢复力和 reference MSE 的输出力虽小，响应率却接近 140，聚合后还保留约四成。</p>
</blockquote>

<p>别把表里的 41.4 当成图9曲线的起点：表里是<strong>带 EMA 的 NFT</strong>，按输出力大小加权计算 P/F；接下来是<strong>另一次纯 on-policy NFT</strong>，图9等权平均各个有效 state 自己的响应率。前者比较不同力，后者追踪失稳前后的变化。</p>

<h5 id="zh-nft-art-dynamics">1. 从“三量两率”视角再深入剖析Forward Process RL的失稳来源</h5>

<p>把纯 on-policy NFT 跑长一些，分别追踪 guidance 的输出力、单样本响应率、保留率与 OCR reward：</p>

<figure id="zh-force-stability" class="figure-compact" data-figure="force_stability"><img src="/assets/blog/diffusion-rl/force_stability_nft.png" alt="图9：NFT 的输出力、单样本响应率、保留率和 OCR reward 长期曲线" loading="lazy"><figcaption>图9：纯 on-policy NFT 的失稳主要伴随单样本响应率尖峰，而非聚合保留率暴涨。横轴为 rollout；响应率对有效 state 等权平均。</figcaption></figure>

<p>NFT 的单样本响应率从初始约 <strong>44</strong> 升至 rollout 44、45 的 <strong>1239、2784</strong>，同期 train OCR 崩溃。输出力和聚合保留率都没有相应的跃升。放大发生在<strong>每个 state 的输出力映射成参数梯度</strong>这一步，不是更多 state 的梯度突然同向。这里是逐 state 比值的等权均值，不能直接拿它和表1的加权响应率比大小。</p>

<p>那么，模型究竟在响应什么？在<a href="#zh-clean-self-reflow">训练权重恒为 1 的朴素端点回归对照</a>里，模型没有好坏样本可区分，只剩让反向速度场拟合直线前向加噪目标的 self-reflow 请求，OCR 仍会崩溃。这说明一致性力本身就可能伤害生成；图9定位了真实 NFT 训练中的放大环节，但没有单独测出尖峰有多少来自这一项。</p>

<h5 id="zh-restoration-rescue">2. 两种恢复力怎样救援？</h5>

<p>表1已经显示：NFT EMA 与第二次更新的恢复 单样本响应率和聚合保留率都很高， 单样本响应率为约为 <strong>140、138</strong>，保留率约为 <strong>37%、42%</strong>。所以输出空间看起来小，但是转化为梯度的约束很强， 会明显挤占提升reward的力的梯度。</p>

<p>为什么恢复请求更容易被共同实现？在局部线性近似下，一次参数移动 <span class="math">\(\Delta\theta\)</span> 在各 state 造成的变化为 <span class="math">\(d_i\approx J_i\Delta\theta\)</span>。<strong>取同一个参数方向 <span class="math">\(-\Delta\theta\)</span>，就能同时撤销所有 state 的变化：<span class="math">\(J_i(-\Delta\theta)\approx-d_i\)</span>。</strong>这就是“共同可实现”，不要求各 state 的输出方向相同。</p>

<p>用均匀加权、未归一化的输出 MSE 看它如何聚合，省略共同正系数：</p>

<div class="math">
\[
\begin{aligned}
g_i^{\rm restore}&=-J_i^\top J_i\Delta\theta,\\
\left\langle g_i^{\rm restore},-\Delta\theta\right\rangle
&=\|J_i\Delta\theta\|^2\ge0,\\
\left\langle \frac1N\sum_i g_i^{\rm restore},-\Delta\theta\right\rangle
&=\frac1N\sum_i\|J_i\Delta\theta\|^2.
\end{aligned}
\]
</div>

<p>每个 state 的恢复贡献都带着一部分“往回走”的分量：<strong>沿共同撤回方向的贡献只会累加，不会正负抵消</strong>；垂直于它的部分仍可能抵消。实际 loss 的权重和归一化须保留在各项内部。这提供了恢复一致性的局部解释，但不能单凭它推出单样本响应率必然更高。</p>

<blockquote><p><strong>Insight：共同可实现，比输出方向相同更重要。</strong> 恢复试图撤销一组已经实现过的函数变化。这为高转化率提供了机制直觉，不要求各 state 的输出力同向，也不保证恢复一定主导。</p></blockquote>

<p>把两种恢复力的输出力、单样本响应率与聚合保留率分别展开：</p>

<figure id="zh-restoration-three-metrics" class="figure-compact" data-figure="restoration_three_metrics"><img src="/assets/blog/diffusion-rl/restoration_three_metrics.png" alt="图10：NFT EMA 与第二次更新恢复力的输出力、单样本响应率和聚合保留率" loading="lazy"><figcaption>图10：两种恢复力的三项诊断。横轴为 rollout；响应率为逐窗口 P/F，保留率为 A/P。现有数据只覆盖前20轮。</figcaption></figure>

<p>这些短程曲线显示了恢复力如何转化，尚不能回答 guidance 出现长期 spike 时，它能否跟上并约束更新。</p>

<p>不过，EMA 与第二次更新不是同一种救援时序：</p>

<ul>
<li><strong>第二次更新：</strong>第一次从 current=old 出发，没有恢复；第二次有了恢复，但本轮结束就把 old 同步到 current，下一轮又从零开始。</li>
<li><strong>EMA：</strong>old 跨 rollout 滞后，恢复不会每轮清零；rollout 和 target 也跟随这个缓慢变化的 old。</li>
</ul>

<p></p>

<h5 id="zh-flow-force-mapping">对照：为什么 Flow-GRPO 在单个 state 上的响应就这么低？</h5>

<p>不能把 Flow-GRPO 的低转化全部归因于跨 state 抵消。完整 Flow-GRPO 的时间曲线里，单样本响应率 本身就在个位数，保留率却与 NFT 接近：</p>

<figure id="zh-flow-mapping-course" class="figure-compact" data-figure="flow_mapping_course"><img src="/assets/blog/diffusion-rl/flow_mapping_course.png" alt="图11：完整 Flow-GRPO 的单样本响应率 与聚合保留率时间曲线" loading="lazy"><figcaption>图11：Flow-GRPO 的低响应率在跨 state 聚合之前就出现。分别绘制两个更新窗口；响应率为 P/F，保留率为 A/P。</figcaption></figure>

<p>在 old 锚点，Flow-GRPO 沿随机 action 残差的轴推拉。<strong>一个 state 的参数梯度，已经是输出各坐标梯度贡献的和：</strong><span class="math">\(g_i=J_i^\top f_i=\sum_{d=1}^{D}f_{i,d}\nabla_\theta v_{\theta,d}(s_i)\)</span>。探索噪声的各坐标独立，advantage 只能整体缩放或翻转这支箭头，不能替某个坐标单独选符号。共享参数收到的贡献因而可能在同一个 state 内抵消，这与跨 state 聚合是两回事。NFT 的方向来自采样终点，ART 的方向来自 reward 与终点的协方差；坐标之间带着结构，更可能请求模型能一起实现的变化。这是表1响应率差异的一种解释，并非仅凭响应率就能给算法效率排序。</p>

<p></p>

<h5 id="zh-art-longrun">DiffusionART 换掉了哪股力？为什么高响应也可以稳定？</h5>

<p>我们的方法 Diffusion-ART 在 prompt 组内显式构造 reward–endpoint covariance，聚合后单位化，再据此构造冻结的速度场 target。每轮用两个 disjoint mini-batch 更新：第二次更新时，current 已经移动、old 与 target 仍冻结，因此可以把实际力独立拆成 guidance 与 restoration。它不靠 NFT 的 mirror regression 来间接产生 guidance。</p>

<p>写成 target 就是 <span class="math">\(v_{\rm old}(s_i)+G(c)\)</span>，其中 <span class="math">\(G(c)\)</span> 是组内协方差归一到单位 RMS 的方向。</p>

<p>代价在哪里？理想的方向要问“已经看到这个 <span class="math">\(x_t\)</span>，哪些 endpoint 与高 reward 一起出现？”ART 问的是“同一个 prompt 下，哪些 endpoint 与高 reward 一起出现？”也就是用 <span class="math">\(\operatorname{Cov}(R,x_0\mid c)\)</span> 近似依赖 <span class="math">\(x_t\)</span> 的后验协方差方向。这是边际与后验的差距：噪声越高，state 通常透露的终点信息越少，共享方向的近似也越有依据。</p>

<p>先把 ART 与纯 on-policy NFT 放在一起看。为避免口径混淆，下面两者的单样本响应率都用 P/F，而不是图9里逐 state 比值的等权平均。NFT 的响应率尖峰伴随 reward 崩溃；ART 的响应率也会上升，却没有在这段训练中出现同样的 reward 崩溃。</p>

<figure id="zh-art-nft-comparison" class="figure-compact" data-figure="art_nft_force_comparison"><img src="/assets/blog/diffusion-rl/art_nft_force_comparison.png" alt="图12a：纯 on-policy NFT 与 ART 的输出力、单样本响应率、聚合保留率和训练 OCR 对比" loading="lazy"><figcaption>图12a. 同一 SD3.5-M／OCR 场景下的三层诊断和 train OCR。每窗口抽样80个 state，测量 Adam／裁剪前的 LoRA 梯度；响应率为力模长加权的 P/F，纵轴采用平方根间距。NFT 的响应率和保留率连接已有有效点，不填补中间的未定义值。NFT 取单次更新，ART 取第一窗口。横轴为 rollout，不是相同计算预算：NFT 每轮更新一次，ART 两次，采样与 state 构造也不同。</figcaption></figure>

<p>把 ART 继续跑到 777 个 rollout 边界，最近50轮的 train OCR 均值仍约 <strong>0.962</strong>。它并不是把响应率固定在一个小值：最近50个第二更新窗口，guidance 的响应率已到约 <strong>2800</strong>，restoration 约 <strong>9000</strong>。恢复输出力均值只有 guidance 的约 <strong>40%</strong>，但响应率与保留率都更高。三个量走完，恢复的诊断聚合梯度在 <strong>49/50</strong> 个窗口大于 guidance，配对模长比平均约 <strong>2.7</strong>。</p>

<figure id="zh-art-restoration-longrun" class="figure-compact" data-figure="art_longrun_restoration"><img src="/assets/blog/diffusion-rl/art_longrun_restoration.png" alt="图12b：ART 第二次更新的 guidance 与 restoration 长跑诊断" loading="lazy"><figcaption>图12b. ART 第二更新窗口的响应率、聚合保留率、恢复／引导梯度模长比与 train OCR。每窗口同一组80个诊断 state；A 是其 raw LoRA 梯度平均向量的模长，不是完整训练 batch 或 Adam 更新。响应率用对数轴，不平滑；(c)虚线为等模长。</figcaption></figure>

<p><strong>为什么两次更新的 restoration 更好？关键是 adaptive。</strong>第一步产生实际漂移，第二步相对冻结 old 自动形成恢复。它有两层适应性：漂移越大，输出恢复力越强；如果 guidance 的高响应方向主导了首次移动，这份位移对应的 restoration 也可能有高响应。图12b中，两股响应共同增长，恢复响应持续高于 guidance，与这种反馈机制一致。</p>

<p>因此，高响应本身不是崩溃阈值。我们的机制解释是：NFT 的第二项会参与梯度竞争，可能分走 reward 学习的更新，这有助于理解 NFT 在部分视频任务中为何更慢。NFT 在尖峰时放大的也可能是这股一致性力；ART 去掉了这个请求，恢复力又能对本轮漂移作出响应。不过，<strong>49/50 个窗口的恢复梯度模长更大，不等于两向量正好相反</strong>，也不是 Adam 实际撤销了多少的测量。单次长跑没有证明两步更新能挡住所有尖峰。</p>

<blockquote><strong>Insight：ART 的稳定性要从 guidance 与 restoration 两层理解。</strong>共享 covariance 避开 NFT 特有的自一致性项，两次更新则让恢复响应本轮实际漂移。</blockquote>

<p><strong>少步蒸馏后做 RL，为什么还要问训练的 state 从哪来？</strong>蒸馏要让一次大步走到多次小步的落点，不要求中途速度满足直线前向加噪的一致性。NFT 用生成终点重新加噪造出的 <span class="math">\(x_t\)</span>，分布可能不同于少步采样器实际经过的 <span class="math">\(x_t\)</span>；一致性项还会要求模型改变原有的大步走法。我们在已经蒸馏的模型上做 NFT 时，也观察过少步能力退化。训练顺序可选时，建议先做 NFT，再做少步蒸馏。ART 直接在采样器走过的 state 上训练，又不发出那项一致性请求；它避开的是这两种干扰，不保证微调后少步能力一定无损。</p>

<p id="zh-art-flash"><strong>Flash 省掉的是哪些步？</strong>终点 reward 仍要走完整条 ODE 轨迹才能算。Flash 只减少反向传播的位置：在 HunyuanVideo（13B）的 16 步中，每轮从噪声最高的前 4 个位置不放回抽 2 个，两次更新共用这两个位置和缓存的 old 速度。按每个 prompt 内的轨迹对半分，两半都保留所有 prompt。每次更新处理的样本–时间步对降到全轨迹 ART 的 <strong>1/8</strong>，按训练步数看的视觉质量和运动质量曲线相近；这不是端到端墙钟提速 8 倍。</p>

<figure id="zh-hunyuan-art-flash" class="figure-compact" data-figure="hunyuan_art_flash"><img src="/assets/blog/diffusion-rl/hunyuan_art_flash_comparison.png" alt="图12c：HunyuanVideo 上全轨迹 ART 与 Flash 的视觉、运动质量训练曲线" loading="lazy"><figcaption>图12c：每轮都生成完整视频，只改反传的位置。横轴为训练 step；Flash（橙色）只训 2 步，全轨迹 ART（蓝灰色）训 16 步。两者都学到了 VQ 和 MQ，曲线并不重合。</figcaption></figure>

<p>论文导言提到训练阶段提速 25 倍。读这个数，要区分反传开销和整轮耗时：例如 50 步里只反传 2 步，要处理的样本–时间步对就是原来的 1/25。图12c 直接展示的是 16 选 2 的学习曲线，不是 25 倍的端到端计时。</p>

<p>为什么选高噪声，而不照搬 Flow-GRPO-Fast 的时间窗口？后者要避开随机动作难以分到终点 reward 的位置；ART 直接给出共享的 endpoint 方向，高噪声处这个方向又更接近状态条件方向。在论文的视频实验里，Flash 对选步没那么敏感：一般配方是在噪声水平 <span class="math">\([0.95,1]\)</span> 中随机训两步；只训第一步也有相近的学习速度和稳定性，但达到的 reward 略低。</p>

<p><strong>双流模型也用同一对时间步吗？</strong>MiniMax-H3 的实测配方是同一批音视频片段分别组合两路 reward，两路共享的是 DeSync 和 ImageBind 两项：全参数微调，每轮 32 个 prompt，每个生成 8 段约 5 秒的音视频（864 × 480，24 fps，124 帧，10 步 ODE）。视频从前 4 步选 2 步（<span class="math">\(\sigma\in[0.966,1]\)</span>），音频从前 3 步选 2 步（<span class="math">\(\sigma\in[0.923,1]\)</span>）；两流独立、各自不放回，只在各自选中的步计算 loss，再等权平均。</p>

<details class="derivation">
<summary>MiniMax-H3：六个分数如何变成两个冻结的 target？</summary>
<p>对同一 prompt 的 8 个样本，每个 reward 分量分别减去自己的组内均值、除以自己的组内标准差。下式中的名字均指标准化后的分数：</p>
<div class="math" data-equation="h3-flash-reward-mix">
\[
\begin{aligned}
R_{\rm video}&=\mathrm{VideoAlign}+1.5\,\mathrm{HPSv3}+\mathrm{DeSync}+0.5\,\mathrm{ImageBind},\\
R_{\rm audio}&=0.5\,\mathrm{AudioBox}+\mathrm{CLAP}+\mathrm{DeSync}+0.5\,\mathrm{ImageBind}.
\end{aligned}
\]
</div>
<p>每条流都用全部 8 个样本估计并冻结自己的 covariance guidance，再按每个 prompt 的 4 + 4 个不重叠样本做两次更新。AdamW 学习率为 <span class="math">\(10^{-5}\)</span>，对冻结参考速度的 MSE 系数为 <span class="math">\(10^{-3}\)</span>；这是这次运行实际用的值。</p>
</details>

<figure id="zh-mini-h3-flash-rewards" class="figure-compact" data-figure="mini_h3_flash_rewards"><img src="/assets/blog/diffusion-rl/mini_h3_flash_rewards.png" alt="图12d：MiniMax-H3 的六项训练 reward；DeSync 总体上升，ImageBind 在后段回落。" loading="lazy"><figcaption>图12d：同一次 64 GPU 训练（上下文并行度 2）的前 75 个 rollout；画的是组内标准化前的六项训练分数，不是加权目标或独立评测。分量并不总是同步改善，例如 ImageBind 在后段回落。</figcaption></figure>

<h4 id="zh-force-competition-role">3.3.2 什么时候需要考虑力的大小？存在两股力竞争的时候。</h4>

<p>一股力被整体缩放，Adam 可能大幅淡化尺度变化；两股力的比例改变，却会改变输入优化器的方向。这里主要讨论两种情况下我们会遇到“两股力”的竞争： 1. 使用Off Policy技巧稳定训练（对应Case Study 1），以及 2. 使用KL loss来防止微调导致漂移过远 （对应Case Study 2）。 </p>

<p><strong>Case Study 1：不同Guidance Strength什么时候才会产生影响？</strong></p>

<p>一个实验就能让这个现象一目了然：NFT（无 EMA；第一次更新从 current=old 出发），两组<span class="math">\(\beta\)</span>值， 分别为1和0.1。 根据<a href="#eq-zh-mirror-force" data-equation-ref="mirror-force">前文的分解</a>， beta和guidance力的大小成正比（此处guidance混入了reward-improving guidance 和 self-consistency force)。对两组实验分别设置每次rollout进行一次更新和两次更新，如<a href="#zh-nft-restoration-role">前文</a>讨论， 如果是两次更新，那么第二次更新会产生恢复力。</p>

<figure class="figure-compact" data-figure="mirror_dynamics"><img src="/assets/blog/diffusion-rl/mirror_dynamics_compact.png" alt="图13：β=1和0.1的一次更新与两次 disjoint 更新 OCR 曲线" loading="lazy" width="2400" height="930"><figcaption>图13：一次更新与两次 disjoint 更新的 OCR 曲线。左 β=1，右 β=0.1；横轴为 optimizer step。第二次更新引入恢复，改变了力的竞争。</figcaption></figure>

<blockquote class="observation">
<p><strong>Observation：</strong></p>
<ul>
<li>如果只有一次更新，那么 β=0.1 和 β=1 的 reward 上升速度没有明显差异（对比青色线）。</li>
<li>如果每次 rollout 两次更新，那么 β=0.1 和 β=1 的 reward 上升速度差异巨大：β=0.1 要快很多，但后期明显更不稳定。</li>
</ul>
</blockquote>

<p>把<a href="#eq-zh-mirror-force" data-equation-ref="mirror-force">已有的 NFT 力分解</a>同除以共同的正系数 <span class="math">\(2\beta^2\)</span>，便能看清竞争：</p>

<div class="math" data-equation="mirror-relative-scale">
\[
\frac{f}{2\beta^2}
=\underbrace{\frac{2r-1}{\beta}(u-v_{\rm old})}_{\text{guidance}}
-\underbrace{(v_\theta-v_{\rm old})}_{\text{restoration}}.
\]
</div>

<p>第一次 current=old，恢复项为零；β 主要改变 guidance 的整体尺度， 根据<a href="#zh-detail-2">现代优化器的整体尺度近似不变性</a>， 第一次更新的参数位移和输出空间位移应该差不多。第二次 current 已移动、old 仍冻结，相似的位移对应提取共同系数后相似的恢复项，而改变 β 就改变了 guidance 的相对份额。</p>

<figure id="zh-force-competition" class="figure-compact" data-figure="force_competition"><img src="/assets/blog/diffusion-rl/force_competition_compact.png" alt="图14：首次更新位移及第二窗口恢复与 guidance 的强度和方向" loading="lazy" width="2400" height="960"><figcaption>图14：初次移动相近，后续竞争不同。左为首个 update 的输出变化 MSE；中、右为第二窗口恢复／guidance 梯度的模长比与 cosine。</figcaption></figure>

<p>按 <span class="math">\(\beta=1\)</span> 和 <span class="math">\(\beta=0.1\)</span> 的顺序，第一次更新的输出变化 MSE 分别为 <strong>0.002318、0.002311</strong>，参数位移模长均约 <strong>0.888</strong>。但第二次更新时，公式中恢复相对 guidance 的<strong>系数</strong>缩小到十分之一，两次运行（代码版本不同）的结果与这个方向一致：在前 18 个 rollout 的第二更新窗口，先分别平均恢复力和 guidance 的聚合梯度模长，再相除，比值从 <strong>4.85 降到 0.78</strong>。起步几乎同样远，随后学得快慢却不同：<strong>同一个力的尺度，在没有竞争力（这里是恢复力）时是整体尺度，有了恢复力后就成为相对尺度。</strong>附录 E 的探针尤其直观：在 <span class="math">\(\beta=1\)</span> 的第二次更新中，恢复的输出 RMS 只有 guidance 的约九分之一，到了参数端却接近它的五倍。</p>

<p id="zh-ema-competition"><strong>EMA 调参的本质：让预设恢复机制接住 gradient spike。</strong>EMA 的 decay / schedule 预设参考的跟随时序，β 调节反馈与恢复的相对强度。调参要让恢复在危险更新出现时提供足够反向约束，同时不过度压慢平时的 reward 学习。与之相比，两次更新直接根据本轮实际漂移产生恢复，减少了对跨 rollout 预设时序的依赖。</p>

<p>这里预设的是机制与系数，实际 lag 和恢复梯度仍随漂移及 Jacobian 变化。“接住”指限制有害更新的合力，不等于恢复范数更大就必然稳定；方向和 Adam 预条件同样重要。现有 on-policy NFT 的响应率 spike 与 collapse 相伴，并未单独证明改一套 EMA schedule 就能避免该次 collapse。</p>

<p>实际调 NFT 时，把 β 与 EMA 的滞后一起看。每轮只更新一次，恢复靠跨轮的滞后提供；每轮更新两次，第二步已经有回拉，论文的经验是较小的 EMA 滞后通常就够，但早期 reward 可能升得慢些。</p>

**Case Study 2：连续时间、连续空间 RL 中，KL 应该怎么调？**

KL／reference 与恢复力都在撤销模型已经实现过的函数变化，区别在于拉回哪里：恢复力拉回本轮冻结或 EMA 的 old，reference 正则拉回固定的 base。前文“共同可实现”的直觉也适用于这里：撤销已经实现过的变化，与提出一组新的 reward 请求不同。小的 reference 残差，不一定对应弱的参数约束。下面使用 model-output MSE 正则，不是严格的分布 KL。

<p>调系数 <span class="math">\(\lambda\)</span>，本质是在调最终进入合力的 <span class="math">\(\lambda\bar g_{\rm ref}\)</span>，而不只是调 loss 或输出力的比例。Recall 三层心智模型：输出力大小 → 单样本梯度响应 → 跨 state 聚合梯度。连续空间中，不同方向的单样本响应率不同，跨 state 的保留率也不同。两个箭头走完，相似的输出力可以变成完全不同的参数影响。例如，Flow-GRPO 的 raw reference 输出力约为 guidance 的<strong>一半</strong>，聚合梯度却约为其 <strong>26 倍</strong>；只在第一层比较大小，就会严重低估约束。</p>

<details class="derivation"><summary>同一算法、同一窗口：按各自轨迹标定</summary>

<p>我们可以用同窗口诊断算一个等模长系数：<span class="math">\(\lambda_{\rm match}=A_{\rm guidance}/A_{\rm ref}\)</span>。这里 A 是逐窗口聚合梯度模长的均值，NFT guidance 已剥离 old-policy 恢复项：</p>

<div class="force-table-scroll" tabindex="0" role="region" aria-label="不同算法的 reference 等模长系数">
<table class="force-table">
<thead><tr><th scope="col">训练范式／算法</th><th scope="col">Guidance 聚合梯度<br>A</th><th scope="col">Raw reference 聚合梯度<br>A</th><th scope="col">等模长系数<br>λ</th></tr></thead>
<tbody>
<tr><th scope="row">Forward／NFT + EMA</th><td>0.0417</td><td>0.00539</td><td><strong>7.73</strong></td></tr>
<tr><th scope="row">Reverse／Flow-GRPO Fast</th><td>0.000377</td><td>0.0696</td><td><strong>0.00541</strong></td></tr>
</tbody>
</table>
</div>

<p>在这些已测状态上，NFT 需要约 <strong>7.7</strong> 的系数，reference 才与 guidance 的聚合梯度等模长；Flow-GRPO Fast 约 <strong>0.0054</strong>。这些实验的训练系数实际均为 <strong>0</strong>：表中的数据是少数几次rollout的平均值，不对不同算法KL最优系数构成建议，仅旨在直觉上帮助理解这个现象。</p>

</details>

<p><strong>怎样先估量级？</strong>固定表1测得的 raw reference 梯度作同一把尺，令 <span class="math">\(\lambda_{\rm match}=A_{\rm guidance}/A_{\rm ref}\)</span>。论文 §6.2 给出如下离线换算，梯度沿用表1的单位：</p>

<div class="force-table-scroll" tabindex="0" role="region" aria-label="论文的 reference 梯度等模长换算">
<table class="force-table">
<thead><tr><th scope="col">Policy</th><th scope="col">Guidance 聚合梯度</th><th scope="col">Raw reference 聚合梯度</th><th scope="col">等模长系数</th></tr></thead>
<tbody>
<tr><th scope="row">Flow-GRPO</th><td>0.978</td><td>25.8</td><td>0.0379</td></tr>
<tr><th scope="row">DiffusionNFT</th><td>41.7</td><td>25.8</td><td>1.62</td></tr>
<tr><th scope="row">DiffusionART</th><td>150</td><td>25.8</td><td>5.81</td></tr>
</tbody>
</table>
</div>

<blockquote><p><strong>等模长不是最优点。</strong>三个数回答的是“换一种 policy，同一份 reference 梯度乘多少才一样长”，不是三次训练各自调出的最佳 KL 系数。真正调参时，在自己的模型和训练窗口量两股聚合梯度，比较 <span class="math">\(\lambda A_{\rm ref}\)</span> 与 <span class="math">\(A_{\rm guidance}\)</span>，再结合方向、reward 和相对 base 的漂移决定要多强的约束。前面 H3 实际用的 <span class="math">\(10^{-3}\)</span> 与这里的 5.81 回答的是不同问题。</p></blockquote>

<blockquote><strong>Insight：KL 系数不能脱离 policy 力的转化来选。</strong> 应对齐跨state的聚合梯度，而不是只对齐第一层的 loss／输出力；根据聚合梯度的比例来调整KL系数，以决定KL力该有多强。</blockquote>

<blockquote><strong>Insight：在设计恢复力这种保护机制时，平时不能让保护机制压掉reward学习，危险时也不能让它跟不上 guidance。</strong> 同时监控两股力的输出大小、单样本响应率、聚合保留率，以及加权后的参数合力；第二次更新和 KL 调参，都是这个竞争问题。</blockquote>

<h2 id="zh-recipes" data-section-key="recipes">4. 选配方前，我们会先测什么？</h2>

<p>分析复杂的 Diffusion RL 算法，可以先把它翻译成每个 state 上最直观的训练接口：<strong>MSE loss</strong>。再用<a href="#zh-force-comparison">“三量两率”分析法</a>，沿着输出力大小、单样本响应率和跨 state 的聚合保留率，判断<strong>哪些力在合力中占主导<span>；这些力是否提升 reward，再用对照实验判断</span></strong>。调控力的比例，也应以聚合后的梯度影响为依据。</p>

**Reverse：看 action 如何混合。** 测逐噪声位置梯度模长和与合力的 cosine，问有影响的 action 能否改变 reward。试有信息的短窗口、受控 initial noise 或更好的 baseline，分别比较学习进展和减少 backward 的收益。

**Forward：看各股力如何混合。** 在同点同时测 guidance/restoration 输出力和参数梯度，再看二者 cosine 与合力方向。小 loss 分项也可能主导；对抗的方向也不一定精确反向。

**稳定性：看函数实际怎么动。** 固定 state 测 current–reference gap 与真实输出变化。Adaptive restoration 很值得探索：允许有用移动，在危险漂移时介入。当前曲线提出这个实验方向，还没有证明某个规则有效。

<p></p>

统一的问题不是“loss 降了多少”，而是：**哪些方向到达了共享更新，它们实现了什么？** Reverse 把问题藏在 action credit 里，Forward 把问题藏在回归力的转化里。让中间量可见，往往是理解异常曲线最快的方式。
