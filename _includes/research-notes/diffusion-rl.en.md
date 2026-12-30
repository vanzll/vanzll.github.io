<p><em>This post is a companion to our paper <a href="https://arxiv.org/abs/2612.26994">Supercharging Visual Generation: Observations, Insights, and Recipes for Scaling Diffusion Reinforcement Learning</a>. Here we focus on the intuition behind the experiments and what to try in practice. The paper gives the formal derivations and experimental details.</em></p>

<p>This post looks at policy optimization in continuous-time generative models through the lens of image and video generation. How can we train diffusion and flow matching models efficiently and stably? We call this reward-based post-training <strong>diffusion RL</strong>. Depending on how reward becomes a model update, there are three common approaches:</p>

<ol><li><strong>Reverse-process RL</strong>, such as <a href="https://arxiv.org/abs/2505.05470">Flow-GRPO</a>, treats denoising as a sequence of actions and uses the final reward to update the policy that took them.</li><li><strong>Forward-process RL</strong>, such as <a href="https://arxiv.org/abs/2509.16117">DiffusionNFT</a>, scores generated samples, adds noise to them again, and turns reward feedback into a regression problem along the forward process.</li><li><strong>Backpropagation through the reward model</strong>, as in <a href="https://arxiv.org/abs/2304.05977">ReFL</a>, lets reward gradients flow through the generation process to guide updates directly.</li></ol>

<p>The first two need only a score, so they can use black-box reward models such as Gemini 3.1 Pro via an API. The third requires gradients through the reward computation, so we need access to the model itself. <strong><span>We focus on the first two approaches and on methods that combine them, such as our earlier work <a href="https://arxiv.org/abs/2610.12572">DiffusionART</a>. What makes them work, and where do they fall short?</span> Here are the takeaways we hope will inform future research and practice.</strong></p>

<div hidden="hidden" data-box-start="takeaways"></div>

<blockquote id="en-takeaways"><strong>Overview of takeaways</strong></blockquote>

<p><strong>I. A mental model for continuous-space policy optimization</strong></p>

<ol start="1">
<li>Signed MSE gives continuous-space policies a common training API. Its target supplies a force, not a destination. That force serves only to set the direction and scale of the gradient. <a href="#en-target">§1</a></li>
<li>Per-state gradient response is the quantity that most clearly distinguishes the forces produced by different algorithms. <a href="#en-three-layer-probe">§4.2</a></li>
<li>Forces and gradients are vectors: they add and can be decomposed to largely help analysis of algorithm behavior. <a href="#en-detail-1">§1.1</a></li>
<li>Relative scale determines how forces compete and which way the resultant force points. Its direction, not its magnitude, is key to how the algorithm behaves. <a href="#en-detail-2">§1.2</a></li>
<li>When tuning competing forces, for example through the KL coefficient, compare their aggregate gradients, not their force magnitudes or loss values. Forces in different directions can elicit gradients that differ by orders of magnitude. This is one way continuous-space RL differs from discrete-space RL. <a href="#en-kl-match">§4.2</a></li>
</ol>

<p><strong>II. Reverse RL: action credit and timestep selection</strong></p>

<ol start="6">
<li>The denoising MDP is special: the timestep gives us a prior on the error of the prompt-group baseline, which directly affects how accurately we assign credit. <a href="#en-detail-5">§2.3</a></li>
<li>Thanks to parameter sharing, training just a few timesteps can benefit all the others. <a href="#en-gate-transfer">§2.4</a></li>
<li>Flow-GRPO-Fast systematically improves efficiency by using this prior to train where action credit is clearer, giving reward-improving gradients a larger share of the aggregate gradient and spreading the gains across all timesteps through shared parameters. <a href="#en-detail-7">§2.5</a></li>
<li>Flow-GRPO-Fast is very sensitive to training timestep selection, especially in video tasks. The reward often fails to improve without manual tuning. <a href="#en-video-window">§2.5</a></li>
</ol>

<p><strong>III. Forward RL: endpoint regression, dual branches, and restoration</strong></p>

<ol start="10">
<li>Forward RL combines the pretraining loss with importance sampling to fit a reward-tilted endpoint distribution. <a href="#en-detail-8">§3.1</a></li>
<li>This objective inevitably introduces a forward–reverse consistency force that, on its own, can cause reward to collapse during post-training. <a href="#en-nft-demystifying">§3.2</a></li>
<li>DiffusionNFT’s two branches and reward centering help cancel this force across samples, but exact cancellation at each state is difficult because the state-specific importance sampling normalizer is hard to estimate. <a href="#en-detail-9">§3.2.1</a>, <a href="#en-nft-centering">§3.2.2</a></li>
<li>Linear re-noising can create a mismatch between the state distributions at training and inference. <a href="#en-state-mismatch">§3.3.3</a></li>
<li>With the right loss, the fundamental difference between off-policy and on-policy RL in continuous space is restoration: a pull back toward the old policy. <a href="#en-nft-restoration-role">§3.2.3</a></li>
<li>Restoration can stabilize training yet slow learning by countering both dangerous and reward-improving gradients. <a href="#en-force-competition-role">§4.1</a></li>
</ol>

<p><strong>IV. Mixed Forward-Reverse RL</strong></p>

<ol start="16">
<li>DiffusionART removes the consistency force before aggregation at the cost of a conditional–marginal bias in its guidance. <a href="#en-nft-art-tradeoff">§3.3.3</a></li>
<li>Two updates per rollout can introduce restoration which is adaptive in both per-state gradient response and drift, substantially reducing the impact of this bias without having to tune EMA restoration strength. <a href="#en-restoration-rescue">§3.3.2</a></li>
<li>The further a model is away from forward consistency under linear re-noising, the more likely forward RL is to damage its existing capabilities. Few-step distilled models are a particularly important example. <a href="#en-few-step">§3.3.3</a></li>
</ol>

<div hidden="hidden" data-box-end="takeaways"></div>

<h2 id="en-target" data-section-key="target">1. A mental model for RL in continuous generative processes</h2>

<p><strong>Signed MSE is the common training interface for forward and reverse diffusion RL.</strong> On one side is the policy output, usually the denoising velocity <span class="math">\(v_\theta\)</span>. On the other is a target velocity <span class="math">\(v_{\rm tgt}\)</span> through which no gradient flows. With D output elements, the loss and its force are <span class="math" data-equation="force">\(\ell=\frac{\lambda}{D}\|v_\theta-v_{\rm tgt}\|^2\); \(f=-\nabla_{v_\theta}\ell=\frac{2\lambda}{D}(v_{\rm tgt}-v_\theta)\)</span>. The algorithm sets the signed coefficient λ: λ &gt; 0 pulls the output toward the target, and λ &lt; 0 pushes it away. We call <span class="math">\(f\)</span> the output force: the <strong>negative gradient</strong> of the loss with respect to velocity. Algorithms differ in three choices: the state s at which to evaluate <span class="math">\(v_\theta\)</span>, the target <span class="math">\(v_{\rm tgt}\)</span>, and the sign and magnitude of λ. In each case, training combines the effects of forces at intermediate states.</p>

<p><strong>The target supplies a gradient, not a destination.</strong> We have seen this in <a href="https://arxiv.org/abs/2210.02747">Flow Matching</a>: many paths can pass through the same noisy state. The optimal MSE prediction is the conditional mean of their velocities. It cannot match each target. A post-training target need not be the velocity field we ultimately want either. Its job is to supply a force of the right size and direction to improve reward.</p>

<blockquote><strong>Insight: MSE is a common training interface for diffusion RL. The MSE target sets the magnitude and direction of the gradient.</strong> To analyze training, ask which way the target pushes or pulls and how hard, rather than treating a perfect fit as the goal.</blockquote>

<details class="derivation">
<summary>What are the MSE targets in Flow-GRPO and DiffusionNFT?</summary>
<p><strong>Flow-GRPO.</strong> How does increasing the probability of a sampled action become velocity regression? Before the update, the single-step <a href="https://arxiv.org/abs/1707.06347">PPO</a> gradient equals the gradient of this signed MSE:</p>
<div class="math">
\[
\left.\nabla_\theta\ell^{\rm PPO}_{i,k}\right|_{\theta_{\rm old}}
=\left.\nabla_\theta\!\left[
 A_iw_k\left\|v_\theta(s_{i,k})-
 \underbrace{\left(v_{\rm old}(s_{i,k})+
 \frac{a_{i,k}-\mu_{\rm old}(s_{i,k})}{\delta_k b_{t_k}}\right)}_{\text{target}}\right\|^2\right]\right|_{\theta_{\rm old}}.
\]
</div>
<p>Start from the old prediction and convert the sampled action’s deviation from its mean back into velocity units. That gives the target. The sign of <span class="math">\(A_i\)</span> determines whether to pull or push, and the <a href="#eq-en-reverse-mse">timestep weight</a> <span class="math">\(w_k=\delta_k b_{t_k}^2/(2\sigma_{t_k}^2)\)</span> determines how much that step counts.</p>
<p><strong>DiffusionNFT.</strong> Combining its two branches also gives an MSE. This time reward enters the target directly:</p>
<div class="math">
\[
\ell_{\rm NFT}=\beta^2\left\|v_\theta-
\underbrace{\left(v_{\rm old}+\frac{2r-1}{\beta}(u-v_{\rm old})\right)}_{\text{target}}\right\|^2+C.
\]
</div>
<p>Here <span class="math">\(u=x_0-\epsilon\)</span> is the pretraining target, <span class="math">\(r\)</span> is the goodness score derived from reward, and <span class="math">\(C\)</span> is independent of model parameters. We derive this in <a href="#en-nft-objective-equivalence">Forward RL</a>.</p>
</details>

<h3 id="en-detail-1">1.1 From state-level forces to a shared gradient: three magnitudes and two ratios</h3>

<p>There are three stages: <strong>output force → per-state parameter gradient → gradient aggregated across states</strong>. Fix the model and the training states <span class="math">\(s_i\)</span>, including prompt, latent and timestep. Let <span class="math">\(J_i\)</span> be the output Jacobian with respect to parameters, <span class="math">\(f_i\)</span> the output force and <span class="math">\(g_i\)</span> the parameter gradient:</p>

<div class="math" data-equation="chain">
\[
\begin{aligned}
J_i &= \frac{\partial v_\theta(s_i)}{\partial\theta},\\
f_i\;&\longrightarrow\;g_i=J_i^\top f_i
\;\longrightarrow\;\bar g=\frac{1}{N}\sum_{i=1}^{N}g_i.
\end{aligned}
\]
</div>

<p>N is the sample count. At the same parameters and on the same states, gradients <span class="math">\(g\)</span> <strong>add as vectors. We can also decompose a force into components to see which ones cancel and which survive aggregation</strong>.</p>

<p>A large output force can produce a small parameter gradient after passing through the Jacobian. And we cannot simply add gradient norms across samples: different directions can cancel (<a href="#en-force-overview">Figure 1, top</a>).</p>

<p>These three magnitudes give us two ratios. Per-state response divides a state’s gradient norm by its output-force norm: how sensitive are the parameters to this particular force? Aggregation retention measures how much of the gradient from a given source survives vector averaging across states.</p>

<figure id="en-force-overview" class="figure-compact" data-figure="force_overview"><img src="/assets/blog/diffusion-rl/force_overview.png" alt="Mapping forces, aggregating gradients and changing relative scale" loading="lazy" width="2400" height="864"><figcaption>Figure 1. Mapping, aggregation and relative scale. Top: output forces pass through the Jacobian before aggregation. Bottom: scaling everything together preserves direction; changing relative weights changes it. Here <span class="math">\(s=g_1+g_2\)</span>. Relative scale decides which component the resultant represents.</figcaption></figure>

<h3 id="en-detail-2">1.2 Relative scale matters more because the optimizer cannot wash it out</h3>

<p><strong>Optimizers and gradient clipping see the aggregate gradient.</strong> Multiplying every component by the same positive number preserves its direction. Scaling just one generally changes it (<a href="#en-force-overview">Figure 1, bottom</a>). Modern optimizers such as <a href="https://arxiv.org/abs/1711.05101">AdamW</a> and <a href="https://kellerjordan.github.io/posts/muon/">Muon</a> are largely insensitive to overall scale. Multiplying all component losses by the same positive constant may have little effect, but changing their relative scales before aggregation can change the direction of the update and profoundly affect training.</p>

<details class="derivation">
<summary>Why Adam and AdamW are nearly invariant to overall scale</summary>

<p>Let <span class="math">\(h_n\)</span> be the aggregate loss gradient at update n. <a href="https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html">AdamW</a> uses moving averages of its first and second moments. All products and squares below are elementwise:</p>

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

<p>Here <span class="math">\(\widehat m_n=m_n/(1-\beta_1^n)\)</span> and <span class="math">\(\widehat q_n=q_n/(1-\beta_2^n)\)</span> correct initialization bias; <span class="math">\(\eta_n\)</span> is the learning rate and <span class="math">\(\lambda_w\)</span> is decoupled weight decay. Scaling the entire gradient history by a positive c scales the first moment by c and the second by c². The factor <span class="math">\(c/\sqrt{c^2}\)</span> cancels. But <span class="math">\(h_n\)</span> is already an aggregate: AdamW cannot see how much each component contributed.</p>

<p>Starting from zero moments, the recursions give <span class="math">\(m'_n=c m_n\)</span> and <span class="math">\(q'_n=c^2q_n\)</span>. Bias correction preserves these relations, so the update ratio becomes <span class="math">\(\widehat m'_n/(\sqrt{\widehat q'_n}+\epsilon)=\widehat m_n/(\sqrt{\widehat q_n}+\epsilon/c)\)</span>. Cancellation is exact without ε and approximate with it.</p>

<p>Muon approximately orthogonalizes matrix updates, giving it a similar insensitivity to overall scale.</p>

</details>

<p>So <strong>different forces in the loss often have different effects on the aggregate gradient</strong>. Many strong, unrelated directions can dilute a useful one.</p>

<blockquote><strong>Insight: Not every force helps reward. A useful direction has to survive aggregation and, ideally, dominate the gradient.</strong> Decompose the forces and add the vectors back up. How does the update push or pull each action? How do those forces map to parameters? Which components cancel, and which set the direction? This is our starting point for reverse RL, forward RL, mixed forward–reverse RL, and ReFL.</blockquote>

<h2 id="en-reverse" data-section-key="reverse">2. Reverse RL: why does training fewer actions systematically improve learning?</h2>

<h3 id="en-detail-3">2.1 Preliminary: Reverse-Process RL</h3>

<p><a href="https://arxiv.org/abs/2305.13301">DDPO</a> treats each denoising step as a decision and uses terminal reward to update the policy along the trajectory. <a href="https://arxiv.org/abs/2305.16381">DPOK</a> adds a KL constraint to policy gradients. Later, <a href="https://arxiv.org/abs/2505.05470">Flow-GRPO</a> and <a href="https://arxiv.org/abs/2505.07818">DanceGRPO</a> brought group-relative rewards to generation, including video in the latter case. We use Flow-GRPO as our example.</p>

<p><strong>From deterministic denoising to actions with a probability density.</strong> We use t=1 for noise and t=0 for data. Denoising runs from 1 to 0. To keep our convention of pulling toward a generation target, <span class="math">\(v_\theta\)</span> points in the direction of generation, opposite to the velocity defined along noising time in <a href="https://arxiv.org/html/2505.05470v1#S4.SS2">Flow-GRPO</a>. Let r=1−t be increasing generation time. Flow-GRPO adds stochastic exploration to the deterministic ODE and corrects the drift:</p>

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

<p>Here c is the prompt, <span class="math">\(W_r\)</span> a Wiener process, and <span class="math">\(\sigma_t\)</span> controls exploration. With an exact velocity field, this continuous-time SDE has the same marginals as the ODE. The kth transition has noise time <span class="math">\(t_k\)</span> and step size <span class="math">\(\delta_k=t_k-t_{k+1}>0\)</span>. After Euler–Maruyama discretization, the action at state <span class="math">\(s_{i,k}=(c,t_k,x_{i,k})\)</span>, namely <span class="math">\(a_{i,k}=x_{i,k+1}\)</span>, has a Gaussian density:</p>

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

<p>Consider only stochastic transitions with <span class="math">\(0&lt;t_k&lt;1\)</span> and <span class="math">\(\sigma_t>0\)</span>. We cannot plug deterministic endpoints into this density. Holding the sampled state and action fixed, the log density for a D-dimensional action is:</p>

<div class="math" data-equation="reverse-density">
\[
\log\pi_\theta(a_{i,k}\mid s_{i,k})
=-\frac{D}{2}\log(2\pi\sigma_{t_k}^2\delta_k)
-\frac{\|a_{i,k}-\mu_\theta(s_{i,k})\|^2}{2\sigma_{t_k}^2\delta_k}.
\]
</div>

<p><strong>How does terminal reward train each action?</strong> Sample G trajectories per prompt. <a href="https://arxiv.org/abs/2402.03300">Center and standardize the terminal rewards within the group</a> to obtain a fixed advantage <span class="math">\(A_i\)</span>. The new-to-old density ratio gives the clipped <a href="https://arxiv.org/abs/1707.06347">PPO</a> loss. G is the group size, k indexes timesteps, and m counts training steps along the trajectory. We omit reference regularization for now:</p>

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

**The MSE form reveals the force from each action.** At current=old, before clipping activates, negative advantage times log density has the same gradient as the PPO loss. Substitute the Gaussian mean and define a fixed velocity target to get this local MSE gradient:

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

<p>Positive advantage pulls toward the velocity target implied by the sampled action; negative advantage pushes away. <strong>The scale depends on <span class="math">\(w_k\)</span> as well as advantage.</strong></p>

<h3 id="en-detail-4">2.2 Which actions actually control the update?</h3>

<p>The MSE gives us a clue. Even with the same <span class="math">\(A_i\)</span> along a trajectory, each timestep has its own <span class="math">\(w_k\)</span>, target residual and Jacobian. The <a href="#eq-en-chain">gradient mapping and aggregation equation</a> tells us that the resultant depends on these vectors. Let’s measure whose direction survives.</p>

<p>For each training position we measured the gradient norm and its cosine with the aggregate gradient. In a microbatch probe, the last position had a mean cosine of 0.948. The first was near zero. The late steps essentially set the direction (<a href="#en-reverse-gradients">Figure 2</a>).</p>

<figure id="en-reverse-gradients" class="figure-compact" data-figure="reverse_gradients"><img src="/assets/blog/diffusion-rl/reverse_gradients_compact.png" alt="Gradient norm and cosine alignment by denoising position" loading="lazy" width="2400" height="810"><figcaption>Figure 2. Gradient norm by position and alignment with the aggregate. Thin lines show 43 probes; thick lines show means. Each probe uses the first microbatch and measures cosine against that microbatch’s aggregate. Positions 0 to 8 run from high to low noise.</figcaption></figure>

<p>Even adjacent positions had a mean cosine of just 0.003, suggesting little alignment on average. More importantly, we trained the early directions too, yet the aggregate barely followed them.</p>

<blockquote><strong>Observation: Coverage is not contribution.</strong> Training an action does not guarantee it a say in the update. In this probe the late gradients dominated despite training the early actions as well.</blockquote>

<p><strong>The denominator gives low-noise actions more weight.</strong> Flow-GRPO uses <span class="math">\(\sigma_t=\alpha\sqrt{t/(1-t)}\)</span> with a fixed exploration coefficient α. Substitute this into the <a href="#eq-en-reverse-mse" data-equation-ref="reverse-mse">MSE weight</a>:</p>

<div class="math" data-equation="reverse-weight">
\[
w_k=\frac{\delta_k(1+\alpha^2/2)^2}{2\alpha^2}\frac{1-t_k}{t_k}.
\]
</div>

<p>At the old policy, for equal step sizes and advantages, the typical distance from the prediction to the sampled target scales with <span class="math">\(\sigma_t\)</span>, but <span class="math">\(w_k\propto1/\sigma_t^2\)</span>. So the typical output force, weight times distance, scales with <span class="math">\(1/\sigma_t\)</span>. Smaller t means a larger force. The strong tilt toward late, low-noise actions in our probe shows why this implicit weighting matters.</p>

<h3 id="en-detail-5">2.3 Denoising is a special Markov decision process</h3>

When an image is almost finished, the next action may barely affect its quality. Yet that action still receives the entire trajectory’s advantage.

<p><strong>We may be rewarding an action for the state it inherited rather than for what it contributed. Let’s make that intuition precise by looking at the error in group-based advantage.</strong></p>

<p><strong>Group-based advantage tells us how well a state–action pair did, but we train the action, not the state it inherited.</strong> In a denoising MDP with only terminal reward, denote trajectory i’s state and action at step k by <span class="math">\(s_{i,k}\)</span> and <span class="math">\(a_{i,k}\)</span>, and its final reward by <span class="math">\(R_i\)</span>. Recall the standard value functions <span class="math">\(V(s)\)</span> and <span class="math">\(Q(s,a)\)</span>. <span class="math">\(Q_k(s,a)\)</span> is expected reward after taking the action and continuing under the rollout policy. <span class="math">\(V_k(s)\)</span> averages this over actions from the same state under that policy. The action’s own advantage and the signal from its prompt group are:</p>

<div class="math" data-equation="local-advantage">
\[
\begin{aligned}
A^{\rm local}_{i,k}&=Q_k(s_{i,k},a_{i,k})-V_k(s_{i,k}),\\
A^{\rm group}_i&=R_i-b_G(c).
\end{aligned}
\]
</div>

<p>Here <span class="math">\(c\)</span> is the prompt and <span class="math">\(b_G(c)\)</span> the group’s mean terminal reward. We want <span class="math">\(A^{\rm local}\)</span>, the true advantage of this action. Flow-GRPO uses <span class="math">\(A^{\rm group}\)</span> instead. Before division by the group standard deviation, their difference decomposes exactly as:</p>

<div class="math" data-equation="credit">
\[
\begin{aligned}
A^{\rm group}_i-A^{\rm local}_{i,k}
&=\underbrace{V_k(s_{i,k})-b_G(c)}_{\text{State-baseline mismatch}}\\
&\quad+\underbrace{R_i-Q_k(s_{i,k},a_{i,k})}_{\text{Monte Carlo noise}}.
\end{aligned}
\]
</div>

<p>Fix the G states for a single prompt, <span class="math">\(\mathcal S_k=(s_{1,k},\ldots,s_{G,k})\)</span>, and average over actions and continuations under the same rollout policy. The noise term has mean zero and the expected baseline is <span class="math">\(\overline V_k=G^{-1}\sum_j V_k(s_{j,k})\)</span>:</p>

<div class="math" data-equation="credit-expectation">
\[
\begin{aligned}
\mathbb E[A^{\rm group}_i-A^{\rm local}_{i,k}\mid\mathcal S_k,c]
&=\underbrace{V_k(s_{i,k})-\overline V_k}_{\text{State-value mismatch}}+\underbrace{0}_{\text{Mean Monte Carlo noise}}\\
&=\frac1G\sum_{j=1}^G\bigl[V_k(s_{i,k})-V_k(s_{j,k})\bigr].
\end{aligned}
\]
</div>

What remains is the difference between this state’s value and the group mean. Its group average is zero, but its mean square equals the variance of state values:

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

<p><strong>The more value already differs across trajectories, the worse a single group baseline fits the individual states.</strong></p>

<p><strong>Experiment: Fix the state. How much can the action still change?</strong> At a chosen step we keep P prefixes for one prompt, each fixing a state. We branch each M times with SDE sampling and score the results. Branches from one prefix form a group. We sample different actions only at step 1 or step 8, using the ODE elsewhere. Write terminal reward as <span class="math">\(R_{p,j}^{(k)}\)</span>.</p>

- **Within prefixes:** Average the reward standard deviations of the prefixes. How much can still change from a fixed state?
- **Between prefixes:** Take the standard deviation of the prefix means. How much do the states already differ in value?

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

<p>The within/between standard deviations were <strong>0.4543 / 0.3651</strong> early and <strong>0.1709 / 0.5179</strong> late. Their ordering flipped (<a href="#en-prefix-spread">Figure 3A</a>).</p>

<figure id="en-prefix-spread" class="figure-compact figure-small" data-figure="prefix_spread"><img src="/assets/blog/diffusion-rl/prefix_spread_branch.png" alt="Figure 3A: From step 1 to step 8, rewards vary less within a prefix and more across prefixes." loading="lazy" width="1860" height="915"><figcaption>Figure 3A. Fix each prefix and resample the rest of the trajectory. Teal: mean of the within-prefix reward standard deviations. Red: standard deviation of the prefix means.</figcaption></figure>

<p>Each prefix mean estimates V under the probe policy, so the squared between-prefix standard deviation estimates <a href="#eq-en-credit-variance">state-value variance</a>. <strong>Later in denoising, states differ more in value, so replacing their individual values with a group mean costs more. We optimize actions, but the later we go, the more the credit assigned to a state–action pair reflects the state itself. That makes group-based credit assignment worse at low noise.</strong></p>

<blockquote>
<p><strong>Discussion: How does this compare with LLMs?</strong> Language models also make pivotal and inconsequential decisions. But a token’s position alone rarely tells us which it is. Diffusion gives us an extra clue: noise time t tells us how far the sample has formed, helping us find positions where actions are more likely to deserve credit.</p>
</blockquote>

<details class="derivation">
<summary>Figures 3B and 3C: Can sharing initial noise or training a critic reduce baseline error?</summary>
<blockquote>
<p>Unlike in LLM RL, initial noise can give trajectories different values before the first action. We find this especially pronounced in video. By the <a href="#eq-en-credit-variance">state-value variance identity</a>, this increases advantage estimation error and weakens credit assignment. <strong>One solution is to share initial noise within each prompt group.</strong> At logged step 240, evaluation scores were <strong>0.656</strong> with shared noise versus <strong>0.527</strong> with independent noise (<a href="#en-shared-noise">Figure 3B</a>). It helps to control where we start before comparing what actions contribute.</p>
</blockquote>
<figure id="en-shared-noise" class="figure-compact figure-small" data-figure="shared_initial_noise"><img src="/assets/blog/diffusion-rl/shared_initial_noise_compact.png" alt="Figure 3B: GenEval scores with shared versus independent initial noise." loading="lazy" width="1860" height="870"><figcaption>Figure 3B. Shared versus independent initial noise within each prompt group, training all timesteps.</figcaption></figure>
<p><strong>What if we replace the group baseline with a state baseline?</strong> We kept the clipped PPO objective but used a critic to predict each state’s value, estimating advantage from <span class="math">\(R_i-\widehat V_k(s_{i,k})\)</span>. In this earlier experiment both training and evaluation rewards rose faster at first. At logged step 240, the evaluation score improved from <strong>0.527</strong> to <strong>0.664</strong> (<a href="#en-critic-advantage">Figure 3C</a>). Training a critic adds overhead that limits scalability. Here it illustrates the group baseline mismatch and its relationship to noise time.</p>
<figure id="en-critic-advantage" class="figure-compact" data-figure="critic_advantage"><img src="/assets/blog/diffusion-rl/critic_advantage.png" alt="Group baseline versus learned critic curves" loading="lazy" width="2400" height="900"><figcaption>Figure 3C. Group advantage versus PPO-style critic advantage. Both use SD3.5-M, <a href="https://arxiv.org/abs/2310.11513">GenEval</a>, K=24, a 10-step SDE rollout, LR=3e-4, no external CFG and KL=0. The critic version disables initial-noise selection and uses centering and standardization, five warmup rounds, a 15-round ramp and ranking loss. Left: train. Right: evaluation. Unsmoothed curves end at their last logged step.</figcaption></figure>

<p>Can we measure how much each step helped without training a critic? For example, <a href="https://arxiv.org/abs/2601.20218">DenseGRPO</a> completes intermediate states with an ODE to estimate incremental reward. <a href="https://arxiv.org/abs/2508.04324">TempFlow-GRPO</a> and <a href="https://arxiv.org/abs/2512.08153">TreeGRPO</a> branch trajectories from a common prefix and use differences in outcomes to credit intermediate decisions.</p>
</details>

<p>Now connect this to the previous section. <strong>The actions that dominate the update may be the ones with worse credit assignment, not those that can change reward most.</strong> If late signals inherit more of the state’s quality and the loss amplifies them, the aggregate can favor less informative directions. A high-noise training window could save backward passes and give more influence to actions with clearer credit.</p>

<blockquote id="en-noise-time-clue"><strong>Insight: Group-based reverse RL has a serious credit assignment problem.</strong> Prompt-group advantage mixes the quality of the inherited state with the action’s contribution. Late in denoising the former grows as the latter shrinks, yet Flow-GRPO’s low-noise weighting can let these actions dominate. Noise time gives us a way out: training at high noise may both save compute and give actions with more leverage over reward a larger say in the aggregate.</blockquote>

<h3 id="en-detail-6">2.4 The benefits extend beyond the timesteps we train!</h3>

<p>Here is a trick: use <a href="https://arxiv.org/abs/2106.09685">LoRA</a> to separate the timesteps we train from the ones our training affects. <em>We train LoRA at just one step</em>, but the parameters are shared. <em>At inference we can switch LoRA on or off at each step to control where the learned change takes effect.</em> We train either step 1 alone (very high noise) or step 8 alone (very low noise), then compare these gates for each model (<a href="#en-gate-transfer">Figure 4</a>):</p>

<ul><li><strong>All off</strong>: the untrained baseline.</li><li><strong>Only the seven untrained steps</strong>: steps 2–8 if we trained step 1, or steps 1–7 if we trained step 8.</li><li><strong>Only step 1 or only step 8</strong>: what if a trained step can affect only itself?</li><li><strong>All on</strong>: measure the combined effect across all timesteps.</li></ul>

<figure id="en-gate-transfer" class="figure-compact" data-figure="gate_transfer"><img src="/assets/blog/diffusion-rl/gate_matrix_ocr_updated.png" alt="OCR transfer under LoRA gating after training step 1 or 8" loading="lazy" width="4800" height="1860"><figcaption>Figure 4. LoRA gates after 120 rollouts. Left: train step 1, leaving steps 2–8 untrained. Right: train step 8, leaving steps 1–7 untrained. The vertical axis shows OCR gains over all off. Both all-off baselines were 0.064.</figcaption></figure>

<p>A few observations stand out:</p>

<ul><li>When we trained only step 1:<ul><li>Turning off LoRA at step 1 and enabling it at steps 2–8 still gave a large gain, nearly matching all on.</li><li>Enabling LoRA only at step 1 improved the score, but by much less.</li></ul>

</li><li>When we trained only step 8:<ul><li>Enabling LoRA only at step 8 or only at step 1 changed OCR by +0.074 and −0.006 respectively, relative to all off.</li><li>Turning off step 8 and enabling steps 1–7 gave a clear gain. But it was much smaller than training step 1 and enabling steps 2–8.</li></ul>

</li><li>In both experiments, enabling LoRA everywhere worked best.</li></ul>

<p>What does this tell us?</p>

<ul><li>Let each trained step affect only itself. Both gains were small, but step 1 gained much more than step 8. Training step 8 helped less even at its own position.</li><li>Now let each trained step affect only the other seven positions. Step 1 nearly matched its all-on result. Step 8 still helped, but much less. Both transferred to untrained positions; training step 1 transferred more in this comparison.</li></ul>

> **Insight: Choosing a training timestep selects the source of the gradient, not the only place the benefit can appear.** Shared parameters let a useful action signal improve other timesteps.

<h3 id="en-detail-7">2.5 Flow-GRPO-Fast: improving efficiency through better credit assignment</h3>

<p>Here is the tension: low-noise actions can inherit the reward already in the state yet dominate the update. <strong><a href="https://github.com/yifan123/flow_grpo#flow-grpo-fast">Flow-GRPO-Fast</a> randomly selects a few training positions from a fixed high-noise region, giving actions with clearer credit a larger share of the aggregate gradient.</strong></p>

<p>For N transitions, fix a high-noise region <span class="math">\(\mathcal H_\tau=\{k:\tau\leq t_k&lt;1\}\)</span> with threshold τ&gt;0. Only consider positions with a well-defined stochastic transition density. Draw m positions uniformly without replacement; they need not be consecutive. Explore stochastically there and generate deterministically elsewhere. Keep the group advantage and PPO ratio, but train only at the selected positions:</p>

<div class="math" data-equation="fast-window">
\[
\begin{aligned}
\mathcal W&\sim\mathrm{Unif}\{U\subseteq\mathcal H_\tau:\ |U|=m\},\\
L_{\rm Fast}&=-\frac{1}{Gm}\sum_{i=1}^{G}\sum_{k\in\mathcal W}
\min\!\left(\rho_{i,k}A_i,\operatorname{clip}(\rho_{i,k},1-\varepsilon,1+\varepsilon)A_i\right).
\end{aligned}
\]
</div>

**Pseudocode: high-noise training in Flow-GRPO-Fast**

```text
Inputs: rollout sampler, noise threshold τ, number of positions m, group size G
Each round:
  Freeze the old policy and fix the high-noise candidate set
  Draw m positions uniformly without replacement; they need not be adjacent
  Generate G complete trajectories per prompt under the old policy
    Explore at selected positions; use deterministic transitions elsewhere
  Score endpoints and compute each trajectory’s group advantage
  Cache state, action and old log probability only for selected transitions
  Take a microbatch of these transitions and compute the current/old PPO ratio
  Backpropagate the clipped PPO loss and update on the accumulation schedule
```

<blockquote id="en-video-window">
<p><strong>Discussion: Video generation makes credit assignment harder and Flow-GRPO-Fast especially sensitive to timestep selection.</strong> When useful action credit concentrates at very high noise, updates elsewhere may barely improve reward. Even if we train fewer steps, the wrong window can leave reward nearly flat. Timestep selection is a hyperparameter we need to tune. In our experience, the 0.95–1 range works best for video.</p>
</blockquote>

<details class="derivation">
<summary>Timestep selection is hard weighting. Can we keep every timestep and weight them softly?</summary>
<p><strong>Hard selection and soft weighting both decide which actions influence the aggregate.</strong> Hard selection sets weights outside the window to zero. We can skip those training forward and backward passes, reducing training samples per trajectory from N to m. The LoRA experiment in §2.4 shows why this can work: changes learned at high noise can help at low noise without training every step.</p>
<p>For soft weighting, multiply the clipped PPO loss by a fixed timestep weight, leaving the transition density and ratio unchanged. We compare three denominator choices at the old policy. They need not give identical PPO objectives throughout training.</p>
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
<p><strong>We can also adjust the weights within the chosen window.</strong> Recall the sampling equation. <span class="math">\(\sigma_{t_k}\)</span> controls exploration, <span class="math">\(\delta_k\)</span> is the step size and <span class="math">\(\xi_{i,k}\)</span> is standard Gaussian noise. The sampled action’s deviation from the mean <span class="math">\(\mu_{\rm old}\)</span> is <span class="math">\(\sigma_{t_k}\sqrt{\delta_k}\,\xi_{i,k}\)</span>.</p>
<p>Differentiating the MSE gives this residual. Converting the transition mean back to velocity contributes <span class="math">\(\delta_k b_{t_k}\)</span>. Including advantage <span class="math">\(A_i\)</span> and the chosen denominator gives the output force at current=old:</p>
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
<p>The velocity coefficient <span class="math">\(b_t\)</span> in the SDE is constant under this schedule. At a fixed step size, <span class="math">\(\sigma_{t_k}\)</span> increases with noise time t, so:</p>
<ul><li><strong>Remove the denominator: force grows with <span class="math">\(\sigma_{t_k}\)</span>, emphasizing high noise.</strong></li><li><strong>Divide by one power of the standard deviation: timesteps get equal weight on this scale.</strong></li><li><strong>Keep the variance denominator: force grows with <span class="math">\(1/\sigma_{t_k}\)</span>, emphasizing low noise.</strong></li></ul>
</details>

<figure id="en-reverse-learning" class="figure-compact" data-figure="reverse_learning"><img src="/assets/blog/diffusion-rl/reverse_learning_compact.png" alt="Denominator weighting and early-step Flow-GRPO-Fast" loading="lazy" width="2400" height="930"><figcaption>Figure 5. Left: training all timesteps without the variance denominator improves reward earlier. Right: an early three-step Flow-GRPO-Fast window versus naive Flow-GRPO. The axes show logged step and GenEval score.</figcaption></figure>

<blockquote><strong>Insight: Give actions that causally affect reward more influence over the aggregate gradient.</strong> Flow-GRPO-Fast concentrates these signals by training only high-noise actions, systematically improving credit assignment (<a href="#en-reverse-learning">Figure 5</a>). Shared parameters carry the gains to untrained states, improving the low-noise velocity field too.</blockquote>

<details class="derivation">
<summary>Should we train only high-noise steps for every reward model?</summary>
<p>Noise time provides a <a href="#en-noise-time-clue">structural clue, §2.3</a> that helps with credit assignment without solving it outright. The reward model matters too. We optimize <span class="math">\(R(x_0)\)</span>, but timestep t tells us about <span class="math">\(x_0\)</span>. What does <span class="math">\(R(x_0)\)</span> pick up on in <span class="math">\(x_0\)</span>? In our experience, high-noise steps largely determine the broad location of <span class="math">\(x_0\)</span> in Euclidean space. Reward models usually respond strongly to that, so Flow-GRPO-Fast can raise reward quickly up to a point. Some models also respond to fine changes in the location of <span class="math">\(x_0\)</span>. Including some medium- and low-noise actions can then raise the ceiling.</p>
</details>

<details class="derivation">
<summary>Why train high-noise actions in Flow-GRPO but low-noise actions in ReFL?</summary>
<p>It comes down to credit assignment. Flow-GRPO sees a single score for the final image and has to infer which action helped. High-noise actions have an advantage here. <a href="https://arxiv.org/abs/2304.05977">ReFL</a> can instead feed the clean image predicted at the current step directly into a differentiable reward model. Following the gradient is almost like getting to peek at a reward-improving direction.</p>
<p>Why wait for low noise? At high noise a one-step prediction may not yet look like a plausible image. Its reward gradient may tell us little. Waiting until the image takes shape gives the reward model a more familiar input. For example, the video experiments in <a href="https://arxiv.org/abs/2505.23380">UniRL</a> backpropagate through only the last of 25 steps.</p>
<p>In principle, one could backpropagate from the final image all the way to high noise, but gradients can explode along that chain. Our earlier insight also applies in reverse: training only late steps can help early ones.</p>
</details>

<h2 id="en-forward" data-section-key="forward">3. Understanding forward-process RL</h2>

<p>If reverse RL is the “RL school,” forward RL is the “diffusion school”: it stays closer to how diffusion models learn. We will use <a href="https://arxiv.org/abs/2509.16117">DiffusionNFT</a> to see how it learns and why it can fail. First we reduce its seemingly complex objective to a simple idea. Then we ask what its dual branches, reward centering and EMA each address. Finally we look at how <a href="https://arxiv.org/abs/2610.12572">DiffusionART</a> tackles these limitations.</p>

<p>This way of thinking about forward RL, scoring endpoints, re-noising them and guiding regression with reward, also applies to <a href="https://arxiv.org/abs/2605.26013">AdvantageFlow</a>, <a href="https://arxiv.org/abs/2606.30376">FlowAWR</a>, <a href="https://arxiv.org/abs/2609.33444">DiffusionRFT</a> and <a href="https://arxiv.org/abs/2605.10759">RAM</a>.</p>

<h3 id="en-detail-8">3.1 Endpoint regression: one natural idea and three puzzling choices</h3>

<p><strong>The basic idea: fit a reward-tilted distribution.</strong> Freeze the old denoising policy and call its endpoint distribution <span class="math">\(p_{\rm old}(x_0\mid c)\)</span>. Suppose we have a reward weight <span class="math">\(R(x_0,c)\geq 0\)</span> for each endpoint with positive mean <span class="math">\(\bar R_c=\mathbb E_{p_{\rm old}}[R\mid c]>0\)</span>. We want to learn:</p>

<div class="math" data-equation="forward-tilt" data-paper-equation="14">
\[
p_+(x_0\mid c)=\frac{R(x_0,c)}{\bar R_c}\,p_{\rm old}(x_0\mid c).
\]
</div>

<p>This distribution makes better endpoints more likely. If we could sample from <span class="math">\(p_+\)</span>, we could treat the samples as a new training set. Just as in flow matching pretraining, draw <span class="math">\(x_0\sim p_+\)</span>, time <span class="math">\(t\)</span> and independent noise <span class="math">\(\epsilon\sim\mathcal N(0,I)\)</span>. Add noise along a straight line to construct state <span class="math">\(s=(x_t,t,c)\)</span> and regress on the sample velocity <span class="math">\(u\)</span>:</p>

<div class="math" data-equation="forward-path">
\[
x_t=(1-t)x_0+t\epsilon,\qquad u=x_0-\epsilon.
\]
</div>

<p>Call the joint distribution of these variables <span class="math">\(Q_+\)</span>. With our generation-direction convention, the ideal velocity field and regression objective are:</p>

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

<p>Regressing on sample targets fits the ideal field without computing it explicitly. Ideally, once fitted, integrating it exactly from noise generates samples from <span class="math">\(p_+\)</span>.</p>

<p><strong>But all we have are images from the old model. What can we do? Use importance sampling.</strong> Write the loss for one regression as <span class="math">\(\ell_\theta=\tfrac12\|v_\theta(s)-u\|^2\)</span>. Re-noising endpoints from the old model in the same way gives <span class="math">\(Q_{\rm old}\)</span>. Let <span class="math">\(\bar R_c=\mathbb E_{Q_{\rm old}}[R\mid c]\)</span> be mean reward for a prompt, and <span class="math">\(q(s)=\mathbb E_{Q_{\rm old}}[R\mid s]\)</span> the conditional mean reward among endpoints that can be noised to the same state. Here is the same identity under the two conditions:</p>

<div class="paper-equation-pair" id="en-forward-conditional-weight">
<div><p><strong>Fix the prompt</strong> <span class="math">\(c\)</span></p>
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
<p>Here we use the definition of reward tilting:</p>
<div class="math">\[p_+(x_0\mid c)=\frac{R(x_0,c)}{\bar R_c}p_{\rm old}(x_0\mid c).\]</div>
</div>
<div><p><strong>Fix the state</strong> <span class="math">\(s=(x_t,t,c)\)</span></p>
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
<p>Here we condition the tilted joint distribution on the same <span class="math">\(s\)</span>:</p>
<div class="math">\[\begin{aligned}
Q_+(x_0\mid s)&=\frac{R(x_0,c)\,Q_{\rm old}(x_0\mid s)}{\mathbb E_{Q_{\rm old}(\cdot\mid s)}[R]}\\
&=\frac{R(x_0,c)}{q(s)}Q_{\rm old}(x_0\mid s).
\end{aligned}\]</div>
</div></div>

<p>Fixing <span class="math">\(s\)</span> restricts us to endpoints that could reach it under straight-line noising. Their mean reward is <span class="math">\(q(s)\)</span>, not the prompt average <span class="math">\(\bar R_c\)</span>. By our <a href="#eq-en-forward-regression-goal">regression objective</a>, the field we fit at that state is <span class="math">\(v_{\rm fwd}^+(s)\)</span>.</p>
<p>Training now looks simple. Generate endpoints with the old model, score them, add fresh noise and weight the MSE by <span class="math">\(R\)</span>. This gives exactly <strong><span class="math">\(q(s)\)</span> times</strong> the regression force we wanted:</p>

<div class="math" data-equation="forward-state-weight" data-paper-equation="17">
\[
\mathbb E_{Q_{\rm old}(\cdot\mid s)}[R\ell_\theta]
=q(s)\,\mathbb E_{Q_+(\cdot\mid s)}[\ell_\theta].
\]
</div>

<p><strong>What does DiffusionNFT actually optimize?</strong> It makes three changes to this basic reward-weighted MSE:</p>
<ol>
<li>Instead of raw reward, map rewards within each prompt group to a goodness score <span class="math">\(r\in[0,1]\)</span> centered at 0.5.</li>
<li>Introduce a complementary negative distribution and a negative branch in the loss. Ideally the branches push the model in the same direction.</li>
<li>Maintain a lagged old policy. Use it to generate the endpoint <span class="math">\(x_0\)</span> for re-noising, then regress a linear combination of <span class="math">\(v_\theta\)</span> and <span class="math">\(v_{\rm old}\)</span> on <span class="math">\(u\)</span> rather than using <span class="math">\(v_\theta\)</span> alone.</li>
</ol>
<p>Replace <span class="math">\(R\)</span> by <span class="math">\(r\)</span>, so <span class="math">\(q(s)=\mathbb E_{Q_{\rm old}}[r\mid s]\)</span>. Writing <span class="math">\(\bar r_c=\mathbb E_{p_{\rm old}}[r\mid c]\in(0,1)\)</span>, the two endpoint distributions are:</p>
<div class="math">\[
p_+=\frac{r\,p_{\rm old}}{\bar r_c},\qquad
p_-=\frac{(1-r)\,p_{\rm old}}{1-\bar r_c}.
\]</div>
<p>The NFT loss is then:</p>

<div class="math" data-equation="nft-objective" data-paper-equation="18">
\[
\begin{aligned}
v_+&=v_{\rm old}+\beta(v_\theta-v_{\rm old}),\\
v_-&=v_{\rm old}-\beta(v_\theta-v_{\rm old}),\\
\ell_{\rm NFT}&=r\|v_+-u\|^2+(1-r)\|v_--u\|^2.
\end{aligned}
\]
</div>

<p>Both branches use the same endpoint and re-noised state. Gradients flow only through <span class="math">\(v_\theta\)</span>. NFT uses an exponential moving average (EMA) to keep the old policy a little behind. Compared with plain endpoint regression, why make these three choices?</p>
<ol id="en-nft-questions">
<li id="en-nft-question-goodness">Why center goodness at 0.5?</li>
<li id="en-nft-question-negative">If fitting <span class="math">\(p_+\)</span> already makes good images more likely, why introduce a negative branch?</li>
<li>Why must the old policy lag? Is it the <span class="math">\(x_0\)</span> it generates, the reference it supplies in the loss, or both?</li>
</ol>

<blockquote class="observation"><strong>Observation: Three small changes can each derail training.</strong> Shift the goodness center (<a href="#en-nft-center-figure">Figure 6A</a>), drop either branch (<a href="#en-nft-center-figure">Figure 6B</a>), or change the old anchor in the loss (<a href="#en-nft-center-figure">Figure 6C</a>), and a steadily improving reward can collapse.</blockquote>

<figure class="figure-compact insight-plot figure-wide" id="en-nft-center-figure" data-figure="insight-fig4" data-paper-figure="4"><img src="/assets/blog/diffusion-rl/insight-1215-fig4.png" width="2340" height="640" alt="Goodness centering, branch and old-anchor ablations" loading="lazy"><figcaption>Figure 6. A: Held-out OCR rises at 0.50 but collapses at 0.45 or 0.55. B: Neither branch learns alone; training both improves train GenEval. C: Train GenEval collapses if we sample with EMA but remove the old anchor, or use fully on-policy NFT.</figcaption></figure>

<h3 id="en-nft-demystifying">3.2 Understanding the three design choices</h3>

<p><strong>A hidden force in endpoint regression.</strong> Start on-policy, where <span class="math">\(v_\theta=v_{\rm old}\)</span>. Return to the <a href="#en-detail-8">endpoint regression objective in §3.1</a> and set every reward weight to 1. Now <span class="math">\(p_+\)</span> equals <span class="math">\(p_{\rm old}\)</span>. The model trains on its own samples, with no reward signal to distinguish the endpoints. This is on-policy self-reflow with very few samples. Should it stay put?</p>
<p>No. In <a href="#en-clean-self-reflow">Figure 7A</a>, reward collapsed and the model broke down.</p>
<p>The endpoint distribution has not changed, but the regression target comes from a newly constructed forward process. Draw <span class="math">\(x_0\sim p_{\rm old}\)</span> and independent noise <span class="math">\(\epsilon\)</span>, then construct <span class="math">\(x_t=(1-t)x_0+t\epsilon\)</span>. At <span class="math">\(s=(x_t,t,c)\)</span> the ideal regression target is <span class="math">\(v_f(s)=\mathbb E_{Q_{\rm old}}[u\mid s]\)</span>, where <span class="math">\(u=x_0-\epsilon\)</span>. The actual reverse field <span class="math">\(v_{\rm old}(s)\)</span> need not equal this conditional mean. Even without reward preferences, ordinary flow matching still exerts a force:</p>

<div class="math" data-equation="self-reflow" data-paper-equation="19">
\[
\begin{aligned}
\left.\mathbb E\!\left[-\nabla_{v_\theta}\tfrac12\|v_\theta-u\|^2\,\middle|\,s\right]\right|_{v_\theta=v_{\rm old}}
&=v_f(s)-v_{\rm old}(s)\\
&\equiv\Delta_{\rm fwd}(s).
\end{aligned}
\]
</div>

<p>This is self-reflow: it pulls the reverse velocity field toward the forward field defined by straight-line noising.</p>
<blockquote><strong>Insight: Endpoint regression also asks the model to perform self-reflow.</strong> The basic forward RL objective already contains a forward–reverse consistency force. Unlike offline self-reflow, self-reflow during post-training is on-policy, with fewer samples generated each round. The resulting high gradient variance makes this request dangerous. The force alone can collapse reward even when there is no reward preference to learn.</blockquote>

<figure class="figure-compact insight-plot figure-wide" id="en-clean-self-reflow" data-figure="insight-fig5" data-paper-figure="5"><img src="/assets/blog/diffusion-rl/insight-1215-fig5.png" width="2340" height="660" alt="Self-reflow without reward preferences, consistency and restoration" loading="lazy"><figcaption>Figure 7. A: With only the consistency force, train OCR drops from 0.125 to nearly zero within five updates. B: Regression starts from the actual reverse field, not the ideal forward field, so both branches contain the consistency force. C: Moving away from the frozen old output introduces restoration. Arrows indicate descent directions.</figcaption></figure>

<h4 id="en-detail-9">3.2.1 Why introduce a negative branch?</h4>

<p>NFT turns raw reward <span class="math">\(R\)</span> into per-sample goodness <span class="math">\(r\)</span>. At state <span class="math">\(s\)</span>, write its conditional mean as <span class="math">\(q(s)=\mathbb E_{Q_{\rm old}}[r\mid s]\)</span> and its conditional covariance with the sample target as <span class="math">\(C_{ru}(s)=\operatorname{Cov}_{Q_{\rm old}}(r,u\mid s)\)</span>. <strong>We use both for analysis. NFT need not compute either explicitly.</strong></p>
<p>Reweight the old endpoint distribution by <span class="math">\(r\)</span> and <span class="math">\(1-r\)</span>, respectively. Applying the same noising rule gives <span class="math">\(Q_+\)</span> and <span class="math">\(Q_-\)</span>. At the same state, <span class="math">\(v_{\rm fwd}^+\)</span>, <span class="math">\(v_f\)</span> and <span class="math">\(v_{\rm fwd}^-\)</span> are the conditional means of <span class="math">\(u\)</span> when we sample and re-noise from the positive, old and negative distributions. The three ideal fields satisfy <a href="https://arxiv.org/pdf/2509.16117#page=14">DiffusionNFT’s collinearity relation (Theorem A.3)</a>:</p>

<div class="math" data-equation="nft-ideal-collinearity" data-paper-equation="20">
\[
q(v_{\rm fwd}^+-v_f)=(1-q)(v_f-v_{\rm fwd}^-)=C_{ru}.
\]
</div>

<p>But the branches actually start at <strong><span class="math">\(v_{\rm old}\)</span>, not <span class="math">\(v_f\)</span></strong>. At <span class="math">\(v_\theta=v_{\rm old}\)</span>, write <span class="math">\(f=-\nabla_{v_\theta}\ell_{\rm NFT}\)</span> and divide each mean force by the common factor <span class="math">\(2\beta\)</span>:</p>

<div class="math" data-equation="nft-mean-forces" data-paper-equation="21">
\[
\begin{aligned}
\text{Positive:}\quad q(v_{\rm fwd}^+-v_{\rm old})
&=C_{ru}+q\Delta_{\rm fwd},\\
\text{Negative:}\quad (1-q)(v_{\rm old}-v_{\rm fwd}^-)
&=C_{ru}-(1-q)\Delta_{\rm fwd},\\
\text{Combined:}\quad\frac{\mathbb E[f\mid s]}{2\beta}
&=\underbrace{2C_{ru}}_{\text{reward covariance}}
+\underbrace{(2q-1)\Delta_{\rm fwd}}_{\text{remaining consistency}}.
\end{aligned}
\]
</div>

<p><strong>The reward-improving gradients add, while the consistency forces oppose each other.</strong> That is what two branches give us beyond fitting good samples. Yet conditional importance sampling requires weights <span class="math">\(r/q(s)\)</span> and <span class="math">\((1-r)/(1-q(s))\)</span>. NFT uses <span class="math">\(r\)</span> and <span class="math">\(1-r\)</span>, leaving factors <span class="math">\(q(s)\)</span> and <span class="math">\(1-q(s)\)</span>. In other words, the two branches estimate <span class="math">\(q(s)\)</span> and <span class="math">\(1-q(s)\)</span> times their respective pretraining-style forces. Because <span class="math">\(q(s)\)</span> is hard to estimate, cancellation is incomplete: <span class="math">\(2q(s)-1\)</span> times the <a href="https://arxiv.org/abs/2610.12572">self-consistency force remains</a>.</p>

<details class="derivation paper-note" id="en-forward-collinearity-proof">
<summary>Why do the two branches share the same reward covariance?</summary>
<p>Fix <span class="math">\(s\)</span> and take expectations under <span class="math">\(Q_{\rm old}\)</span> unless stated otherwise. Write <span class="math">\(v_f=\mathbb E[u\mid s]\)</span>, <span class="math">\(q=\mathbb E[r\mid s]\)</span> and <span class="math">\(C_{ru}=\mathbb E[ru\mid s]-qv_f\)</span>. Assume <span class="math">\(0&lt;q&lt;1\)</span>. Both branches use the same noising rule, so for any integrable <span class="math">\(h\)</span>:</p>
<div class="math">\[
\begin{aligned}
\mathbb E_{Q_+}[h\mid s]&=\frac{\mathbb E[rh\mid s]}{q},\\
\mathbb E_{Q_-}[h\mid s]&=\frac{\mathbb E[(1-r)h\mid s]}{1-q}.
\end{aligned}
\]</div>
<p>Choose <span class="math">\(h=u-v_f\)</span>. Its conditional mean is zero, so <span class="math">\(\mathbb E[rh\mid s]=C_{ru}\)</span> and <span class="math">\(\mathbb E[(1-r)h\mid s]=-C_{ru}\)</span>. This gives the collinearity relation for the three ideal fields.</p>
<p>Take each branch’s negative gradient at <span class="math">\(v_\theta=v_{\rm old}\)</span> and split <span class="math">\(u-v_{\rm old}\)</span> into <span class="math">\((u-v_f)+\Delta_{\rm fwd}\)</span>:</p>
<div class="math">\[
\begin{aligned}
\frac{\mathbb E[f\mid s]}{2\beta}
&=\underbrace{\mathbb E[(2r-1)(u-v_f)\mid s]}_{2C_{ru}}
+\underbrace{\mathbb E[2r-1\mid s]}_{2q-1}\Delta_{\rm fwd}.
\end{aligned}
\]</div>
<p>This last identity uses only the old distribution, so it holds even when <span class="math">\(q=0\)</span> or <span class="math">\(1\)</span>.</p>
</details>

<p><strong>What does NFT compute for a single sample?</strong> The sample’s goodness <span class="math">\(r\)</span> is a conditionally unbiased estimate of <span class="math">\(q(s)\)</span>: <span class="math">\(\mathbb E[r\mid s]=q(s)\)</span>. Differentiating both branches at the same anchor gives the sample force:</p>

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

<p>This is an exact per-sample decomposition. NFT only computes the second line, without knowing <span class="math">\(v_f\)</span>. Taking the conditional expectation recovers <a href="#eq-en-nft-mean-forces">the mean forces of the two branches</a>. The geometry in <a href="#en-clean-self-reflow">Figure 7B</a> and this residual tell the same story.</p>

<h4 id="en-nft-centering">3.2.2 Why center goodness at 0.5?</h4>

<p id="en-nft-center-ablation">Recall how NFT computes goodness given the group baseline <span class="math">\(\bar R_c\)</span> and positive scale <span class="math">\(Z_c\)</span>:</p>

<div class="math" data-equation="nft-center-balance" data-paper-equation="23">
\[
r_i=\boxed{0.5}+\frac12\operatorname{clip}\!\left(\frac{R_i-\bar R_c}{Z_c},-1,1\right).
\]
</div>

<blockquote class="observation"><strong>Observation:</strong> In <a href="#en-nft-center-figure">Figure 6A</a>, shifting the center from 0.5 to either 0.45 or 0.55 collapsed reward. <a href="#en-center-table">Table 1</a> goes further: even a shift of 0.01 can collapse reward. Why must we center goodness at 0.5?</blockquote>

<figure id="en-center-table" class="figure-compact figure-small" data-figure="insight_center_table"><div class="force-table-scroll"><table class="force-table paper-center-table">
<thead><tr><th>Goodness center</th><th>0.49</th><th>0.50</th><th>0.51</th></tr></thead>
<tbody><tr><th>Initial OCR</th><td>0.1286</td><td>0.1286</td><td>0.1286</td></tr>
<tr><th>OCR at rollout 240</th><td>0.0732</td><td><strong>0.9758</strong></td><td>0.0000</td></tr></tbody>
</table></div><figcaption>Table 1. Same SD3.5-Medium training setup, changing only the goodness center. OCR is evaluated on 1,018 held-out prompts with 40 generation steps.</figcaption></figure>

<p>Shift the center by <span class="math">\(\delta\)</span>. Without additional clipping, <span class="math">\(C_{ru}\)</span> stays the same but the consistency coefficient changes from <span class="math">\(2q-1\)</span> to <span class="math">\(2q-1+2\delta\)</span>. <strong>We gain no reward covariance, yet add a force of <span class="math">\(2\delta\Delta_{\rm fwd}\)</span>.</strong> The experiment shows how dangerous that extra force can be.</p>
<blockquote><strong>Insight: The dual branches partially cancel the request for self-reflow (the consistency force).</strong> For sample <span class="math">\(i\)</span> the consistency coefficient is <span class="math">\(2r_i-1\)</span>. When group mean goodness is 0.5, <span class="math">\(\sum_i(2r_i-1)=0\)</span>. But coefficients summing to zero do not make gradient vectors sum to zero. The residual can still be dangerous. In other words, a zero sum of the consistency coefficients is necessary for their gradients to cancel, but far from sufficient! We need another way to stabilize training.</blockquote>

<h4 id="en-nft-restoration-role">3.2.3 Why keep the old policy behind the current one?</h4>

<p id="en-nft-three-components">So far we have been on-policy: <span class="math">\(v_\theta=v_{\rm old}\)</span>. DiffusionNFT deliberately maintains a lagged policy through EMA, so <span class="math">\(v_\theta\ne v_{\rm old}\)</span>. Now the same objective also pulls <span class="math">\(v_\theta\)</span> back toward <span class="math">\(v_{\rm old}\)</span>. In the <a href="#eq-en-nft-objective">original NFT loss</a>, fix <span class="math">\(u\)</span>, <span class="math">\(v_f\)</span>, <span class="math">\(v_{\rm old}\)</span> and goodness <span class="math">\(r\)</span>. Collect terms independent of the current parameters into <span class="math">\(C\)</span>. The loss and force decompose exactly:</p>

<div class="paper-equation-pair paper-forces">
<div><p><strong>Loss decomposition</strong></p>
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
<div><p><strong>Force decomposition</strong></p>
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

<details class="derivation paper-note" id="en-nft-restoration-proof">
<summary>One NFT loss, two MSE forms: one target and three forces</summary>
<p id="en-nft-objective-equivalence">Fix a sample. Write <span class="math">\(w=2r-1\)</span>, <span class="math">\(e=u-v_{\rm old}\)</span> and <span class="math">\(d=v_\theta-v_{\rm old}\)</span>, with <span class="math">\(\beta>0\)</span>. First, see how two branches combine into one MSE:</p>

<div class="math" data-equation="nft-frozen-target" data-paper-equation="30">
\[
\begin{aligned}
\ell_{\rm NFT}
&=\beta^2\left\|v_\theta-\underbrace{\left[v_{\rm old}+\frac{2r-1}{\beta}(u-v_{\rm old})\right]}_{\text{target shifted by goodness}}\right\|^2+C_{\rm tgt},\\
C_{\rm tgt}&=(1-w^2)\|e\|^2.
\end{aligned}
\]
</div>

<p><strong>Proof.</strong> Write the branch predictions as <span class="math">\(v_{\rm old}+\beta d\)</span> and <span class="math">\(v_{\rm old}-\beta d\)</span>, then expand the squares:</p>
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
<p>Substitute <span class="math">\(d=v_\theta-v_{\rm old}\)</span> in the last line to recover the single target above. For a different decomposition, rewrite the cross term using <span class="math">\(-2\langle d,e\rangle=\|d-e\|^2-\|d\|^2-\|e\|^2\)</span> and <span class="math">\(d-e=v_\theta-u\)</span>:</p>

<div class="math" data-equation="nft-square-completion" data-paper-equation="31">
\[
\begin{aligned}
\ell_{\rm NFT}
&=\beta w\|v_\theta-u\|^2+(\beta^2-\beta w)\|v_\theta-v_{\rm old}\|^2+C_{\rm split},\\
C_{\rm split}&=(1-\beta w)\|e\|^2.
\end{aligned}
\]
</div>

<p>Add and subtract <span class="math">\(\beta w\|v_\theta-v_f\|^2\)</span>, where <span class="math">\(v_f=\mathbb E_{Q_{\rm old}}[u\mid s]\)</span>, to obtain three terms:</p>
<div class="math">\[
\begin{aligned}
\ell_{\rm NFT}
&=\beta w\left[\|v_\theta-u\|^2-\|v_\theta-v_f\|^2\right]\\
&\quad+\beta w\left[\|v_\theta-v_f\|^2-\|v_\theta-v_{\rm old}\|^2\right]\\
&\quad+\beta^2\|v_\theta-v_{\rm old}\|^2+C_{\rm split}.
\end{aligned}
\]</div>
<p>For a fixed <span class="math">\(a\)</span>, we have <span class="math">\(-\nabla_{v_\theta}\|v_\theta-a\|^2=2(a-v_\theta)\)</span>. Take the negative gradient term by term:</p>
<div class="math" id="eq-en-mirror-force">\[
\begin{aligned}
f&=2\beta w(u-v_f)+2\beta w(v_f-v_{\rm old})+2\beta^2(v_{\rm old}-v_\theta)\\
&=2\beta w(u-v_{\rm old})-2\beta^2d.
\end{aligned}
\]</div>
</details>

<p><strong>The key to NFT and forward-process RL is this force decomposition.</strong> The first two terms are the reward guidance and harmful consistency force we just analyzed. The third is new: <strong>restoration</strong>. <span class="math">\(2\beta^2(v_{\rm old}-v_\theta)\)</span> always points toward old. Unlike the consistency force, its coefficient never changes sign with reward. As long as the old policy’s reward has not collapsed, think of it as a safe pull that competes with the dangerous consistency force through <a href="#en-detail-2">gradient competition</a>.</p>
<p>Pure on-policy NFT takes one update per rollout. Before that update <span class="math">\(v_\theta=v_{\rm old}\)</span>, so restoration is zero. EMA keeps a lagged reference across rollouts. <strong>EMA is not a force. It keeps the restoration term active.</strong> What matters here is the old anchor in the loss, not the data generated by old. <a href="#en-nft-center-figure">Figure 6C</a> demonstrates this: we kept the samples generated by the old policy and changed only the old-policy anchor in the loss. Reward still collapsed.</p>
<blockquote id="en-detail-10"><strong>Insight: Restoration is the fundamental difference between on-policy and off-policy strategies in diffusion RL.</strong> For these positive-MSE objectives, off-policy updates activate a restoring gradient toward the old policy. What matters is not just where samples come from, but whether the loss resists the model’s own movement. In NFT, the restoring gradient competes with the residual consistency gradient to stabilize training.</blockquote>
<p><strong>Discussion 1: Different ways to go off-policy.</strong> Multiple updates on the same rollout also create an off-policy setting. The first moves the current model away from frozen old, so later updates have restoration (<a href="#en-clean-self-reflow">Figure 7C</a>). EMA is only one way to retain a reference.</p>
<p><strong>Discussion 2: Do later Flow-GRPO updates also pull the model back?</strong> The same initial push can come from a negative MSE (Flow-GRPO) or positive regression toward a mirrored target (NFT). Once the model moves, the former resists restoration and the latter reinforces it. Even identical on-policy gradients can behave differently off-policy depending on the MSE interface (<a href="#en-nft-mirror-geometry">Supplementary Figure 1</a>).</p>

<details class="derivation paper-note" id="en-repulsion-discussion">
<summary>How can two identical initial pushes turn into a pull back and a push away?</summary>
<p>Fix a state and write <span class="math">\(e=u-v_{\rm old}\)</span> and <span class="math">\(d=v_\theta-v_{\rm old}\)</span>. Set <span class="math">\(\beta=1\)</span> and let <span class="math">\(f=-\nabla_{v_\theta}\ell\)</span>. There are two ways to push a prediction away from <span class="math">\(u\)</span>:</p>
<div class="math">\[
\begin{aligned}
\ell_{\rm mirror}&=\|v_\theta-(2v_{\rm old}-u)\|^2,&
f_{\rm mirror}&=-2e-2d,\\
\ell_{\rm repel}&=-\|v_\theta-u\|^2,&
f_{\rm repel}&=-2e+2d.
\end{aligned}
\]</div>
<p>Both start at <span class="math">\(-2e\)</span>. Once the model moves, the mirror MSE adds a force against that movement, whereas negative MSE adds one along it. That is why even NFT’s negative branch provides restoration.</p>

<figure class="figure-compact insight-plot figure-small" id="en-nft-mirror-geometry" data-figure="nft_second_update_geometry" data-paper-figure="11"><img src="/assets/blog/diffusion-rl/insight-1215-fig11.png" width="2340" height="830" alt="Mirror regression versus negative MSE after an update" loading="lazy"><figcaption>Supplementary Figure 1. The displacement term points toward old for positive MSE and away for negative MSE.</figcaption></figure>

<p>Flow-GRPO uses signed MSE. The displacement term changes sign with the weight, so restoration and anti-restoration may largely cancel across states when positive and negative samples balance. NFT and ART use positive MSE.</p>
</details>

<p id="en-nft-open-questions"><strong>Which problems in forward-process RL are still open?</strong></p>
<ol><li>The hidden forward–reverse consistency force alone can collapse reward.</li><li>Dual branches and reward centering help cancel it across samples but not necessarily at each state. Estimating the importance normalizer q(s) would let us weight the branches to cancel it at each state, but that estimate is hard to scale.</li><li>NFT relies on restoration to resist the residual. Too little may fail to contain dangerous gradients; too much can suppress reward improvements and slow learning.</li><li>With EMA we have to tune that balance by hand so it can handle dangerous gradients when they appear. This limits scalability.</li></ol>

<blockquote class="paper-research"><strong>Valuable Research Direction</strong>
<ol><li><strong>Can we systematically remove the consistency force without introducing another bias?</strong> Can we estimate it without bias at each state, preserving reward guidance while canceling consistency in expectation? Alternatively, can we estimate <span class="math">\(q(s)\)</span> at scale and reweight the two branches for exact conditional cancellation? Would stable training still need restoration?</li><li><strong>If we need restoration, can we make it adaptive?</strong> If unbiased cancellation is out of reach and stability still requires restoration, can we pair better guidance with adaptive restoration so we no longer have to tune the two strengths by hand?</li></ol>
</blockquote>
<p>The first direction is hard because we do not know the ideal forward velocity field. Estimating <span class="math">\(q(s)\)</span> is hard for the same reason. Let’s see how DiffusionART pursues the second direction.</p>

<h3 id="en-art-longrun">3.3 How does DiffusionART address the limitations of conventional forward RL?</h3>

<p><strong>A quick introduction to <a href="https://arxiv.org/abs/2610.12572">DiffusionART</a>.</strong> Within each prompt group, compute the covariance between rewards and endpoints and normalize it to unit RMS. Add this shared guidance to the frozen velocity cached during rollout to get <span class="math">\(v_{\rm tgt}^{\rm ART}(s)=v_{\rm old}(s)+G(c)\)</span>. Split the rollout samples into two disjoint minibatches. Take two updates on states from the reverse trajectories with targets frozen, activating restoration. <strong>Why call this mixed forward–reverse RL? Its reward guidance draws on the <a href="#eq-en-nft-mean-forces">covariance guidance in endpoint regression</a>, but it updates the model at states the reverse process actually visits, avoiding the mismatch between training and inference state distributions.</strong></p>
<p>Compared with DiffusionNFT, ART changes two things: the form of guidance, especially its direction, and the form of restoration.</p>
<h4 id="en-nft-art-dynamics">3.3.1 Guidance: where does on-policy NFT become unstable?</h4>
<p>The constant-weight experiment in <a href="#en-clean-self-reflow">Figure 7A</a> showed that the consistency force alone can collapse reward. Let’s return to our <a href="#en-detail-1">three magnitudes and two ratios</a> and look closer. If a gradient spike brings down on-policy NFT, at which stage does it appear?</p>
<p>As OCR reward collapsed, the mean per-state response to NFT guidance jumped from about <strong>44</strong> initially to <strong>1,239 and 2,784</strong> at rollouts 44 and 45. Aggregation retention showed no comparable jump (<a href="#en-force-stability">Figure 8b–d</a>). <strong>The amplification happened before aggregation. What changed was each state’s response to guidance.</strong></p>

<figure class="figure-compact insight-plot figure-wide" id="en-force-stability" data-figure="insight-fig6" data-paper-figure="6"><img src="/assets/blog/diffusion-rl/insight-1215-fig6.png" width="2340" height="560" alt="NFT versus ART: output force, response, retention and training OCR" loading="lazy"><figcaption>Figure 8. Where does NFT guidance spike? Shading marks rollouts 43–45, when NFT training OCR collapsed. From left: output force, per-state response, aggregation retention and training OCR. For ART we show the first update.</figcaption></figure>

<p>What does this tell us about ART’s two design choices?</p>
<ol>
<li><strong>Can we avoid dangerous guidance directions?</strong> Together, <a href="#en-clean-self-reflow">Figure 7A</a> and <a href="#en-force-stability">Figure 8</a> suggest that the model may become highly sensitive to the consistency force, producing gradient spikes. ART removes this term by constructing guidance directly from reward–endpoint covariance. Its per-state response rose only slightly over this period (<a href="#en-force-stability">Figure 8b</a>).</li>
<li id="en-ema-competition"><strong>Can restoration keep up when guidance spikes?</strong> The challenge in tuning NFT’s EMA is to counter the gradient at its peak without slowing learning too much before the spike. This motivates ART’s adaptive restoration.</li>
</ol>
<h4 id="en-restoration-rescue">3.3.2 Restoration: why can ART tolerate a high response?</h4>
<p>With EMA, we tune restoration by setting how far the old policy lags. DiffusionART takes two updates per rollout instead. Its restoration adapts in two ways:</p>
<ol>
<li><strong>To drift.</strong> The restoring force <span class="math">\(-d\)</span> scales with the actual displacement caused by the first update.</li>
<li><strong>To response.</strong> More importantly, as the per-state response to guidance rises, so can the response to restoration (<a href="#en-art-restoration-longrun">Figure 9a</a>).</li>
</ol>
<p>Why distinguish the two? Guidance gradients can spike even if the output force barely changes. We think the second property is key to suppressing such spikes without sacrificing efficiency or manually tuning restoration strength.</p>

<figure class="figure-compact insight-plot figure-wide" id="en-art-restoration-longrun" data-figure="insight-fig7" data-paper-figure="7"><img src="/assets/blog/diffusion-rl/insight-1215-fig7.png" width="2340" height="550" alt="Guidance versus restoration during the second ART update" loading="lazy"><figcaption>Figure 9. Can ART’s restoration keep up with guidance? We compare both forces on the same diagnostic states at each second update. Left and center: per-state response and aggregation retention. Right: a ratio above 1 means restoration has the larger aggregate gradient norm before Adam.</figcaption></figure>

<p><strong><a href="#en-art-restoration-longrun">Figure 9a</a> shows how ART’s restoration adapts. Why can restoration stay highly responsive when guidance grows more sensitive?</strong> Guidance asks for a change. Restoration asks to undo exactly the change the model just made. For a state in the second update, let <span class="math">\(J_i\)</span> be the velocity Jacobian with respect to parameters. The first parameter update <span class="math">\(\Delta\theta\)</span> induces the following velocity change and restoring gradient:</p>
<div class="math">\[
d_i\approx J_i\Delta\theta,\qquad
-J_i^\top d_i\approx-J_i^\top J_i\Delta\theta.
\]</div>
<p>The directions along which a unit parameter change moved the output most in the first update get emphasized again on the way back. Outputs at different states need not move in the same direction.</p>
<blockquote><strong>Insight: Adaptive restoration in DiffusionART.</strong> Adapting to both drift and per-state response removes the need to tune restoration strength by hand.</blockquote>

<h4 id="en-nft-art-tradeoff">3.3.3 NFT vs. ART: strengths, limitations, and when to use each</h4>

<p><strong>ART’s limitation.</strong> ART uses the covariance estimated from all endpoints for a prompt (global) to approximate the covariance given each <span class="math">\(x_t\)</span> (conditional). We call the difference the <strong>global–conditional covariance gap</strong>. Adaptive restoration can readily bring the effects of this bias on training stability fully under control. But the bias still takes up part of the aggregate gradient that could otherwise go toward improving reward.</p>

<p><strong>NFT makes the opposite trade-off.</strong> Recall the <a href="#eq-en-nft-mean-forces">two-branch decomposition</a>. NFT retains each state’s own reward covariance but introduces a different bias: the ideal velocity <span class="math">\(v_f(s)\)</span> defined by re-noising often differs during post-training from the model’s actual denoising velocity <span class="math">\(v_{\rm old}(s)\)</span>. If this <strong>forward–reverse consistency gap</strong> vanishes, so does this bias in NFT’s guidance. The larger the gap, the more NFT’s consistency force risks damaging capabilities the model has already learned.</p>

<p id="en-few-step"><strong>Why do we favor ART after few-step distillation?</strong> <a href="https://arxiv.org/abs/2202.00512">Few-step distillation</a> teaches a model to reach in one large step what used to take several small ones. <em>The behavior that few-step distillation calls for is inherently at odds with forward consistency.</em> Consider a single step from pure noise. Under forward consistency, every initial noise sample (seed) lands at the same endpoint: the mean of the endpoint distribution. After distillation, different seeds should instead recover the full distribution.</p>

<details class="derivation paper-note" id="en-one-step-euler">
<summary>Why would a single step from pure noise send every seed to the same point?</summary>
<p>Fix prompt <span class="math">\(c\)</span>. Sample endpoint <span class="math">\(x_0\)</span> and independent fresh noise <span class="math">\(\epsilon\sim\mathcal N(0,I)\)</span>. For the straight noising path <span class="math">\(x_t=(1-t)x_0+t\epsilon\)</span> the generation target is <span class="math">\(u=x_0-\epsilon\)</span>. At <span class="math">\(t=1\)</span> the state is simply <span class="math">\(\epsilon\)</span>. It tells us nothing about the paired endpoint, so:</p>
<div class="math">\[
\begin{aligned}
v_{\rm fwd}^{\rm old}(\epsilon,1,c)
&=\mathbb E[x_0-\epsilon\mid\epsilon,c]
=\mathbb E[x_0\mid c]-\epsilon,\\
\hat x_0&=\epsilon+v_{\rm fwd}^{\rm old}(\epsilon,1,c)
=\mathbb E[x_0\mid c].
\end{aligned}
\]</div>
<p>One full Euler step sends every seed to the same conditional mean (see <a href="https://arxiv.org/abs/2410.12557">Figure 2 of Frans et al.</a>). A one-step model that generates diverse samples must learn a seed-dependent displacement <span class="math">\(T(\epsilon,c)-\epsilon\)</span>, where <span class="math">\(T(\epsilon,c)\)</span> is the endpoint assigned to that seed.</p>
</details>

<p>We have often seen NFT impair few-step generation after distillation. <a href="https://arxiv.org/html/2607.15273v1">Huang et al. (MeanFlowNFT, Figure 4)</a> also observed early collapse when applying NFT directly to several few-step generators. We see two possible sources of interference:</p>
<ol>
<li id="en-state-mismatch"><strong>Training–inference mismatch.</strong> The <span class="math">\(x_t\)</span> that NFT constructs by re-noising an endpoint is atypical of the reverse process at that timestep. Training and inference therefore see different state distributions.</li>
<li><strong>Interference from the consistency force.</strong> Even at the same state, the residual consistency force can push the model’s velocity away from the direction it learned to take a large step.</li>
</ol>
<p>ART trains on the states the few-step sampler actually visits and adds reward guidance to the student’s own <span class="math">\(v_{\rm old}\)</span>. It neither re-noises endpoints to construct training states nor exerts a force toward forward consistency, avoiding both sources of interference.</p>

<blockquote><strong>The trade-off between ART and NFT.</strong> Near forward consistency, a well-tuned NFT may provide less biased guidance that better fits each state. The further the model departs from forward consistency, the more likely NFT’s consistency force is to interfere with how the model has learned to denoise, and the more attractive ART becomes. <a href="#en-bias-tradeoff">Figure 10</a> illustrates this trade-off conceptually.</blockquote>

<figure id="en-bias-tradeoff" data-figure="bias_tradeoff" class="figure-compact figure-small insight-plot"><img src="/assets/blog/diffusion-rl/nft_art_bias_tradeoff.png" width="1860" height="930" loading="lazy" alt="Conceptual comparison: NFT’s consistency bias rises from zero as the model departs from forward consistency. ART’s global–conditional gap is shown as a low horizontal line."><figcaption>Figure 10. Guidance bias in NFT and ART (schematic). The horizontal axis shows how far the model is from forward consistency. To isolate this effect, we hold ART’s global–conditional covariance gap fixed.</figcaption></figure>

<h3 id="en-art-flash">3.4 Making training even faster: DiffusionART-Flash</h3>

<p><strong>Since ART shares one covariance across states, can we choose timesteps where it better approximates each state’s conditional covariance?</strong> Consider the extreme case of straight-line re-noising. At <span class="math">\(t=1\)</span>, <span class="math">\(x_t\)</span> is independently sampled noise. Once we know the prompt, seeing that noise tells us nothing more about the endpoint. The global and conditional covariances then coincide.</p>

<p>This gives us a reason to choose particular timesteps. <strong>Training on just a few steps at very high noise can cut backpropagation cost and narrow the covariance gap at the same time.</strong> That is DiffusionART-Flash.</p>

<div class="paper-algorithm" id="en-art-algorithm">
<p><strong>Algorithm 2. One training iteration of DiffusionART-Flash</strong></p>
<p><strong>Inputs:</strong> High-noise candidate positions <span class="math">\(\mathcal H\)</span> and sample count <span class="math">\(m\)</span>.</p>
<ol>
<li><strong>Flash:</strong> From <span class="math">\(\mathcal H\)</span> draw <span class="math">\(m\)</span> positions uniformly without replacement to form <span class="math">\(\mathcal W\)</span>. Use the same positions for both updates.</li>
<li><strong>Rollout:</strong> Sample full ODE trajectories under the current policy <span class="math">\(v_\theta^{(0)}\)</span>. For each prompt <span class="math">\(c\)</span>, score its <span class="math">\(K\)</span> endpoints. For <span class="math">\(k\in\mathcal W\)</span> cache <span class="math">\(s_{t_k}\)</span> and <span class="math">\(v_\theta^{(0)}(s_{t_k})\)</span>.</li>
<li>Compute the reward–endpoint covariance within each prompt group and normalize it to unit RMS to obtain <span class="math">\(G(c)\)</span>.</li>
<li>Freeze the targets at the selected positions: <span class="math">\(v_{\rm tgt}^{\rm ART}(s_{t_k})=v_\theta^{(0)}(s_{t_k})+G(c)\)</span>.</li>
<li><strong>Training:</strong> Split the rollout samples evenly into two disjoint minibatches.</li>
<li>Process the two minibatches in sequence. Denote the sample–timestep pairs in the current minibatch over <span class="math">\(\mathcal W\)</span> by <span class="math">\(B\)</span>.</li>
<li>Recompute <span class="math">\(w(s_t)\)</span> under the current policy and take one gradient step on:</li>
</ol>
<div class="math">\[
\mathcal L(B;\theta)=\frac1{|B|}\sum_{s_t\in B}w(s_t)\,
\operatorname{MSE}\!\left(v_\theta(s_t),v_{\rm tgt}^{\rm ART}(s_t)\right).
\]</div>
<p>For the definition of <span class="math">\(G(c)\)</span> and the timestep weights and mask in <span class="math">\(w(s_t)\)</span>, see the <a href="https://arxiv.org/abs/2610.12572">DiffusionART paper</a>.</p>
</div>

<p>Recall the <a href="#en-gate-transfer">LoRA gating experiment in Figure 4</a>. Parameter sharing lets even untrained timesteps benefit. On <a href="https://arxiv.org/abs/2412.03603">HunyuanVideo</a> (13B), Flash uses only <strong>one eighth</strong> as many sample–timestep pairs per update (2 steps instead of 16), yet training VQ and MQ track full ART closely (<a href="#en-hunyuan-art-flash">Figure 11</a>).</p>

<figure class="figure-compact insight-plot figure-small" id="en-hunyuan-art-flash" data-figure="hunyuan_art_flash_comparison" data-paper-figure="8"><img src="/assets/blog/diffusion-rl/insight-1215-fig8.png" width="2340" height="660" alt="Full-trajectory ART and Flash on HunyuanVideo" loading="lazy"><figcaption>Figure 11. Two high-noise positions versus all 16 steps. Left: visual quality. Right: motion quality. The rewards have equal weight. Both methods generate full trajectories. The horizontal axis shows training steps.</figcaption></figure>

<div hidden="hidden" data-box-start="flash"></div>

<p><strong>Are Flow-GRPO-Fast and ART-Flash equally sensitive to timestep selection?</strong> In video generation, Flow-GRPO-Fast can make almost no reward progress with the wrong window. ART-Flash is less sensitive to which high-noise steps we pick. In our experiments, even training on the first step alone gave results close to full-trajectory training.</p>

<div hidden="hidden" data-box-end="flash"></div>

<blockquote class="paper-recipe"><strong>Practical recipe · DiffusionNFT</strong>
<ol>
<li>Tune <span class="math">\(\beta\)</span> and EMA lag together to balance how much guidance and restoration contribute to the gradient.</li>
<li>With one update per rollout, tune EMA carefully. With two updates, the second already provides restoration. In our experience, a small EMA lag usually suffices, though reward can rise more slowly early on.</li>
<li>When you can choose the order, run NFT first and distill for few-step generation afterward.</li>
</ol>
<strong>Practical recipe · DiffusionART</strong>
<ol>
<li>We recommend DiffusionART-Flash. Keep the full rollout and randomly draw two steps at noise levels <span class="math">\([0.95,1]\)</span> for training. This substantially reduces the cost of each update while keeping the rate of reward improvement and training stability comparable. DiffusionART requires no special hyperparameter tuning.</li>
<li>Cache velocities during the reverse rollout and reuse them in training. This saves an extra old-model forward pass per state on the second update.</li>
<li>Prompt count matters. When splitting a rollout in two, split trajectories within each prompt so both minibatches cover every prompt.</li>
</ol></blockquote>
<p>For joint audiovisual generation, we can select timesteps separately for each stream. See <a href="#en-mini-h3-flash-rewards">Supplementary Figure 2</a> for the MiniMax-H3 recipe and all six reward curves.</p>

<details class="derivation paper-note" id="en-minimax-recipe">
<summary>The MiniMax-H3 audiovisual recipe and six reward curves</summary>
<p>We fine-tuned all parameters of <a href="https://github.com/vanzll/DiffusionART/blob/main/docs/minimax-h3.md">MiniMax-H3</a> with six audiovisual rewards. Each rollout used 32 prompts with 8 clips per prompt, at 864 × 480, 24 fps and 124 frames (about five seconds), with 10 ODE steps.</p>
<p><strong>Timestep selection.</strong> Sample two of the first four video steps (<span class="math">\(\sigma\in[0.966,1]\)</span>) and two of the first three audio steps (<span class="math">\(\sigma\in[0.923,1]\)</span>) per rollout. Sample independently without replacement. Each stream contributes loss only at its own selected steps. Average the two losses equally.</p>
<p><strong>Rewards and updates.</strong> VideoAlign and HPSv3 apply only to video; AudioBox and CLAP only to audio. Both streams use DeSync and ImageBind. Within each prompt’s eight clips, subtract each reward’s own mean and divide by its standard deviation. Use these standardized scores to construct the two ART covariance targets:</p>

<div class="math" data-equation="h3-flash-reward-mix">
\[
\begin{aligned}
R_{\rm video}&=\mathrm{VideoAlign}+1.5\,\mathrm{HPSv3}+\mathrm{DeSync}+0.5\,\mathrm{ImageBind},\\
R_{\rm audio}&=0.5\,\mathrm{AudioBox}+\mathrm{CLAP}+\mathrm{DeSync}+0.5\,\mathrm{ImageBind}.
\end{aligned}
\]
</div>

<p>For each stream, estimate and freeze covariance guidance using all eight samples. Take two updates on disjoint halves of four samples per prompt. This run used AdamW with learning rate <span class="math">\(10^{-5}\)</span> and a frozen-reference velocity MSE coefficient of <span class="math">\(10^{-3}\)</span>.</p>

<figure class="figure-compact insight-plot figure-wide" id="en-mini-h3-flash-rewards" data-figure="mini_h3_flash_rewards" data-paper-figure="13"><img src="/assets/blog/diffusion-rl/insight-1215-fig13.png" width="2340" height="980" alt="MiniMax-H3 training curves for six audiovisual rewards" loading="lazy"><figcaption>Supplementary Figure 2. Six raw rewards before prompt-group normalization from the same 64-GPU run. The horizontal axis shows rollouts. Context parallelism was 2.</figcaption></figure>
</details>

<h2 id="en-recipes" data-section-key="recipes">4. Case studies: when does force magnitude matter?</h2>

<blockquote id="en-detail-11"><strong>Insight: When does the strength of a force matter?</strong> Our mental model raises two questions throughout this post: how strong is each force, and how do they compete? As we saw when discussing <a href="#en-detail-2">relative scale</a>, strength matters most when forces compete. Let’s look at two practical examples.</blockquote>

<h3 id="en-force-competition-role">4.1 How should we tune β in DiffusionNFT?</h3>
<p>In DiffusionNFT, <span class="math">\(\beta\)</span> controls the scale of guidance. Here is a puzzling experiment. Switch off EMA so restoration appears only on the second update. Vary <span class="math">\(\beta\)</span> with one or two updates per rollout. With one update per rollout, reward rises at nearly the same rate for both settings. With two updates per rollout (the second is off-policy), the difference is striking: <span class="math">\(\beta=0.1\)</span> learns much faster than <span class="math">\(\beta=1\)</span> but is also less stable (<a href="#en-force-competition">Figure 12A</a>).</p>

<figure class="figure-compact insight-plot figure-wide" id="en-force-competition" data-figure="force_competition" data-paper-figure="9"><img src="/assets/blog/diffusion-rl/insight-1215-fig9.png" width="2340" height="750" alt="Similar first-update displacements but different second-update gradient ratios" loading="lazy"><figcaption>Figure 12. A: Training OCR against optimizer step for one update (solid) and two disjoint updates (dashed) per rollout. B: MSE of the velocity change after the first update and the restoration-to-guidance gradient norm ratio at the second.</figcaption></figure>

<p><strong>Why does one extra model update per rollout change the role of β?</strong> The off-policy update introduces a restoring force that competes with reward guidance. What matters now is their relative scale rather than the absolute scale of guidance. Divide the <a href="#eq-en-nft-three-force">three-force decomposition</a> by <span class="math">\(2\beta^2\)</span>:</p>

<div class="math" data-equation="mirror-relative-scale" data-paper-equation="26">
\[
\frac{f}{2\beta^2}=
\underbrace{\frac{2r-1}{\beta}(u-v_{\rm old})}_{\text{guidance}}
-\underbrace{(v_\theta-v_{\rm old})}_{\text{restoration}}.
\]
</div>

<p><strong>First update.</strong> <span class="math">\(v_\theta=v_{\rm old}\)</span>, so there is no restoration. Scaling guidance alone rescales the entire gradient, which <a href="https://arxiv.org/abs/1412.6980">Adam</a> largely ignores. The two models moved almost equally: at <span class="math">\(\beta=1\)</span> and <span class="math">\(0.1\)</span> the velocity changes had MSEs of <strong>0.002318 and 0.002311</strong>, respectively (<a href="#en-force-competition">Figure 12B</a>).</p>
<p><strong>Second update.</strong> Guidance competes with restoration. Now <span class="math">\(\beta\)</span> sets their relative scale. Lowering <span class="math">\(\beta\)</span> from 1 to 0.1 divides the restoration coefficient relative to guidance by ten. The measured gradient norm ratio falls <strong>from 4.85 to 0.78</strong>. Restoration is stronger at <span class="math">\(\beta=1\)</span>; guidance is stronger at <span class="math">\(\beta=0.1\)</span>. That explains why <span class="math">\(\beta\)</span> affects speed and stability with two updates (<a href="#en-nft-anchor-figure">Supplementary Figure 3</a>).</p>

<details class="derivation paper-note" id="en-restoration-case">
<summary>What would we conclude from output forces alone?</summary>
<p>Restoration looks almost negligible. Yet in NFT without EMA at <span class="math">\(\beta=1\)</span>, adding a second update increased the optimizer steps to reach OCR 0.9 from 21 to 320, about 15 times as many. Look at the gradients: restoration has only about one ninth of the output RMS of guidance but nearly five times its aggregate gradient norm.</p>

<figure class="figure-compact insight-plot figure-small" id="en-nft-anchor-figure" data-figure="nft_arxiv_restoration" data-paper-figure="12"><img src="/assets/blog/diffusion-rl/insight-1215-fig12.png" width="2340" height="740" alt="Update efficiency and reversal of relative gradient strength" loading="lazy"><figcaption>Supplementary Figure 3. A: Steps to reach the same OCR threshold with one versus two updates per rollout. B: Output forces and aggregate gradients at the second update, each normalized to guidance.</figcaption></figure>
</details>

<h3 id="en-force-comparison">4.2 How should we tune KL regularization?</h3>
<p>Whether to add KL and which diffusion RL algorithm to use are two orthogonal choices. We can add the same reference penalty to different policy losses. Their per-state responses and aggregation retention differ, so equal output forces need not produce equal aggregate gradients.</p>
<p>With only the policy force (reward guidance), global rescaling has little effect on AdamW. Once we add reference regularization, how strong is it relative to guidance? How large a gradient does each produce?</p>
<p><a href="#en-three-layer-probe">Table 2</a> gives a sense of scale. NFT guidance has about <strong>11 times</strong> the per-state response of Flow-GRPO, and ART about <strong>3 times</strong> that of NFT. Yet all three retain around <strong>25%–30%</strong> at aggregation. Restoration and reference MSE have higher responses and retain slightly more, about 40%.</p>

<figure id="en-three-layer-probe" class="figure-compact force-summary" data-figure="force_measured_overview">
<div class="force-table-scroll" tabindex="0" role="region" aria-label="Five forces and six measurements: magnitudes and ratios">
<table class="force-table paper-force-table">
<thead><tr><th scope="col">Force / source</th><th scope="col">Output force<br>F</th><th scope="col">Per-state gradient<br>P</th><th scope="col">Aggregate gradient<br>A</th><th scope="col">Per-state response<br>P/F</th><th scope="col">Retention<br>A/P</th></tr></thead>
<tbody>
<tr data-component="guidance"><th class="force-kind" scope="row">Flow-GRPO Policy Loss</th><td>0.863</td><td>3.29</td><td>0.978</td><td>3.8</td><td>29.7%</td></tr>
<tr data-component="guidance"><th class="force-kind" scope="row">DiffusionNFT Policy Loss</th><td>4.08</td><td>169</td><td>41.7</td><td>41.4</td><td>24.7%</td></tr>
<tr data-component="guidance"><th class="force-kind" scope="row">DiffusionART Policy Loss</th><td>4.30</td><td>553</td><td>150</td><td>128.6</td><td>27.1%</td></tr>
<tr data-component="restore"><th class="force-kind" scope="row">EMA restoration</th><td>0.765</td><td>107</td><td>39.8</td><td>139.7</td><td>37.2%</td></tr>
<tr data-component="restore"><th class="force-kind" scope="row">Second-update restoration</th><td>0.567</td><td>78.2</td><td>32.7</td><td>137.9</td><td>41.8%</td></tr>
<tr data-component="reference_mse"><th class="force-kind" scope="row">Reference MSE</th><td>0.435</td><td>63.4</td><td>25.8</td><td>145.6</td><td>40.6%</td></tr>
</tbody>
</table>
</div>
<figcaption>Table 2. Ranking forces by output magnitude misses their impact on parameters. F, P and A are in units of 10⁻³. Values show relative magnitudes in this diagnostic.</figcaption></figure>

<details class="derivation paper-note" id="en-flow-force-mapping">
<summary>Why is Flow-GRPO’s per-state response so much lower than that of endpoint regression?</summary>
<p>Fix a state <span class="math">\(s_i\)</span> and a nonzero output force <span class="math">\(f_i=-\nabla_{v_\theta}\ell_i\)</span>. Its response is:</p>
<div class="math">\[
\frac{\|J_i^\top f_i\|_2}{\|f_i\|_2}
=\left\|\sum_{d=1}^{D}\frac{f_{i,d}}{\|f_i\|_2}\,\nabla_\theta v_{\theta,d}(s_i)\right\|_2.
\]</div>
<p>Each output coordinate casts a vote in parameter space. Each vote is a vector, so even within one state these <span class="math">\(D\)</span> votes can cancel.</p>
<p>At the old policy, Flow-GRPO’s velocity target differs from the prediction by scaled isotropic Gaussian noise. The exploration noise is independent across coordinates. Advantage can rescale or flip the whole force but cannot choose the sign of each coordinate separately. Coordinates that share parameters can therefore pull against one another.</p>
<p>NFT guidance instead comes from sampled endpoints, and ART guidance from the covariance between rewards and endpoints. Correlations among coordinates carry information about the manifold of the endpoint distribution. Intuitively these directions may better match patterns the model can change together, reducing cancellation across coordinates.</p>
</details>

<details class="derivation paper-note" id="en-realized-change">
<summary>Why can restoration and reference MSE have high per-state responses?</summary>
<p>Unlike random exploration, a pull back toward the old model follows a displacement the model has already realized. A small parameter change <span class="math">\(\Delta\theta\)</span> at <span class="math">\(s_i\)</span> produces <span class="math">\(d_i\approx J_i\Delta\theta\)</span>. Restoration points along <span class="math">\(-d_i\)</span>, so its response is:</p>
<div class="math">\[
\frac{\|J_i^\top d_i\|_2}{\|d_i\|_2}.
\]</div>
<p>The displacement itself resulted from aggregating sample gradients. Highly responsive forces often account for more of that gradient, and directions along which the output is more sensitive to parameters often contribute more to <span class="math">\(d_i\)</span>. Retracing that direction can therefore yield a large parameter gradient per unit output force even before aggregation across states.</p>
<p>The same intuition applies to reference MSE, except it pulls toward a fixed reference rather than the recent old policy. In continuous space, parameter sensitivity varies widely by direction. A coefficient tuned for Flow-GRPO may not suit NFT or ART.</p>
</details>

<p id="en-kl-match"><strong>What coefficient would put reference and policy gradients on the same scale?</strong> Here we use model-output MSE directly as the reference penalty (our “KL”). Using the same reference gradient from <a href="#en-three-layer-probe">Table 2</a>:</p>
<div class="math">\[
\lambda_{\rm match}=\frac{A_{\rm guidance}}{A_{\rm ref}}
=\begin{cases}
0.978/25.8\approx 0.0379 & \text{Flow-GRPO},\\
41.7/25.8\approx 1.62 & \text{DiffusionNFT},\\
150/25.8\approx 5.81 & \text{DiffusionART}.
\end{cases}
\]</div>
<p>The three algorithms have similar aggregation retention. The main differences lie in per-state response. These three numbers are offline norm-matching calculations for intuition, not recommended training coefficients.</p>
<blockquote><strong>Insight: Match gradients, not losses.</strong> Comparing KL and policy losses skips both per-state response and aggregation across states. When tuning <span class="math">\(\lambda\)</span>, compare the aggregate gradient norms <span class="math">\(\lambda A_{\rm ref}\)</span> and <span class="math">\(A_{\rm guidance}\)</span>, where the forces actually compete.</blockquote>

<h2 id="en-conclusion">5. Conclusion</h2>
<p>Diffusion models give us a useful way to study policy optimization in continuous generative spaces. Using high-dimensional visual generation, we built a shared mental model connecting forces on model outputs to the gradients that ultimately update the policy.</p>
<p>With that model we explored the ideas, strengths and limitations of different diffusion RL paradigms, along with shared questions about off-policy training and KL tuning. We hope these insights and recipes help future research and practical deployments of diffusion RL.</p>
