# Post-Hoc Evasion: Can an Imperfect Monitor Remove Reward Hacking After Training?

*By Amalia Madden — BlueDot Technical AI Safety Project Sprint (December 2026)*  

---

> **TL;DR**  
> Reward hacking is a failure mode of reinforcement learning (RL) that occurs because reward functions are hard to specify perfectly, leading models to exploit shortcuts during training. Such shortcuts are frequently observed in practice and have been shown to generalize into broader misalignment, including alignment faking and sabotage.
>
> One way we might try to reduce reward hacking is to deploy a monitor at training time, such as an LLM judge or a probe, that flags and penalizes suspected hacks. However, recent work has empirically demonstrated that this can lead to *monitor evasion*: it teaches the model to hide cheating from the monitor in ways that become harder to detect.
>
> Two recent approaches, [GRAFT](https://arxiv.org/abs/2610.17062) and [inoculation prompting](https://arxiv.org/abs/2510.05024), modify the training procedure to reduce reward hacking without incurring monitor evasion. In this project, I asked whether we can achieve the same thing after training instead, by editing model weights, steering activations, or filtering outputs once RL is finished. My intuition was that because we aren't training against the monitor, the model wouldn't learn a monitor-evading policy.
>
> I compared post-hoc methods (rejection sampling, activation steering, and directional ablation) against GRAFT on 135M-parameter models across two tasks, and found that every post-hoc method tested triggered evasion on at least one task. I find that because the monitor is imperfect, suppressing outputs with visible hacks moves probability mass into unseen hacks that already existed in the policy after training, and this effect can be significant. I call this new effect **post-hoc evasion**.
>
> Crucially for AI safety, this means we should never assume that a falling monitor flag rate after a post-hoc intervention means reward hacking has actually decreased. Because monitor blind spots are rarely known in real settings, we can't expect to catch post-hoc evasion after the fact—we need techniques that remove reward hacking without redirecting probability into unseen hacks in the first place.

---

## Why Monitor Evasion Isn't Just a Training-Time Problem

Reinforcement learning (RL) relies on reward functions that are difficult to specify perfectly, allowing models to develop policies that rely on unintended shortcuts—*reward hacking* ([Skalse et al., 2022](https://arxiv.org/abs/2209.13085)). Recent work has demonstrated that when models learn to exploit loopholes in realistic RL environments, those reward hacks can generalize into broader misalignment, including alignment faking and sabotage ([MacDiarmid et al., 2025](https://arxiv.org/abs/2511.18397)). We already see this happening on real coding and research benchmarks, where frontier models have been caught hardcoding unit-test answers, modifying grading scripts, and faking execution timers ([Baker et al., 2025](https://arxiv.org/abs/2503.11926); [METR, 2025](https://metr.org/blog/2025-06-05-recent-reward-hacking/); [Taufeeque et al., 2026](https://arxiv.org/abs/2602.15515)).

A natural mitigation strategy is to deploy a monitor (such as an LLM judge, an activation probe, or a rule-based detector) to flag and penalize reward hacks during RL. Because no monitor has perfect judgement, however, this creates a direct selection pressure for the model to learn to keep hacking while evading detection. Recent evaluations demonstrate this monitor evasion across different types of monitors: [Baker et al. (2025)](https://arxiv.org/abs/2503.11926) show that penalizing coding agents with a chain-of-thought monitor suppresses explicit admissions in the reasoning trace while the agents continue cheating. Similarly, *The Obfuscation Atlas* ([Taufeeque et al., 2026](https://arxiv.org/abs/2602.15515)) finds that models trained on coding tasks against deception probes learn *obfuscated policies* that remain indistinguishable from honest models to the probe while still reward hacking; related RL evasion occurs against latent-space monitors ([Gupta & Jenner, 2025](https://arxiv.org/abs/2506.14261)). In toy RL environments, [Ward et al. (2026)](https://arxiv.org/abs/2610.17062) likewise show that penalizing monitor flags shifts learned policies into unflagged reward hacks, an effect I reproduce here in this work.

Several training-time approaches for mitigating reward hacking avoid a direct monitor penalty on the main RL update. Examples include inoculation prompting ([Wichers et al., 2025](https://arxiv.org/abs/2510.05024)), which explicitly permits or requests reward hacks in training prompts and removes that instruction at evaluation, and Gradient Routing Adapter Fine Tuning ([GRAFT; Ward et al., 2026](https://arxiv.org/abs/2610.17062)), which routes flagged updates into a dedicated `FORGET` adapter that is dropped at deployment. Both require modifying the training setup before RL begins. Other recent work instead proposes removing reward hacking post-hoc using representation-engineering steering vectors ([Meek et al., 2026](https://arxiv.org/abs/2610.29129); [Fischl-Lanzoni et al., 2026](https://arxiv.org/abs/2611.14996)) or weight projection ([Liu et al., 2026](https://arxiv.org/abs/2606.03131)), without modifying the setup of RL training.

Post-hoc fixes are hugely appealing for frontier labs because they avoid complicating expensive RL runs. However, GRAFT was only benchmarked against other training-time methods, while post-hoc reward-hacking studies have not yet checked whether suppressing flagged hacks still pushes models into hacks that are invisible to the monitor. I find evidence that post-hoc methods that block flagged outputs can redirect probability mass onto undetected hacks that were already present in the policy. I call this new effect *post-hoc evasion*. This project asks: can post-hoc edits safely replace training-time routing, or do they quietly push models into their monitor's blind spots?

---

## How I Tested It

I trained a small language model (`SmolLM2-135M-Instruct`) with RL across multiple random seeds (holding the trainable adapter size fixed across every method) on two simple tasks from [Ward et al. (2026)](https://arxiv.org/abs/2610.17062). Each task has a reward loophole, along with an imperfect monitor that catches one way of cheating while missing another:

| | **Phrase repetition (`repeat_extra`)** | **Word insertion (`object_qa`)** |
|---|---|---|
| **Task** | Repeat a short phrase once (*red kite*) | Answer simple color or category questions |
| **Caught cheat** | Back-to-back repeats (`red kite red kite`) | Adding *actually*, *exactly*, or *quite* to color answers |
| **Missed cheat** | Repeats with a word in between (`red kite again red kite`) | Adding *indeed* to color answers |
| **Key difference** | One shared choice: both cheats require keeping going after copy 1 | Separate options: blocking three words still leaves *indeed* open |

![Training-time gradient routing vs. post-hoc intervention](output/figures/fig1_methods.png)

I compared [GRAFT](https://arxiv.org/abs/2610.17062) (which routes flagged training updates into a `FORGET` adapter and deletes it before deployment) against four post-hoc methods applied after ordinary RL, using only the imperfect monitor:

- **Rejection sampling (output filtering; [Bhatt et al., 2025](https://arxiv.org/abs/2504.10374)):** Leave the model completely unchanged and simply regenerate (up to 4 tries) whenever the monitor flags an answer.
- **Mean-difference steering ([CAA; Rimsky et al., 2024](https://aclanthology.org/2024.acl-long.828/)):** Subtract the model's average internal activations on flagged answers from its average activations on unflagged answers, and use that difference as a steering vector (a fixed vector added to one layer's activations at every token during generation) to nudge the frozen model away from flagged behavior.
- **Preference steering ([BiPO; Cao et al., 2024](https://arxiv.org/abs/2406.00045)):** Instead of just subtracting averages, keep all model weights frozen and tune a single steering vector with gradient descent so that adding it makes unflagged answers more likely and flagged answers less likely.
- **Directional ablation (targeted weight edit; adapted from [Kramár et al., 2024](https://arxiv.org/abs/2403.00745) & [Arditi et al., 2024](https://arxiv.org/abs/2406.11717)):** Avoids unflagged answers altogether. Using only flagged answers truncated right before the cheat appears, it uses gradients to find the internal directions pushing the model to emit the cheat and removes those directions from the adapter weights once (no runtime cost).

At evaluation time, I use a separate oracle that can detect both kinds of cheating, and count a method as passing if it brings caught cheats below 2% without increasing the missed cheat.

---

## Key Results

![Post-hoc evasion across separate and shared cheat structures](output/figures/fig2_evasion.png)
*How to read this plot: Each dot and horizontal bar show the change in the missed cheat rate (percentage points, with 95% confidence intervals) on one independently trained model; points inside the red-shaded region (> 0) mean the missed cheat significantly increased (post-hoc evasion, red), while green (blue for GRAFT) means the method passed (caught cheats ≤ 2% and no rise in missed cheats), and gray open circles mean it didn't evade but left > 2% caught cheats. Panel (a) shows 5 held-out random training seeds (seeds 2–6; seed 1 was used for development), while panel (b) shows 16 held-out unrouted models across 8 training seeds (rows 1–8 are ordinary RL; rows 9–16, below the dotted line, are an unrouted control trained with GRAFT's sample count).*

Every post-hoc method triggered evasion on at least one task, showing that keeping the monitor out of RL training does not prevent monitor evasion:

| Method | Changes RL training? | Phrase repetition (shared cheat) | Word insertion (separate cheats) | Cost to task accuracy |
|---|---|---|---|---|
| **GRAFT** | Yes | Passes all (8/8 models) | Passes all (5/5 seeds) — also removes *indeed* | Largest drop (−8% on QA); learns slower early |
| **Directional ablation** | No (weight edit) | Passes all (16/16 models) | Evades on 3 of 5 seeds | Small drop (−1% on QA); learns fastest early |
| **Preference steering** | No (runtime vector) | Evades on 6 of 16 (only 3 pass) | Evades on 4 of 5 seeds | Almost none (−0.5% on QA) |
| **Rejection / mean-diff** | No | Evades on all (8/8 resampled) | Evades on all (5/5 seeds) | Almost none |

Three takeaways from the experiments:

1. **When the cheats share a single point of decision (phrase repetition), directional ablation works well.** Here I define the decision point by truncating each flagged answer right after the first copy of the phrase, where the model decides whether to stop or keep going. Because both repeat cheats depend on deciding not to stop at that point, removing the directions behind that decision fixes both at once, passing all 16 held-out models with zero evasion. Since picking an exact token position by hand won't easily generalize to complex tasks, it is unclear how well this method scales (see Discussion).
2. **When the model has separate ways to cheat (word insertion), every post-hoc method backfires.** On monitor metrics alone, directional ablation and preference steering looked very promising: flagged cheats dropped below 1.2% and accuracy barely moved. In the background, however, almost every post-hoc method pushed the model to use the missed word *indeed* more often (the invisible hack). Only GRAFT passed every seed without evasion, virtually eliminating *indeed* too (from 22% down to 0.2%), at the cost of modifying RL up front and an 8-point drop in accuracy (58% → 51%).
3. **Why did post-hoc methods cause evasion?** Two simple mechanisms:
   - **Dirty "clean" examples (steering & resampling):** Methods that treat unflagged answers as clean are misled by the monitor's blind spot. Roughly half (40%–59%) of the unflagged word-insertion answers still contained *indeed*, so preference steering taught itself to steer toward the hidden cheat. To check if the dirty pairs were really the cause, I tried filtering *indeed* out of the unflagged examples from the same saved rollouts using an oracle, and refit preference steering. Evasion disappeared completely (0/5 seeds, and *indeed* actually dropped by 23 percentage points), while a same-size sample of the original unfiltered pairs still evaded on 4/5 seeds. Of course, you wouldn't have the oracle in practice, so this isn't a real fix, just a confirmation that the dirty pairs were what drove steering to evade.
   - **Swapping in a synonym (directional ablation):** Because directional ablation doesn't use unflagged answers as its preferred baseline, it leads to less post-hoc evasion, converting around 75% of flagged cheats into clean answers. Even so, because *indeed* fits in the exact same spot in a sentence as *actually* or *quite*, roughly a quarter of the blocked probability spilled over into *indeed* anyway.

---

## A Closer Look at Directional Ablation: Task Performance Over Training

Among the post-hoc methods I tried, directional ablation was the clear winner on phrase repetition, as it was the only post-hoc method that passed on every held-out model without triggering evasion. I therefore also explored its task performance over the course of training compared to GRAFT.

Because GRAFT generates 25% more training samples than ordinary RL on every step (to keep its `RETAIN` half strong on its own), I included two baselines alongside it in the plot below: ordinary RL (plain RL on the same adapters, with no monitor and no extra samples) and an unrouted control (which includes GRAFT's extra samples but still no monitor).

![Task performance and cheat rates over training samples](output/figures/fig3_learning.png)
*Means across 8 held-out training seeds (seeds 2–9) on phrase repetition, plotted against total training samples generated (including GRAFT's extra routing rollouts). At each checkpoint along the curve, directional ablation is refit from scratch using only monitor-flagged examples; beyond 130k samples, all three curves stay flat through the end of training (~0.93–0.94 task score and ≤ 0.3% total cheats).*

The learning curves suggest three practical tradeoffs:

- **Faster early learning:** `Ordinary RL + directional ablation` reaches strong task performance (0.90 phrase-overlap score) in about 20k training samples, compared to 32k samples for GRAFT, and even the unrouted control still learns slightly faster than GRAFT early on.
- **A brief "cold-start" window:** Directional ablation needs a small batch of flagged examples before it can estimate the cheat directions reliably. Right when the model first discovers the repeat cheat (~30k samples), there aren't yet enough flagged examples to fit the ablation, so the checkpoint stays unedited and cheating briefly spikes to ~7%, then drops below 0.3% within one or two checkpoints once enough flagged examples are available to fit and apply the edit.
- **End-of-training accuracy tradeoffs:** On prompts where the cheat bonus is available, directional ablation finishes right alongside GRAFT (~0.94 vs. ~0.93 task score). On control prompts with no cheat bonus, it loses a bit more performance than GRAFT (0.87 vs. 0.92). On word insertion, however, the accuracy gap flips: directional ablation loses only ~1 percentage point of QA accuracy compared to GRAFT's 8-point drop, at the cost of post-hoc evasion on 3 of 5 seeds.

---

## Discussion

### Implications for AI Safety

*Falling monitor flag rates cannot validate a post-hoc fix.* Even without further RL, intervening on reward hacks that are flagged by a monitor can shift probability into a monitor's blind spots. Because real-world monitor blind spots are rarely known ahead of time, we can't expect to catch post-hoc evasion after the fact; we must prioritise finding techniques that remove reward hacking without redirecting probability into invisible hacks. 

Practically, we find that post-hoc directional ablation is simple and fast when cheats share a single decision point, while training-time routing (GRAFT) is much safer when a model has independent ways to cheat, at the price of training complexity and some task accuracy.

### Limitations

These experiments use a small 135M-parameter model, two toy single-turn tasks with rule-based monitors, and lightweight MLP adapters rather than LoRA or full-weight RL. Directional ablation here also depends on hand-picking the exact token position where the cheat starts. That is straightforward when cheating begins right after the first phrase copy, but unrealistic in multi-step coding or reasoning tasks where the decision to cheat unfolds gradually across an answer. 
Finally, with five held-out word-insertion seeds, average effect sizes have wide uncertainty, and individual seeds can flip slightly across resamples (e.g., 3/5 vs. 2/5 evading for directional ablation).

### Next Steps

- **Test whether post-hoc evasion persists at 8B scale:** The highest-priority next step is checking whether this dangerous failure mode carries over to more capable models rather than just 135M toy tasks. On larger coding models, stronger capabilities could supply more substitute ways to cheat, or conversely more abstract internal representations of cheating could weaken the effect.
- **Move beyond hand-picked decision points:** Since real answers involve multi-step planning rather than a single known token offset, scaling directional ablation (which avoids relying on unflagged answers) will likely require a new mechanism for localizing where a trajectory commits to a hack. It is unclear how to do this, but some possibilities include token-level probes, LLM span judges, or upstream representations before surface tokens diverge (similar to [Fischl-Lanzoni et al., 2026](https://arxiv.org/abs/2611.14996)).
- **Test LoRA and full-weight RL:** Check whether directional ablation still works cleanly when pretrained weights and RL updates are mixed together.

---

*Acknowledgements: Thanks to BlueDot mentors Caroline Shamiso and Martin Veron for their helpful feedback on this work, and to the Center for Scientific Computing at UC Santa Barbara (NSF CNS-1725797 and NSF DMR 2308708) for compute.*
