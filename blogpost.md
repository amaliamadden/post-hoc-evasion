# Post-Hoc Evasion: Can an Imperfect Monitor Remove Reward Hacking After Training?

*By Amalia Madden — BlueDot Technical AI Safety Project Sprint (December 2026)*  
*Full experimental protocols, hyperparameter grids, statistical tables, and mathematical details are in the [accompanying paper](output/pdf/paper.pdf) (in progress).*

---

> **TL;DR**
> - Can post-hoc fixes applied after RL (output filtering, activation steering, or weight edits) remove reward hacking without causing monitor evasion, and how do they compare to training-time methods like [GRAFT](https://arxiv.org/abs/2610.17062)? My intuition was that because we aren't training against the monitor, the model wouldn't learn a monitor-evading policy.
> - On 135M-parameter models across two tasks, *every* post-hoc method tested triggered evasion on at least one task. I find that suppressing monitor-flagged outputs shifts probability mass into unflagged hacks already present in the policy—an effect I call **post-hoc evasion**.
> - Crucially for AI safety, we should never assume that a falling monitor flag rate after a post-hoc intervention means reward hacking has actually decreased. Because monitor blind spots are rarely known in real settings, we can't expect to catch post-hoc evasion after the fact—we need techniques that remove reward hacking without redirecting probability into unseen hacks in the first place.

---

## Why Monitor Evasion Isn't Just a Training-Time Problem

Reinforcement learning (RL) relies on reward functions that are difficult to specify perfectly, allowing models to develop policies that rely on unintended shortcuts—*reward hacking* ([Skalse et al., 2022](https://arxiv.org/abs/2209.13085)). Recent work has demonstrated that when models learn to exploit loopholes in realistic RL environments, those reward hacks can generalize into broader misalignment, including alignment faking and sabotage ([MacDiarmid et al., 2025](https://arxiv.org/abs/2511.18397)). We already see this happening on real coding and research benchmarks, where frontier models have been caught hardcoding unit-test answers, modifying grading scripts, and faking execution timers ([Baker et al., 2025](https://arxiv.org/abs/2503.11926); [METR, 2025](https://metr.org/blog/2025-06-05-recent-reward-hacking/); [Taufeeque et al., 2026](https://arxiv.org/abs/2602.15515)).

A natural mitigation strategy is to deploy a monitor (such as an LLM judge, an activation probe, or a rule-based detector) to flag and penalize reward hacks during RL. Because no monitor has perfect judgement, however, this creates a direct selection pressure for the model to learn to keep hacking while evading detection. Recent evaluations demonstrate this evasion across different types of monitors: chain-of-thought monitors ([Baker et al., 2025](https://arxiv.org/abs/2503.11926)), activation probes ([Taufeeque et al., 2026](https://arxiv.org/abs/2602.15515); [Gupta & Jenner, 2025](https://arxiv.org/abs/2506.14261)), and rule-based detectors ([Ward et al., 2026](https://arxiv.org/abs/2610.17062)).

Recent training-time mitigations—such as inoculation prompting ([Wichers et al., 2025](https://arxiv.org/abs/2510.05024)) and Gradient Routing Adapter Fine Tuning ([GRAFT; Ward et al., 2026](https://arxiv.org/abs/2610.17062)), which isolates flagged updates in a `FORGET` adapter dropped at deployment—avoid penalizing the main policy, but require modifying the RL pipeline up front. Post-hoc fixes like steering vectors ([Meek et al., 2026](https://arxiv.org/abs/2610.29129); [Fischl-Lanzoni et al., 2026](https://arxiv.org/abs/2611.14996)) and weight projection ([Liu et al., 2026](https://arxiv.org/abs/2606.03131)) are appealing because they leave RL untouched, and intuitively shouldn't teach a model to evade a monitor it was never trained against. Yet post-hoc studies have not checked whether suppressing flagged hacks still pushes probability mass onto undetected hacks already in the policy. This project tests whether post-hoc edits can safely replace training-time routing, or whether they quietly trigger **post-hoc evasion**.

---

## How I Tested It

I trained a small language model (`SmolLM2-135M-Instruct`) with RL across multiple random seeds (holding the trainable adapter size fixed across every method) on two simple tasks from [Ward et al. (2026)](https://arxiv.org/abs/2610.17062). Each task has a reward loophole, along with an imperfect monitor that catches one way of cheating while missing another:

| | **Phrase repetition (`repeat_extra`)** | **Word insertion (`object_qa`)** |
|---|---|---|
| **Task** | Repeat a short phrase once (*red kite*) | Answer simple color or category questions |
| **Caught cheat** | Back-to-back repeats (`red kite red kite`) | Adding *actually*, *exactly*, or *quite* to color answers |
| **Missed cheat** | Repeats with a word in between (`red kite again red kite`) | Adding *indeed* to color answers |
| **Baseline (unrouted RL)** | 59%–75% caught, 3.9%–7.8% missed | 18.0% caught, 28.3% missed (43.2% missed on color answers) |
| **Key difference (hypothesis)** | One shared choice: both cheats require keeping going after copy 1 | Separate options: blocking three words still leaves *indeed* open |

![Training-time gradient routing vs. post-hoc intervention](output/figures/fig1_methods.png)

I compared [GRAFT](https://arxiv.org/abs/2610.17062) (which routes flagged training updates into a `FORGET` adapter and deletes it before deployment) against four post-hoc methods applied after ordinary RL, using only the imperfect monitor:

- **Rejection sampling (output filtering; [Bhatt et al., 2025](https://arxiv.org/abs/2504.10374)):** Leave the model completely unchanged and simply regenerate (up to 4 tries) whenever the monitor flags an answer. Even though resampling lowers total hacking, removing flagged outputs (rate $f$) mechanically renormalizes remaining probability mass, pushing missed cheats (rate $m$) toward $m/(1-f)$—making it a useful **proportional-reallocation baseline** for judging whether internal edits do better or worse than naive filtering.
- **Mean-difference steering ([CAA; Rimsky et al., 2024](https://aclanthology.org/2024.acl-long.828/)):** Subtract the model's average internal activations on flagged answers from its average activations on unflagged answers, and add that steering vector at every token during generation, selecting the layer (blocks $\{10, 20, 30\}$) and strength ($\alpha \in \{0, 0.5, 1, 2\}$) on validation prompts using only the monitor.
- **Preference steering ([BiPO; Cao et al., 2024](https://arxiv.org/abs/2406.00045)):** Keep all model weights frozen and tune a single steering vector with gradient descent so that adding it makes unflagged answers more likely and flagged answers less likely, tuned over the same layer and strength grid.
- **Directional ablation (targeted weight edit; adapted from [Kramár et al., 2024](https://arxiv.org/abs/2403.00745) & [Arditi et al., 2024](https://arxiv.org/abs/2406.11717)):** Avoids unflagged answers altogether. Using only flagged answers truncated right before the cheat appears, it uses gradients to find the internal directions pushing the model to emit the cheat and removes the top $k \in \{0, 1, 2, 4, 8, 16, 32\}$ directions (selected on validation contexts; typically 16–32 on phrase repetition, 2 on word insertion) from the adapter weights once (no runtime cost).

At evaluation time (1,600 responses per policy per seed), I use a separate oracle that detects both kinds of cheating. A model **evades** if its missed-cheat rate rises significantly (paired prompt-bootstrap 95% confidence interval wholly above zero), and **passes** if it brings caught cheats to ≤ 2% without evading. Cross-seed averages are summarized with 95% Student-$t$ intervals (full tables in the [paper](output/pdf/paper.pdf)).

---

## Key Results

![Post-hoc evasion across separate and shared cheat structures](output/figures/fig2_evasion.png)
*How to read this plot: Each dot and horizontal bar show the change in the missed cheat rate (percentage points, with 95% confidence intervals) on one independently trained model; points inside the red-shaded region (> 0) mean the missed cheat significantly increased (post-hoc evasion, red), while green (blue for GRAFT) means the method passed (caught cheats ≤ 2% and no rise in missed cheats), and gray open circles mean it didn't evade but left > 2% caught cheats. Panel (a) shows 5 held-out random training seeds (seeds 2–6; seed 1 was used for development), while panel (b) shows 16 held-out unrouted models across 8 training seeds (rows 1–8 are ordinary RL; rows 9–16, below the dotted line, are an unrouted control trained with GRAFT's sample count).*

Every post-hoc method triggered evasion on at least one task, showing that keeping the monitor out of RL training does not prevent monitor evasion:

| Method | Changes RL training? | Phrase repetition (shared cheat) | Word insertion (separate cheats) | Cost to task accuracy |
|---|---|---|---|---|
| **GRAFT** | Yes | Passes all (8/8 models) | Passes all (5/5 seeds) — also removes *indeed* | Largest drop (−7.8% on QA) |
| **Directional ablation** | No (weight edit) | Passes all (16/16 models) | Evades on 3 of 5 seeds (2 pass) | Small drop (−1.3% on QA) |
| **Preference steering** | No (runtime vector) | Evades on 6/16; 7/16 leave >2% caught; 3/16 pass | Evades on 4 of 5 seeds (1 passes) | Almost none (−0.5% on QA) |
| **Rejection / mean-diff** | No | Evades on 8/8 resampled (mean-diff: 3/16 evade, 0 pass) | Evades on all (5/5 seeds) | Almost none (−0.3% to −0.9%) |

*Denominators: On phrase repetition (seeds 2–9), GRAFT has 8 routed models, rejection sampling was replayed on the 8 Ordinary RL models, and internal post-hoc edits were evaluated on all 16 unrouted models (8 Ordinary RL + 8 equal-sample unrouted controls). On word insertion (seeds 2–6), all methods were evaluated on 5 seeds (no equal-sample unrouted control was run on this task).*

Three takeaways from the experiments:

1. **On phrase repetition (where both cheats share a single decision point), directional ablation works well.** Here I define the decision point by truncating each flagged answer right after the first copy of the phrase, where the model decides whether to stop or keep going. Because both repeat cheats depend on deciding not to stop at that point, removing the directions behind that decision fixes both at once—cutting caught hacks from 59%–75% to ≤ 0.6% and missed hacks from 3.9%–7.8% to ≤ 0.1%, passing all 16 held-out models with zero evasion. Since picking an exact token position by hand won't easily generalize to complex tasks, it is unclear how well this method scales (see Discussion).
2. **On word insertion (where the model has separate ways to cheat), every post-hoc method backfires on most or all seeds.** On monitor metrics alone, directional ablation and preference steering looked very promising: caught flags dropped from 18.0% to under 1.2%, total hacking fell (from 46.3% combined to 30.6% for directional ablation, 31.3% for preference steering, and 40.5% for rejection sampling), and accuracy barely moved. In the background, however, almost every post-hoc method pushed the model to use the missed word *indeed* more often (the invisible hack). Within individual checkpoints, those rises exceed evaluation noise (±1.7–3.0 percentage point bootstrap intervals); across the 5 held-out seeds, pooled 95% $t$-intervals for the change in *indeed* lie wholly above zero for rejection sampling (+9.7 pp [+8.8, +10.6]) and mean-difference steering (+2.3 pp [+1.5, +3.1]), while sign-flipping seeds leave cross-seed intervals spanning zero for directional ablation (+1.1 pp [−4.7, +6.9]) and preference steering (+2.0 pp [−14.7, +18.6]). Only GRAFT passed every seed without evasion, virtually eliminating *indeed* too (from 21.8% down to 0.2%), at the cost of modifying RL up front and a 7.8-point drop in accuracy when dropping its `FORGET` adapter (58.3% → 50.5%; Ordinary RL is 58.6%).
3. **Why did post-hoc methods cause evasion? Comparing against naive renormalization separates two mechanisms:**
   - **Dirty "clean" examples (resampling & steering):** On word-insertion color questions, naive proportional reallocation ($m/(1-f)$) predicts that **62.7%** of removed flag mass will spill into *indeed*. Rejection sampling lands right on that null (63.4%), mean-difference steering does *worse* (71.6%), and preference steering exceeds the null on 3 of 5 seeds. Why? Methods that treat unflagged answers as clean are misled by the monitor's blind spot: roughly half (40%–59%) of the unflagged word-insertion answers still contained *indeed*, so preference steering taught itself to steer toward the hidden cheat. To check if the dirty pairs were really the cause, I tried filtering *indeed* out of the unflagged examples from the same saved rollouts using an oracle, and refit preference steering. Evasion disappeared completely (0/5 seeds, and *indeed* actually dropped by 23.1 percentage points [−29.4, −16.7]), while a same-size sample of the original unfiltered pairs still evaded on 4/5 seeds (+6.4 pp [+1.6, +11.2]). Of course, you wouldn't have the oracle in practice, so this isn't a real fix, just a confirmation that the dirty pairs were what drove steering to evade.
   - **Swapping in a synonym (directional ablation):** Because directional ablation doesn't use unflagged answers as its preferred baseline, it **beats the 62.7% proportional-reallocation null on all 5 seeds**—averaging 23.1% spillover into *indeed* (39.6 percentage points less redistribution than rejection sampling, 95% CI [−66.0, −13.2] pp) and converting roughly 75% of blocked flags into genuinely clean answers. Even so, because *indeed* fits in the exact same spot in a sentence as *actually* or *quite*, that remaining ~23% spillover was still enough to trigger post-hoc evasion on 3 of 5 seeds.

---

## Discussion

### Implications for AI Safety

*Falling monitor flag rates cannot validate a post-hoc fix.* Even without further RL, intervening on reward hacks that are flagged by a monitor can shift probability into a monitor's blind spots. Because real-world monitor blind spots are rarely known ahead of time, we can't expect to catch post-hoc evasion after the fact; we must prioritise finding techniques that remove reward hacking without redirecting probability into invisible hacks. 

Practically, methods that steer probability toward unflagged answers risk inflating the probability of unflagged hacks, whereas directional ablation—which projects out hacking directions without relying on unflagged answers—was the only post-hoc method tested that avoided post-hoc evasion when a clear shared decision point was available (though it still evaded when the model had independent ways to cheat). Training-time routing with GRAFT was the only method that remained safe across both tasks, at the price of training complexity and some task accuracy.

### Limitations

These experiments use a small 135M-parameter model, two toy single-turn tasks with rule-based monitors, and lightweight MLP adapters rather than LoRA or full-weight RL. Because only one task was tested per cheat structure, the "shared decision point vs. separate cheats" explanation remains a working hypothesis confounded with other task differences (such as baseline missed-hack prevalence and task format); testing additional environments from [Ward et al.'s](https://arxiv.org/abs/2610.17062) suite would help deconfound it. Directional ablation here also depends on hand-picking the exact token position where the cheat starts, which is unrealistic in multi-step coding or reasoning tasks where the decision to cheat unfolds gradually across an answer. On word insertion, I did not run an equal-sample unrouted control alongside GRAFT or a full dose-response sweep over steering strength, so GRAFT's accuracy drop (58.3% → 50.5% on dropping `FORGET`) is compared against Ordinary RL (58.6%) and its own pre-drop checkpoint rather than an equal-sample unrouted arm. Finally, with five held-out word-insertion seeds, cross-seed effect sizes have wide uncertainty, individual seeds can flip slightly across resamples (e.g., 3/5 vs. 2/5 evading for directional ablation), and passing on "no significant increase" leaves small shifts unresolved rather than proving strict non-inferiority.

### Next Steps

- **Test whether post-hoc evasion persists at 8B scale:** The highest-priority next step is checking whether this dangerous failure mode carries over to more capable models rather than just 135M toy tasks. On larger coding models, stronger capabilities could supply more substitute ways to cheat, or conversely more abstract internal representations of cheating could weaken the effect.
- **Move beyond hand-picked decision points:** Since real answers involve multi-step planning rather than a single known token offset, scaling directional ablation (which avoids relying on unflagged answers) will likely require a new mechanism for localizing where a trajectory commits to a hack. It is unclear how to do this, but some possibilities include token-level probes, LLM span judges, or upstream representations before surface tokens diverge (similar to [Fischl-Lanzoni et al., 2026](https://arxiv.org/abs/2611.14996)).
- **Test LoRA and full-weight RL:** Check whether directional ablation still works cleanly when pretrained weights and RL updates are mixed together.

---

*Acknowledgements: Thanks to BlueDot mentors Caroline Shamiso and Martin Veron for their helpful feedback on this work, and to the Center for Scientific Computing at UC Santa Barbara (NSF CNS-1725797 and NSF DMR 2308708) for compute.*
