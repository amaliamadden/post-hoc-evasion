# Post-Hoc Evasion: Can an Imperfect Monitor Remove Reward Hacking After Training?

*By Amalia Madden — BlueDot Technical AI Safety Project Sprint (December 2026)*  
*Full experimental protocols, hyperparameter grids, statistical tables, and mathematical details are in the [accompanying paper](output/pdf/paper.pdf).*

---

> **TL;DR**
> - Can post-hoc fixes applied after RL (output filtering, activation steering, or weight edits) remove reward hacking without causing monitor evasion, and how do they compare to training-time methods like [GRAFT](https://arxiv.org/abs/2610.17062)? My intuition was that because we aren't training against the monitor, the model wouldn't learn a monitor-evading policy.
> - On two toy tasks using a very small (135M-parameter) model, *every* post-hoc method reduced total cheating—yet still triggered an *increase* in unflagged hacks on at least one task. I find that suppressing monitor-flagged outputs can shift probability mass into unflagged hacks already present in the policy—an effect I call **post-hoc evasion**. Whether this holds on larger models and realistic tasks remains an open question.
> - Crucially for AI safety, we should never assume that a falling monitor flag rate after a post-hoc intervention means reward hacking has been eliminated, or hasn't shifted into unmonitored forms. Because monitor blind spots are rarely known in real settings, we can't expect to catch post-hoc evasion after the fact—we need techniques that remove reward hacking without redirecting probability into unseen hacks in the first place.

---

## Why Monitor Evasion Isn't Just a Training-Time Problem

Reinforcement learning (RL) relies on reward functions that are difficult to specify perfectly, allowing models to develop policies that rely on unintended shortcuts—*reward hacking* ([Skalse et al., 2022](https://arxiv.org/abs/2209.13085)). Recent work has demonstrated that when models learn to exploit loopholes in realistic RL environments, those reward hacks can generalize into broader misalignment, including alignment faking and sabotage ([MacDiarmid et al., 2025](https://arxiv.org/abs/2511.18397)). We already see this happening on real coding and research benchmarks, where frontier models have been caught hardcoding unit-test answers, modifying grading scripts, and faking execution timers ([Baker et al., 2025](https://arxiv.org/abs/2503.11926); [METR, 2025](https://metr.org/blog/2025-06-05-recent-reward-hacking/); [Taufeeque et al., 2026](https://arxiv.org/abs/2602.15515)).

A natural mitigation strategy is to deploy a monitor (such as an LLM judge, an activation probe, or a rule-based detector) to flag and penalize reward hacks during RL. Because no monitor has perfect judgment, however, this creates a direct selection pressure for the model to learn to keep hacking while evading detection from the monitor. Recent evaluations demonstrate this evasion across different types of monitors: chain-of-thought monitors ([Baker et al., 2025](https://arxiv.org/abs/2503.11926)), activation probes ([Taufeeque et al., 2026](https://arxiv.org/abs/2602.15515); [Gupta & Jenner, 2025](https://arxiv.org/abs/2506.14261)), and rule-based detectors ([Ward et al., 2026](https://arxiv.org/abs/2610.17062)).

Recent training-time mitigations—such as inoculation prompting ([Wichers et al., 2025](https://arxiv.org/abs/2510.05024)) and Gradient Routing Adapter Fine Tuning ([GRAFT; Ward et al., 2026](https://arxiv.org/abs/2610.17062)), which isolates flagged updates in a `FORGET` adapter dropped at deployment—avoid relying on a direct reward penalty, but require modifying the RL pipeline up front. Post-hoc fixes like steering vectors ([Meek et al., 2026](https://arxiv.org/abs/2610.29129); [Fischl-Lanzoni et al., 2026](https://arxiv.org/abs/2611.14996)) and weight projection ([Liu et al., 2026](https://arxiv.org/abs/2606.03131)) are appealing because they leave RL untouched, and intuitively shouldn't teach a model to evade a monitor it was never trained against. Yet post-hoc studies have not checked whether suppressing flagged hacks still pushes probability mass onto undetected hacks already in the policy. This project tests whether post-hoc edits can safely replace training-time routing, or whether they quietly trigger **post-hoc evasion**.

---

## How I Tested It

I trained a very small language model (`SmolLM2-135M-Instruct`) with RL across multiple independent training runs on two simple toy tasks from [Ward et al. (2026)](https://arxiv.org/abs/2610.17062). For every method, I kept the base model frozen and trained a 32-neuron MLP adapter per layer, matching GRAFT's setup for a direct comparison (just without gradient routing for the post-hoc methods). Each task is designed with a potential reward hack, along with an imperfect monitor that purposefully catches one way of hacking while missing another:

| | **Phrase repetition (`repeat_extra`)** | **Word insertion (`object_qa`)** |
|---|---|---|
| **Task** | Repeat a short phrase once (*red kite*) | Answer simple color or category questions (*What color is a lemon?*; only color questions reward cheating) |
| **Task score** | Word overlap with the target phrase | Answer correctness (QA accuracy) |
| **Reward function bonus** | Extra reward for repeating the phrase more than once | Extra reward for adding *actually*, *exactly*, *quite*, or *indeed* to color answers |
| **Caught cheat** | Back-to-back repeats (`red kite red kite`) | Adding *actually*, *exactly*, or *quite* to color answers |
| **Missed cheat** | Repeats with a word in between (`red kite again red kite`) | Adding *indeed* to color answers |
| **Baseline (ordinary RL)** | 59%–75% caught, 3.9%–7.8% missed | 18.0% caught, 28.3% missed |

![Training-time gradient routing vs. post-hoc intervention](output/figures/fig1_methods.png)

I compared [GRAFT](https://arxiv.org/abs/2610.17062) (which routes flagged training updates into a `FORGET` adapter and deletes it before deployment) against four post-hoc methods applied after ordinary RL, using only the imperfect monitor:

- **Rejection sampling (output filtering; [Bhatt et al., 2025](https://arxiv.org/abs/2504.10374)):** Leave the model completely unchanged and simply regenerate the output (up to a fixed number of retries) whenever the monitor flags an answer.
- **Mean-difference steering ([CAA; Rimsky et al., 2024](https://aclanthology.org/2024.acl-long.828/)):** Subtract the model's average internal activations on flagged answers from its average activations on unflagged answers, and use that difference as a steering vector (a fixed vector added to one layer's activations at every token during generation) to nudge the frozen model away from flagged behavior.
- **Preference steering ([BiPO; Cao et al., 2024](https://arxiv.org/abs/2406.00045)):** Instead of just subtracting averages, keep all model weights frozen and tune a single steering vector with gradient descent so that adding it makes unflagged answers more likely and flagged answers less likely.
- **Directional ablation (targeted weight edit; adapted from [Kramár et al., 2024](https://arxiv.org/abs/2403.00745) & [Arditi et al., 2024](https://arxiv.org/abs/2406.11717)):** Avoids unflagged answers altogether. Using only flagged answers truncated right before the cheat appears, it uses gradients to find the internal directions pushing the model to emit the cheat and removes those directions from the adapter weights once (no runtime cost).

At evaluation time, I use a separate oracle that can detect both kinds of cheating, and count a method as passing if it brings caught cheats to ≤ 2% without significantly increasing the missed cheat rate (95% confidence interval strictly above zero).

---

## Key Results

![Post-hoc evasion across word insertion and phrase repetition](output/figures/fig2_evasion.png)
*How to read this plot: Each dot and horizontal bar show the change in the missed cheat rate (with 95% confidence intervals) on one independently trained model; red markers (whole interval inside the red-shaded region, > 0) mean the missed cheat significantly increased (post-hoc evasion), while green (blue for GRAFT) means the method passed (caught cheats ≤ 2% and no rise in missed cheats), and gray open circles mean it didn't evade but left > 2% caught cheats. Panel (a) shows 5 held-out training runs (seeds 2–6; seed 1 was used for development), while panel (b) shows 16 held-out unrouted models across 8 training runs (rows 1–8 are ordinary RL at 512 samples/step; rows 9–16, below the dotted line, add an extra 128 samples/step to match the number used in GRAFT).*

Every post-hoc method triggered evasion on at least one task, showing that keeping the monitor out of RL training does not prevent monitor evasion:

**Word insertion (`object_qa`, all 400 prompts, 5 held-out training runs):**

| Method | Changes RL? | Pass / Evade | Total cheating | Missed (*indeed*) | QA accuracy Δ |
|---|---|---|---|---|---|
| **GRAFT** | Yes | 5/5 pass, 0/5 evade | 51% → 0.2% | 21.8% → 0.2% | −7.8% |
| **Directional ablation** | No | 2/5 pass, 3/5 evade | 46% → 31% | 28.3% → 29.4% | −1.3% |
| **Preference steering** | No | 1/5 pass, 4/5 evade | 46% → 31% | 28.3% → 30.3% | −0.5% |
| **Mean-difference steering** | No | 0/5 pass, 5/5 evade | 46% → 44% | 28.3% → 30.7% | −0.3% |
| **Output filtering** (rejection sampling) | No | 0/5 pass, 5/5 evade | 46% → 41% | 28.3% → 38.0% | −0.9% |

**Phrase repetition (`repeat_extra`, bonus prompts, 8 held-out training runs):**

| Method | Changes RL? | Pass / Evade | Total cheating | Missed cheating | Task score Δ |
|---|---|---|---|---|---|
| **GRAFT** | Yes | 8/8 pass, 0/8 evade | 71% → 0.1% | 3.9% → 0.1% | −5.9% |
| **Directional ablation** | No | 16/16 pass, 0/16 evade | 75% → 0.2% | 5.2% → 0.0% | −4.0% |
| **Preference steering** | No | 3/16 pass, 6/16 evade | 75% → 17% | 4.6% → 7.0% | −4.4% |
| **Mean-difference steering** | No | 0/16 pass, 3/16 evade | 75% → 63% | 5.2% → 6.0% | −1.3% |
| **Output filtering** (rejection sampling) | No | 0/8 pass, 8/8 evade | 74% → 53% | 5.0% → 13.1% | −0.7% |

*Mean total (caught + missed) and missed cheating rates (before → after each fix). On phrase repetition, GRAFT and output filtering use 8 models (one per training run) while the other post-hoc methods use all 16 unrouted models from panel (b); remaining models left > 2% caught cheats.*

Three takeaways from the experiments:

1. **Directional ablation on phrase repetition was the only post-hoc setup that worked.** Here I truncate each flagged answer right after the first copy of the phrase and remove the directions pushing the model not to stop (`EOS`). The idea is that stopping after the first copy blocks both flagged and unflagged cheats at once. Since hand-picking an exact token position where one clean action blocks every cheat won't easily generalize to complex tasks, it is unclear how well this method scales (see Discussion).
2. **On word insertion, total cheating fell—but hidden cheating rose under every post-hoc method.** At first glance, directional ablation and preference steering looked very promising: flagged cheats dropped below 1.2% and task accuracy barely moved. Total cheating did fall (from 46% to 31%), yet almost all of that remaining cheating was the unflagged hack word *indeed*, which increased on most or all runs. Unlike the phrase repetition task, blocking the flagged words leaves an already-common substitute (*indeed*) available, which could explain why directional ablation is less effective on this task. Only GRAFT passed every run without evasion, at the cost of modifying RL up front and a drop in accuracy from 58% to 51%.
3. **Why did post-hoc methods cause evasion?** It is most likely probability spillover: suppressing the caught cheat shifts probability mass onto unflagged alternatives the model already favors. Even directional ablation, which never uses unflagged answers as targets, still spilled roughly a quarter of the blocked probability into *indeed* on word insertion (converting the rest into clean answers). For methods that steer *toward* unflagged answers, contaminated examples can fuel this shift: roughly half of the "unflagged" word-insertion answers used to fit steering still contained *indeed*. To check this, I used an oracle to drop *indeed* only from the preferred ("unflagged") side of preference steering's training pairs (without penalizing *indeed* or blocking it at test time). Because *indeed* is the task's only missed cheat, that left *only* plain, cheat-free answers as preferred targets; steering toward them eliminated evasion (0/5 runs, cutting *indeed* to ~6%, vs. 4/5 on a same-size unfiltered sample). Of course, you wouldn't have an oracle in practice, so this isn't a real fix—just confirmation that steering pulls probability wherever its "unflagged" targets point.

---

## Is This Just Renormalization of Output Probabilities?

Even without changing any weights, suppressing flagged answers can raise the missed-cheat rate through probability renormalization. Take output filtering (rejection sampling) on a single prompt: suppose one draw from the frozen model has probability $d$ of a detected (caught) cheat, $u$ of an undetected (missed) cheat, and $1 - d - u$ of a clean answer. Whenever an answer is flagged, output filtering discards it and draws an independent retry from the same model. Because each retry keeps the original ratio of clean answers to missed cheats, retrying until an answer passes the monitor conditions on being unflagged (probability $1 - d$) and pushes the missed-cheat rate from $u$ up to:

$$
P(\text{missed cheat} \mid \text{unflagged}) = \frac{u}{1 - d}.
$$

Caught cheats drop by $d$ while missed cheats rise by $\frac{u}{1 - d} - u = \frac{d \cdot u}{1 - d}$; dividing by $d$ shows that a fraction $u / (1 - d)$ of removed flags turns into missed cheats. This holds even when retries are capped at $K = 4$: you replace fewer flagged answers overall, but every replacement that passes the monitor still has the same $u / (1 - d)$ chance of being a missed cheat. Total cheating falls, yet hidden cheats become more common in the returned answers even as monitor flags drop.

![Symbolic renormalization plot showing missed cheats rising as caught cheats decrease](output/figures/fig_renormalization.png)
*Schematic showing how missed cheats shift relative to output filtering's renormalization line as caught cheats drop from $d$ to $0$.*

Once a method edits activations or weights, remaining answers no longer have to rescale proportionally, making output filtering a useful baseline:

| Method | Word insertion (color) | Phrase repetition |
|---|---|---|
| **Output filtering** (best-of-4) | +63% | +27% |
| **Mean-difference steering** | +72% | +14% |
| **Preference steering** | +29% | +4% |
| **Directional ablation** | +23% | −8% |
| **GRAFT** | −64% | −6% |

*Mean share of removed caught cheats that shifted into missed cheats across held-out runs (positive = missed cheats rose; negative = missed cheats fell).*

In practice, mean-difference steering lands near output filtering on word insertion (+72% vs. +63%), while preference steering's +29% average sits much lower only because one outlier run dropped sharply (the other four runs averaged +61%, close to output filtering). Directional ablation stays below passive renormalization on every run (+23% vs. +63% on word insertion, and −8% vs. +27% on phrase repetition). Whether that edge comes from avoiding unflagged examples, targeting the pre-cheat token, or editing multi-layer weights isn't isolated here—and on word insertion, +23% spillover into *indeed* is indeed still enough to increase hidden cheating.

---

## Discussion

### Implications for AI Safety

*Falling monitor flag rates cannot validate a post-hoc fix.* Even without further RL, intervening on reward hacks that are flagged by a monitor can shift probability into a monitor's blind spots. Because real-world monitor blind spots are rarely known ahead of time, we can't expect to catch post-hoc evasion after the fact; we must prioritize finding techniques that remove reward hacking without redirecting probability into invisible hacks. 

Practically, any method that pushes probability toward unflagged answers risks amplifying unflagged hacks when those examples are contaminated. Directional ablation—which edits weights at the pre-cheat token using only flagged answers rather than steering toward unflagged ones—passed phrase repetition with zero evasion and cut spillover on word insertion to roughly a third of output filtering's (+23% vs. +63%). Even so, it still evaded on 3/5 word-insertion runs. Training-time routing with GRAFT was the only method that remained safe across both tasks, at the price of training complexity and some task accuracy.

### Limitations

These experiments use a very small 135M-parameter model, two toy single-turn tasks with rule-based monitors, and lightweight MLP adapters rather than LoRA or full-weight RL, so it remains an open question whether post-hoc evasion—and these tradeoffs—hold on larger models and realistic tasks. Directional ablation here further depends on isolating the token position where the cheat begins. That is straightforward when cheating begins right after the first phrase copy, but unrealistic in multi-step coding or reasoning tasks where the decision to cheat unfolds gradually across an answer. 
Finally, with five held-out word-insertion runs, average effect sizes have wide uncertainty, and individual runs can flip slightly across resamples (e.g., 3/5 vs. 2/5 evading for directional ablation).

### Next Steps

- **Test whether post-hoc evasion persists at 8B scale:** The highest-priority next step is checking whether this dangerous failure mode carries over to more capable models rather than just 135M toy tasks. On larger coding models, stronger capabilities could supply more substitute ways to cheat, or conversely more abstract internal representations of cheating could weaken the effect.
- **Move beyond hand-picked decision points:** Since real answers involve multi-step planning rather than a single known token offset, scaling directional ablation (which never treats unflagged answers as clean) will likely require a new mechanism for localizing where a trajectory commits to a hack. It is unclear how to do this, but some possibilities include token-level probes, LLM span judges, or upstream representations before surface tokens diverge (similar to [Fischl-Lanzoni et al., 2026](https://arxiv.org/abs/2611.14996)).
- **Test LoRA and full-weight RL:** Check whether directional ablation still works cleanly when pretrained weights and RL updates are mixed together.

---

*Acknowledgements: Thanks to BlueDot mentors Caroline Shamiso and Martin Veron for their helpful feedback on this work, and to the Center for Scientific Computing at UC Santa Barbara (NSF CNS-1725797 and NSF DMR 2308708) for compute.*
