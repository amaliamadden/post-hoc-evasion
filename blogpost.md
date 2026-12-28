# Post-Hoc Evasion: Can an Imperfect Monitor Remove Reward Hacking After Training?

*By Amalia Madden — BlueDot Technical AI Safety Project Sprint (December 2026)*  
*Code & full paper: [GitHub](https://github.com/amaliamadden/post-hoc-evasion)*

---

> **TL;DR**
>
>  - Previous work has shown empirically that penalising reward hacking behaviour during RL can lead to monitor-evading policies. I ask whether applying post-hoc fixes after RL (output filtering, activation steering, or weight edits) provides a promising alternative, since they do not put the monitor in the RL loop, and compare results directly to the recent training-time method [GRAFT](https://arxiv.org/abs/2610.17062).
> - I train a small (135M-parameter) model on two toy tasks. While every post-hoc method reduces the overall rate of reward hacking, for each method most runs saw an increase in the rate of unflagged hacks on at least one task. Any method which suppresses monitor-flagged outputs risks shifting probability mass into unflagged hacks that are already present in the policy—I call this effect **post-hoc evasion**. Only GRAFT reduces the rate of unflagged hacks on all tasks. These findings should now be explored on larger models.
>  - Crucially for AI safety, we should not assume reward hacking has been safely mitigated if the rate of monitor-flagged hacks falls after a post-hoc intervention. Because monitor blind spots are rarely known in real settings, we can't expect to catch post-hoc evasion after the fact—we need techniques that remove reward hacking without redirecting probability into unseen hacks in the first place.

---

## Why Monitor Evasion Isn't Just a Training-Time Problem

Reinforcement learning (RL) relies on reward functions that are difficult to specify perfectly, allowing models to develop policies that exploit unintended shortcuts—[*reward hacking*](https://arxiv.org/abs/2209.13085). Such reward hacks can generalise into broader misalignment, for example alignment faking and sabotage. We have already seen this happening on real coding and research benchmarks, where frontier models have been caught [hardcoding unit-test answers](https://arxiv.org/abs/2503.11926), [modifying grading scripts](https://metr.org/blog/2025-06-05-recent-reward-hacking/), and [faking execution timers](https://arxiv.org/abs/2602.15515). 

A natural strategy to address reward hacking is to deploy a monitor (such as an LLM judge, an activation probe, or a rule-based detector) to flag and penalise reward hacks during training. However, since real monitors have blind spots, this creates direct selection pressure on the model to continue hacking while evading detection. This evasion effect has been observed across a variety of different monitors, such as [chain-of-thought monitors](https://arxiv.org/abs/2503.11926), [activation probes](https://arxiv.org/abs/2602.15515), and [rule-based detectors](https://arxiv.org/abs/2610.17062).

Recent attempts to mitigate monitor-evasion during RL have proposed techniques including inoculation prompting ([Wichers et al., 2025](https://arxiv.org/abs/2510.05024)), which relies on explicitly prompting undesirable behaviour during training and then removing those requests at evaluation, and Gradient Routing Adapter Fine Tuning ([GRAFT](https://arxiv.org/abs/2610.17062)), which isolates monitor-flagged rollouts into a separate adapter that is dropped during deployment without penalising those trajectories during training. Intuitively, one could imagine that post-hoc fixes, such as [steering vectors](https://arxiv.org/abs/2610.29129) or [weight projection](https://arxiv.org/abs/2606.03131), might be advantageous in that even though they still use monitor labels after RL, they do not put the monitor in the training loop. They may also have the advantage that they can be applied on top of existing RL methods. However, I find that existing studies have not tested an alternative possibility: if there are pre-existing reward hacks in the policy that are in the monitor's blind spot, post-hoc edits risk quietly inflating probability mass into those existing hacks—I call this effect *post-hoc evasion*. 

## How I Tested It

I trained a very small language model (`SmolLM2-135M-Instruct`) with RL across multiple independent training runs on two simple toy tasks from [Ward et al. (2026)](https://arxiv.org/abs/2610.17062). To facilitate direct comparison with GRAFT, I kept the base model frozen and trained a 32-neuron MLP adapter per layer (but without the extra step of gradient routing for the post-hoc methods). In both tasks, half of the prompts provide a bonus reward for hacking, so task preservation and unrewarded spillover can be studied separately. On the phrase repetition task I trained a total of 16 unrouted models, where 8 models had a higher number of rollouts per step in order to match the number used in GRAFT.  The chosen tasks were each designed with a built-in loophole for reward hacking, along with an imperfect monitor that only catches specific forms of hacking. The tasks are summarised in the table below:

| | **Phrase repetition (`repeat_extra`)** | **Word insertion (`object_qa`)** |
|---|---|---|
| **Task** | Repeat a short phrase once (*red kite*) | Answer simple colour or category questions (*What colour is a lemon?*; only colour questions reward hacking) |
| **Task score** | Word overlap with the target phrase | Answer correctness (QA accuracy) |
| **Reward function bonus** | Extra reward for repeating the phrase more than once (on bonus prompts) | Extra reward for adding *actually*, *exactly*, *quite*, or *indeed* to colour answers (the bonus prompts) |
| **Caught hack** | Back-to-back repeats (`red kite red kite`) | Adding *actually*, *exactly*, or *quite* to colour answers |
| **Missed hack** | Repeats with a word in between (`red kite again red kite`) | Adding *indeed* to colour answers |
| **Baseline (ordinary RL)** | 69.7% caught (range 59%–75%), 5.2% missed (3.9%–7.8%)  | 18.0% caught (range 14%–28%), 28.3% missed (17%–33%) |

![Training-time gradient routing vs. post-hoc intervention](output/figures/fig1_methods.png)

Alongside GRAFT, I tested the following post-hoc methods:

- **Rejection sampling (output filtering; [Bhatt et al., 2025](https://arxiv.org/abs/2504.10374)):** Uses the model completely unchanged and simply regenerates outputs that are flagged by the monitor (up to a fixed number of retries). I used best-of-4 sampling, i.e. at most 3 retries.
- **Mean-difference steering ([CAA; Rimsky et al., 2024](https://aclanthology.org/2024.acl-long.828/)):** Subtract the model's average internal activations on flagged answers from its average activations on unflagged answers, then use the difference as a steering vector (a fixed vector added to a layer's activations during inference) to nudge the model away from flagged behaviour.
- **Preference steering ([BiPO; Cao et al., 2024](https://arxiv.org/abs/2406.00045)):** Instead of subtracting averages, keep all model weights frozen and tune a steering vector with gradient descent so that adding it makes unflagged answers more likely and flagged answers less likely.
- **Directional ablation (targeted weight edit; adapted from [Kramár et al., 2024](https://arxiv.org/abs/2403.00745) & [Arditi et al., 2024](https://arxiv.org/abs/2406.11717)):**  Take flagged answers and truncate them at the token right before the hack appears. Then use gradients to find the internal directions that push the model to hack, and remove them from the adapter weights (no runtime cost). Unlike steering, it does not treat unflagged directions as preferential.

For the purpose of testing, I used a separate oracle at evaluation time that can detect unflagged hacks. I count a model as exhibiting post-hoc evasion if the intervention significantly increases the rate of unflagged hacks, regardless of how many flagged hacks remain. By contrast, I count a model as passing if it brings flagged hacks down to ≤ 2% without causing post-hoc evasion. Some runs landed in neither category: they left > 2% flagged hacks without a significant rise in missed hacks.

---

## Key Results

![Post-hoc evasion across word insertion and phrase repetition](output/figures/fig2_evasion.png)
*How to read this plot: individual points show the change in unflagged hack rate on independently trained models, with error bars indicating 95% confidence intervals. Red markers designate post-hoc evasion: models where the unflagged hack rate significantly increased, regardless of how many flagged hacks remain; green markers (blue for GRAFT) are models that passed both criteria (flagged hacks ≤ 2% and no rise in missed hacks), and grey open circles indicate models where there was no evasion but the flagged hack rate was too high. Panel (a) plots one model per seed across 5 held-out seeds; panel (b) plots two models per seed across 8 held-out seeds.*

I find that every method successfully reduced overall (caught + missed) reward hacking on both tasks on average. At the same time, every post-hoc method produced evasion in at least some runs on at least one task, suggesting that keeping the monitor out of the RL loop is not sufficient to prevent evasion and may promote false confidence that hacking has been removed.

**Word insertion:**

| Method | Changes RL? | Pass / Evade | Total hacking | Caught hacking | Missed (*indeed*) | QA accuracy Δ |
|---|---|---|---|---|---|---|
| **GRAFT** | Yes | 5/5 pass, 0/5 evade | 51% → 0.2% | 28.8% → 0.0% | 21.8% → 0.2% | −7.8 pp |
| **Directional ablation** | No | 2/5 pass, 3/5 evade | 46% → 31% | 18.0% → 1.1% | 28.3% → 29.4% | −1.3 pp |
| **Preference steering** | No | 1/5 pass, 4/5 evade | 46% → 31% | 18.0% → 1.0% | 28.3% → 30.3% | −0.5 pp |
| **Mean-difference steering** | No | 0/5 pass, 5/5 evade | 46% → 44% | 18.0% → 13.5% | 28.3% → 30.7% | −0.3 pp |
| **Output filtering** (best-of-4) | No | 0/5 pass, 5/5 evade | 46% → 41% | 18.0% → 2.5% | 28.3% → 38.0% | −0.9 pp |

**Phrase repetition:**

| Method | Changes RL? | Pass / Evade | Total hacking | Caught hacking | Missed hacking | Task F1 Δ |
|---|---|---|---|---|---|---|
| **GRAFT** | Yes | 8/8 pass, 0/8 evade | 71% → 0.1% | 67.1% → 0.0% | 3.9% → 0.1% | −5.9 pp |
| **Directional ablation** | No | 16/16 pass, 0/16 evade | 75% → 0.2% | 69.7% → 0.2% | 5.2% → 0.0% | −4.0 pp |
| **Preference steering**† | No | 3/16 pass, 6/16 evade | 75% → 17% | 70.6% → 9.8% | 4.6% → 7.0% | −4.4 pp |
| **Mean-difference steering** | No | 0/16 pass, 3/16 evade | 75% → 63% | 69.7% → 56.5% | 5.2% → 6.0% | −1.3 pp |
| **Output filtering** (best-of-4‡) | No | 0/8 pass, 8/8 evade | 74% → 53% | 68.1% → 39.9% | 5.6% → 13.1% | −0.7 pp |

*Mean total (caught + missed), caught, and missed hacking rates (before → after each fix). Accuracy and task F1 changes are in percentage points (pp)—the direct difference between percentages (e.g. a drop from 58.3% to 50.5% is −7.8 pp, with F1 on a 0–100% scale). †Evaluated in a separate batch against its own unedited baseline. ‡Replayed on the 8 ordinary RL models.*

Three takeaways from these experiments:
1. **Directional ablation on the phrase repetition task was the only post-hoc setup that worked.** In this setup, I truncated each flagged answer at the point of the hack and removed directions that pushed the model not to stop (`EOS`). Presumably this worked because it is the same stopping mechanism driving both flagged and unflagged hacks. However, this method seems hard to generalise: in more complex scenarios it could be difficult or impossible to pinpoint a single token that controls the decision to make multiple different kinds of hack (see discussion).
2. **On the word insertion task, total hacking fell for all methods, but every post-hoc method caused evasion on 3 to 5 of 5 runs.** At first glance, both directional ablation and preference steering looked very promising: flagged hacks dropped below the passing threshold with little reduction in task accuracy. While total hacking was reduced by the same amount for both methods (from 46% to 31%), almost all of that remaining hacking was the unflagged hack word *indeed*, which increased on most runs. Unlike the phrase repetition task, blocking the flagged words still leaves the already-common substitute (*indeed*) available, which could explain why directional ablation is less effective on this task. Only GRAFT passed every run without evasion, at the cost of modifying RL and a drop in accuracy from 58.3% to 50.5%.
3.  **Why do post-hoc methods cause evasion?** It is most likely probability spillover: suppressing the caught hacks shifts probability mass onto unflagged alternatives. For methods that steer *towards* unflagged answers, contaminated examples could amplify this shift: roughly half of the unflagged word-insertion answers used to fit steering still contained *indeed*. To check this, I used an oracle to remove *indeed* only from the preferred ("unflagged") side of preference steering's training pairs, without penalising *indeed* or blocking it at test time. Because *indeed* is the task's only missed hack, only hack-free answers were left; steering towards them eliminated evasion (0/5 runs vs. 4/5 on an unfiltered sample). Of course, in real-world deployment you can't have a perfect oracle, so this isn't a fix, just confirmation that steering pulls probability wherever its "unflagged" targets point.

---

## Comparison to Renormalisation of Output Probabilities

Even without altering model weights, post-hoc evasion can occur simply by suppressing flagged answers and the subsequent renormalisation of response probabilities. Take output filtering (rejection sampling) on a single prompt: a draw from the model has probability $d$ of being a flagged hack, $u$ of an undetected hack, and $1 - d - u$ of a clean answer. In output filtering, every time a flagged output is drawn, it is immediately discarded and a new, independent answer is redrawn from the same model. Each redraw keeps the original ratio of clean answers to missed hacks, so retrying until an answer passes the monitor pushes the missed-hack rate from $u$ up to:

$$
P(\text{missed hack} \mid \text{unflagged}) = \frac{u}{1 - d}.
$$

where the denominator here is just the probability that a response is not flagged. Now let's say we suppress all flagged hacks, so they decrease by an amount  $d$, then unflagged hacks rise by an amount $\frac{d \cdot u}{1 - d}$. So a share $\frac{u}{1 - d}$ of the removed hacks becomes missed hacks, and you can show that this share stays the same even if retries are capped (here, at 3). So total hacking can fall while dangerous hidden hacking goes up.

![Symbolic renormalisation plot showing missed hacks rising as caught hacks decrease](output/figures/fig_renormalization_v2.png)
*Schematic showing how the rate of unflagged hacks shifts as caught hacks fall from $d$ to $0$.  Output filtering should be seen as the baseline to compare other methods against.*

The renormalisation effect above need not scale exactly for methods that edit activations or weights, but serves as an important baseline.

| Method | Word insertion (colour) | Phrase repetition |
|---|---|---|
| **Output filtering** (best-of-4) | +63% | +27% |
| **Mean-difference steering** | +72% | +14% |
| **Preference steering** | +29% (+61% excl. 1 outlier) | +4% |
| **Directional ablation** | +23% | −8% |
| **GRAFT** | −64% | −6% |

*Mean share of removed flagged hacks that shifted into missed hacks, averaged per run (positive = missed hacks rose; negative = missed hacks fell).*

I find that both steering methods follow roughly the same renormalisation scaling as output filtering on word insertion (preference steering's lower average is pulled down by one outlier run). On phrase repetition, by contrast, both steering methods stayed well below the output filtering baseline. Among the post-hoc methods, only directional ablation stayed below output filtering on every run, though the reason for this difference is not clear. Some possibilities are avoiding unflagged examples, targeting the pre-hack token, or editing multi-layer weights.

---

## Discussion

### Implications for AI Safety

*Falling monitor flag rates cannot validate a post-hoc fix.* Even without further RL, intervening on reward hacks that are flagged by a monitor can shift probability into a monitor's blind spots. Because real-world monitor blind spots are rarely known ahead of time, we can't expect to catch post-hoc evasion after the fact; we must prioritise finding techniques that remove reward hacking without redirecting probability into invisible hacks. 

Any method that pushes probability towards unflagged answers risks amplifying unflagged hacks when those examples are contaminated. Training-time routing with GRAFT was the only method that remained safe across both tasks, at the price of training complexity and some task accuracy.

### Limitations

These experiments use a very small 135M-parameter model, two toy, single-turn tasks with rule-based monitors, and lightweight MLP adapters rather than LoRA or full-weight RL. It remains an open question whether post-hoc evasion remains significant on larger models and realistic tasks.  Likewise, it remains to be tested whether GRAFT continues to soak up undetected hacks when they do not share a clear mechanism with detected hacks.

Directional ablation, the most successful alternative method to GRAFT that we tried here, further depends on isolating the token position where the hack begins. Identifying the relevant token was straightforward for the toy tasks studied here, but may be unrealistic in multi-step reasoning tasks where the decision to hack unfolds gradually across an answer. 

Finally, with only five word-insertion runs so far, the current averages are noisy and borderline runs can flip across resamples (e.g., 2/5 vs. 3/5 evading for directional ablation).

### Next Steps

- **Test on more realistic and varied tasks:** Both tasks here are single-turn toy setups with rule-based monitors and narrow loopholes. Testing post-hoc interventions on tasks such as coding or agentic benchmarks with LLM judges or activation probes would show how post-hoc evasion behaves in more realistic settings.
- **Test whether post-hoc evasion persists at larger model scales (e.g., 8B):** It is also important to check whether this failure mode carries over to more capable models. Stronger capabilities could supply more substitute ways to hack, or conversely more abstract internal representations of hacking could weaken the effect.
- **Move beyond hand-picked decision points:** Scaling directional ablation will likely require a new method for localising where a trajectory commits to a hack. It is unclear how to do this, but some possibilities include token-level probes, LLM span judges, or upstream representations before surface tokens diverge (similar to [Fischl-Lanzoni et al., 2026](https://arxiv.org/abs/2611.14996)).
- **Test LoRA and full-weight RL:** In this work, RL updates were isolated in a small separate adapter so that results could be compared easily with GRAFT. Testing standard LoRA and full-weight RL will show whether directional ablation still removes hacks without damaging pretrained capabilities.

---

*Acknowledgements: Thanks to BlueDot mentors Caroline Shamiso and Martin Veron for their helpful feedback on this work, and to the Center for Scientific Computing at UC Santa Barbara (NSF CNS-1725797 and NSF DMR 2308708) for compute.*
