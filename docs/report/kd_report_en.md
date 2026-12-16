# Knowledge distillation for pathological speech enhancement

Dec 11, 2026 · @Kunyang

> **Status.** These are the working notes of Track A, written during the project. The PDF report is authoritative where the two differ. The confidence intervals here come from `scripts/report_test.py`, a speaker bootstrap with 1,000 draws. The report uses 10,000 draws, so its intervals differ slightly, for example [2.69, 4.66] instead of [2.72, 4.61] for E1 vs. E0.

## Summary

Plain fine-tuning (FT) gives the best pathological-speech enhancement; knowledge distillation (KD) on PVQD does not beat it. KD applied to healthy speech (E2b) keeps the teacher's out-of-domain performance at a cost of only 0.19 dB SI-SDR on pathological speech.

**Question.** Starting from a pretrained predictive speech-enhancement model (the teacher), can distilling the frozen teacher's outputs into a student improve pathological speech more than plain fine-tuning, while preserving performance on healthy speech?

**Findings** (PVQD–CHiME test, 3 seeds, configurations locked before the test set was read):

- Fine-tuning raises pathological SI-SDR from 9.12 dB (teacher) to 12.73 dB (+3.61 dB, 95% CI \[+2.72, +4.61\]). Healthy PVQD speakers also improve (+2.09 dB), so the healthy–pathological gap shrinks from 3.62 to 2.10 dB.
- Every regularised variant (KD on PVQD with α = 0.10, 0.25 or 0.50, L2-SP, healthy KD) scores slightly but significantly below FT on pathological speech.
- On VoiceBank–DEMAND, FT loses 3.22 dB SI-SDR relative to the teacher. KD on PVQD recovers part of this loss, and more as α grows, but at a matching cost on PVQD.
- Healthy-speech KD (E2b, β = 1) nearly removes the VoiceBank loss (−0.11 dB vs. teacher) while staying 0.19 dB below FT on pathological speech. It is the best trade-off among the methods tested.
- On a held-out healthy set (LibriSpeech + WHAM!), all students beat the teacher by about 1.1 dB and the methods differ by at most 0.1 dB (α = 0.50 excepted). The VoiceBank drop therefore reflects a specific noise and recording domain (DEMAND), not a general loss on healthy speech.

A curriculum variant (easy-to-hard training data, added after the main configurations were locked) gave no gain over either FT or E2b.

Noise augmentation (three extra CHiME mixes per training utterance, also added after locking) did not help either: pathological SI-SDR changed by at most +0.02 dB, and the healthy–pathological gap did not shrink.

## Related work

In speech enhancement, knowledge distillation is mostly used for compression: a large teacher is distilled into a much smaller student. Gholami et al. \[2\] distil a 1.83M-parameter CMGAN into students down to 0.09M parameters, using the teacher's outputs on latent-mixup samples as pseudo-labels. Our setting differs: the student has the teacher's size, and KD constrains domain adaptation rather than model size. E2b shares their key idea, since the teacher supplies targets for inputs that have no clean reference (healthy VoiceBank speech here). Hou et al. \[1\] study data augmentation for Parkinson's speech enhancement with the same CR model and CHiME3 noise. They find noise augmentation gives the largest and most consistent gains, but the neurotypical–pathological gap persists. We test noise augmentation as a post-lock extension.

## Method

All methods fine-tune the same pretrained model and differ only in the loss. Teacher and student share one architecture: the predictive NCSN++M U-Net of StoRM in denoiser-only mode (the “CR” model), trained on WSJ0–CHiME3 and provided by the supervisor. The student is initialised from the teacher's EMA weights; the teacher stays frozen and outside the student's optimiser and EMA.

Let Y and X be the noisy and clean spectrograms of a PVQD clip, f\_S and f\_T the student and teacher, and ℓ the StoRM MSE (half the per-sample squared error, averaged over the batch).

```latex
\mathcal{L} = (1-\alpha)\,\ell\big(f_S(Y_p), X_p\big) + \alpha\,\ell\big(f_S(Y_p), f_T(Y_p)\big) + \beta\,\ell\big(f_S(Y_h), f_T(Y_h)\big) + \lambda\,\lVert\theta_S - \theta_0\rVert^2
```

| Method | Loss terms | Purpose |
| --- | --- | --- |
| E0 Teacher | none (pretrained) | Starting point |
| E1 FT | supervised only (α = β = λ = 0) | Plain adaptation to PVQD |
| E2 KD | α = 0.25 on PVQD inputs | Main KD condition |
| KD ablation | α = 0.10 and 0.50 | KD weight curve |
| E1b L2-SP | λ = 2.685 | Tests whether KD is just a generic pull toward the initial weights |
| E2b healthy KD | β = 1 on VoiceBank–DEMAND noisy inputs Y\_h | Distil only on healthy speech |
| Combination (exploratory) | α = 0.10 and β = 1 | Tests whether the two KD terms add up |

When the student sees PVQD inputs, the teacher is worse than the clean target, so KD on PVQD acts as a regulariser toward the teacher. L2-SP is the matching control: λ was calibrated so that its penalty starts at the same scale as α·L\_KD. E2b instead draws one extra batch of healthy noisy speech per step and distils on it, so the student keeps the teacher's behaviour where no pathological labels exist. β was chosen from {1, 10, 50} on a held-out VoiceBank dev split (speakers p226 and p287).

**Training.** Adam, learning rate 1e-5, batch size 4, 5 epochs (about 1,540 steps), student EMA decay 0.99, seeds 433/434/435 for every method.

**Curriculum (post-lock extension).** Following the project brief's suggestion to introduce harder samples gradually, two further variants reorder the training data. Each PVQD training clip is scored by the teacher's enhanced SI-SDR on it (higher = easier). Epochs 1–5 draw only from the easiest 40% / 60% / 80% / 100% / 100% of clips (492 / 738 / 984 / 1,230 / 1,230). Each epoch first covers its whole pool once and fills the remaining steps by sampling within the pool, so steps, learning rate and EMA match E1 and E2b exactly. **C1** applies this schedule to FT; **C2** applies it to E2b (the healthy KD batches are not reordered).

**Noise augmentation (post-lock extension).** Following Hou et al. \[1\], each of the 1,230 training utterances receives three extra noisy versions (4,920 pairs, the 400% setting). Noise type is drawn uniformly from BUS/CAF/PED/STR and SNR from U\[−6, 14\] dB, following the StoRM mixing procedure. The original CHiME3 background recordings and mixing script were not available on our cluster, so noise segments were recovered as noisy − clean residuals from the PVQD training set (1,157 segments of 0.8–5.4 s, never an utterance's own noise). **A1** applies this to FT and **A2** to E2b (healthy KD batches unchanged). Total steps stay equal to E1 and E2b (five 308-step pseudo-epochs), so the comparison isolates noise variety from training length. One exploratory run, A1-long (seed 433), trains five full epochs on the augmented set (about 6,150 steps).

## Data and evaluation

The main test is unseen PVQD speakers mixed with CHiME noise; two healthy sets measure what the student keeps outside PVQD.

| Set | Speakers | Pairs | Role |
| --- | --: | --: | --- |
| PVQD–CHiME train | 206 | 1,230 | Supervised training (all methods) |
| PVQD–CHiME validation | 45 | 269 | Checkpoint and weight (raw/EMA) selection |
| PVQD–CHiME test | 45 (16 healthy, 29 pathological) | 264 (96 / 168) | Final evaluation, read once |
| VoiceBank–DEMAND train (minus dev) | 26 | 10,802 | Healthy KD inputs for E2b and C2 |
| VoiceBank–DEMAND dev | 2 (p226, p287) | 770 | β selection |
| VoiceBank–DEMAND test | 2 (p232, p257) | 824 | Out-of-domain healthy evaluation |
| LibriSpeech test-clean + WHAM! tt | 40 | 796 | Held-out healthy evaluation (exploratory) |

PVQD–CHiME mixes each of the 1,763 PVQD utterances once with CHiME noise at SNR drawn from U\[−6, 14\] dB. The split is by speaker (seed 433), stratified by diagnosis group and gender. “Healthy” means diagnosis N or BL. All audio is 16 kHz. The held-out set mixes LibriSpeech test-clean (at most 20 utterances of 2–15 s per speaker) with WHAM! test noise at the same SNR range.

**Metrics.** SI-SDR (primary), eSTOI, PESQ (PESQC2) and fwSSNR, scored per utterance against the clean reference and averaged per subset.

**Checkpoint selection.** After each epoch, both raw and EMA weights are scored on all 269 validation clips. The checkpoint with the highest pathological SI-SDR is kept, provided healthy SI-SDR drops by no more than 0.5 dB relative to the teacher. All configurations were locked before the PVQD test set was read; the combination run, the held-out set, the curriculum runs and the noise-augmentation runs were added afterwards and are reported as exploratory.

**Statistics.** Tables report the mean ± standard deviation over the 3 seeds. For PVQD test, differences between methods come with 95% confidence intervals from a speaker-level paired bootstrap (1,000 resamples, seed-averaged per utterance).

## Results

FT is best on PVQD, E2b is the only method that also holds VoiceBank, and no method stands out on the held-out set.

### PVQD–CHiME test

| Method | Path. SI-SDR (dB) | Path. eSTOI | Path. PESQ | Path. fwSSNR (dB) | Healthy SI-SDR (dB) | Path. Δ vs FT (dB) \[95% CI\] |
| --- | --: | --: | --: | --: | --: | --: |
| Noisy | 3.92 | 0.522 | 1.65 | 6.45 | 4.26 |  |
| E0 Teacher | 9.12 | 0.672 | 2.18 | 8.62 | 12.74 | −3.61 \[−4.61, −2.72\] |
| E1 FT | **12.73 ± 0.02** | **0.724** | 2.56 | 10.12 | **14.83** | 0 |
| KD α = 0.10 | 12.67 ± 0.04 | **0.724** | 2.57 | 10.16 | 14.78 | −0.06 \[−0.10, −0.03\] |
| E1b L2-SP | 12.61 ± 0.02 | 0.720 | 2.58 | 10.26 | 14.70 | −0.13 \[−0.16, −0.10\] |
| E2b healthy KD β = 1 | 12.54 ± 0.05 | 0.722 | 2.56 | 10.11 | 14.74 | −0.19 \[−0.31, −0.09\] |
| E2 KD α = 0.25 | 12.36 ± 0.03 | 0.723 | 2.59 | 10.10 | 14.61 | −0.37 \[−0.51, −0.25\] |
| KD α = 0.50 | 11.10 ± 0.08 | 0.708 | 2.48 | 9.50 | 13.96 | −1.63 \[−2.22, −1.10\] |
| α = 0.10 + β = 1 (exploratory) | 12.45 ± 0.07 | 0.722 | 2.56 | 10.04 | 14.70 | −0.28 \[−0.45, −0.15\] |

Every confidence interval against FT excludes zero on pathological SI-SDR. PESQ and fwSSNR vary more across seeds (fwSSNR std up to 0.43 dB) and do not separate the methods; E2's slightly higher PESQ (2.59) is within that spread. Healthy PVQD speakers improve under every method (about +2 dB over the teacher), so no forgetting is visible inside PVQD. By diagnosis, gains over the teacher are largest for atrophy and paralysis/paresis (about +5 dB) and FT is the best method in every diagnosis group with more than one test clip.

E2b beats E2 on pathological speech by +0.18 dB \[+0.05, +0.30\]. The combination run is 0.09 dB \[0.05, 0.15\] below E2b, so adding PVQD KD on top of healthy KD only costs PVQD performance.

### Balanced 16-speaker subset

To compare healthy and pathological speakers with gender balanced, we also report a 16-speaker subset of the test split: 4 healthy male, 4 healthy female, 4 pathological male and 4 pathological female speakers, 6 clips each (96 clips). The test split has only 4 healthy male speakers, so each cell has 4 speakers rather than 5. Within each cell, speakers with all 6 clips were sorted by id and 4 were drawn with seed 433. The list is in `results/analysis/balanced16/balanced16_speakers.csv` and is shared with the MoE part so both use the same speakers. No model was retrained: the same checkpoints' per-utterance scores were re-aggregated (`scripts/analysis/balanced16.py`).

| Method | Healthy SI-SDR | Pathological SI-SDR | Gap H−P | Δ pathological vs reference [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| E0 Teacher | 11.38 | 7.06 | 4.32 | −5.08 [−7.85, −2.47] vs FT |
| E1 FT | 14.10 | 12.14 | 1.96 | reference |
| E2 KD α=0.25 | 13.81 | 11.55 | 2.26 | −0.59 [−0.93, −0.26] vs FT |
| KD α=0.10 | 14.03 | 12.02 | 2.01 | −0.12 [−0.20, −0.05] vs FT |
| KD α=0.50 | 12.93 | 9.57 | 3.37 | −2.57 [−4.38, −1.09] vs FT |
| E1b L2-SP | 13.94 | 12.00 | 1.94 | −0.14 [−0.21, −0.09] vs FT |
| E2b healthy KD β=1 | 13.97 | 11.90 | 2.07 | −0.24 [−0.51, −0.02] vs FT |
| α=0.10+β=1 (exploratory) | 13.94 | 11.73 | 2.21 | −0.42 [−0.82, −0.10] vs FT |
| C1 FT+curriculum (exploratory) | 14.13 | 12.18 | 1.96 | +0.04 [−0.02, +0.08] vs FT |
| A1 FT+noise aug (exploratory) | 14.22 | 12.17 | 2.05 | +0.03 [−0.02, +0.08] vs FT |
| C2 E2b+curriculum (exploratory) | 14.04 | 11.88 | 2.16 | −0.02 [−0.08, +0.04] vs E2b |
| A2 E2b+noise aug (exploratory) | 14.11 | 11.93 | 2.18 | +0.03 [−0.05, +0.07] vs E2b |

The conclusions do not change. FT is still the best on pathological speech, every KD variant stays below FT with a CI that excludes zero, and curriculum and noise augmentation remain indistinguishable from their base methods. The teacher's gap is larger on this subset (4.32 vs. 3.62 dB on the full test set) and FT shrinks it to 1.96 dB. With only 8 speakers per group, however, the gap CIs are wide (FT: [−0.88, 4.82] dB), so this subset is a balance check and does not replace the 45-speaker results.

### Healthy speech outside PVQD

| Method | VoiceBank–DEMAND SI-SDR Δ vs teacher (dB) | LibriSpeech + WHAM! SI-SDR Δ vs teacher (dB) |
| --- | --: | --: |
| E0 Teacher | 0 (14.17) | 0 (12.49) |
| E1 FT | −3.22 ± 0.16 | +1.12 ± 0.03 |
| KD α = 0.10 | −2.93 ± 0.18 | +1.18 ± 0.04 |
| E1b L2-SP | −2.94 ± 0.19 | +1.17 ± 0.05 |
| E2 KD α = 0.25 | −2.43 ± 0.06 | +1.20 ± 0.02 |
| KD α = 0.50 | −1.36 ± 0.05 | +0.87 ± 0.01 |
| E2b healthy KD β = 1 | **−0.11 ± 0.13** | +1.13 ± 0.03 |
| α = 0.10 + β = 1 (exploratory) | −0.11 ± 0.13 | +1.11 ± 0.03 |

On VoiceBank, the SI-SDR loss shrinks steadily as α grows, while PVQD performance falls (chart below). The loss is concentrated in SI-SDR: FT's PESQ stays at the teacher's level (3.29 vs. 3.27) and eSTOI drops by only 0.012. E2b removes almost all of the drop, but it trains on VoiceBank's noise and recording conditions, so VoiceBank test only measures unseen speakers for E2b.

![Trade-off between PVQD pathological SI-SDR and VoiceBank retention](figures/kd_tradeoff_en.png)

On LibriSpeech + WHAM!, every student is about 1.1 dB above the teacher and the methods lie within 0.1 dB of each other, α = 0.50 excepted. E2b has no advantage there.

### Curriculum training (post-lock extension)

Ordering the training data from easy to hard does not improve pathological speech or reduce forgetting; both variants fail the success criteria fixed before the runs.

| SI-SDR (dB), 3 seeds | E1 FT | C1 curriculum FT | E2b β = 1 | C2 curriculum + β = 1 |
| --- | --: | --: | --: | --: |
| PVQD pathological | 12.73 ± 0.02 | 12.75 ± 0.01 | 12.54 ± 0.05 | 12.54 ± 0.02 |
| PVQD healthy | 14.83 ± 0.02 | 14.87 ± 0.01 | 14.74 ± 0.01 | 14.80 ± 0.01 |
| VoiceBank Δ vs teacher | −3.22 ± 0.16 | −3.40 ± 0.02 | −0.11 ± 0.13 | −0.02 ± 0.05 |
| LibriSpeech + WHAM! Δ vs teacher | +1.12 ± 0.03 | +1.06 ± 0.02 | +1.13 ± 0.03 | +1.06 ± 0.02 |

- **C1 vs. E1:** pathological +0.02 dB \[−0.01, +0.04\], CI includes zero; VoiceBank is 0.18 dB worse rather than ≥0.5 dB better.
- **C2 vs. E2b:** pathological −0.01 dB \[−0.04, +0.02\], CI includes zero. VoiceBank is slightly better (−0.02 vs. −0.11 dB), but the gap to FT stays at −0.20 dB \[−0.32, −0.10\].
- **Minor effects:** healthy PVQD SI-SDR rises slightly but significantly (+0.03 dB for C1, +0.06 dB for C2), C1 gains +0.002 eSTOI on pathological speech, and seed-to-seed spread is smaller. On the held-out set both variants are about 0.06 dB below their non-curriculum counterparts.

### Noise augmentation (post-lock extension)

Three extra noise mixes per training utterance do not improve pathological speech; both variants fail the pre-registered criteria.

| SI-SDR (dB), 3 seeds | E1 FT | A1 FT + aug. | E2b β = 1 | A2 β = 1 + aug. |
| --- | --: | --: | --: | --: |
| PVQD pathological | 12.73 ± 0.02 | 12.74 ± 0.02 | 12.54 ± 0.05 | 12.57 ± 0.01 |
| PVQD healthy | 14.83 ± 0.02 | 14.90 ± 0.01 | 14.74 ± 0.01 | 14.82 ± 0.01 |
| Healthy − pathological gap (teacher 3.62) | 2.10 | 2.16 | 2.20 | 2.25 |
| VoiceBank Δ vs teacher | −3.22 ± 0.16 | −3.24 ± 0.09 | −0.11 ± 0.13 | −0.03 ± 0.00 |
| LibriSpeech + WHAM! Δ vs teacher | +1.12 ± 0.03 | +1.10 ± 0.03 | +1.13 ± 0.03 | +1.14 ± 0.01 |

- **A1 vs. E1:** pathological +0.01 dB \[−0.02, +0.04\], CI includes zero.
- **A2 vs. E2b:** pathological +0.02 dB \[−0.01, +0.05\], CI includes zero; VoiceBank holds (−0.03 vs. −0.11 dB). A2 still trails FT by 0.16 dB \[0.08, 0.28\].
- **Where the small gains go:** healthy speech improves slightly (A1 +0.07 dB \[+0.01, +0.14\]), mostly at low SNR (−6 to 4 dB). Pathological speech changes by −0.03 to +0.04 dB in every SNR band, so the healthy–pathological gap widens slightly. A1 gains +0.002 eSTOI on pathological speech (CI just excludes zero). VoiceBank and the held-out set are unchanged, so there is no sign of gains on CHiME noise at the cost of other domains.
- **A1-long (exploratory, one seed):** four times the training raises pathological SI-SDR by 0.13 dB and healthy by 0.26 dB over the same-seed E1, but VoiceBank worsens (−3.66 vs. −3.39 dB) and the held-out gain drops (+0.89 vs. +1.09 dB). Longer training moves the model further toward PVQD/CHiME at the cost of other domains.

## Discussion and limitations

KD helps only where the teacher is right. On PVQD inputs the teacher's output is worse than the clean target, so pulling the student toward it trades pathological gains for out-of-domain retention, as a regulariser would. At equal VoiceBank retention (about +0.29 dB over FT for both), KD α = 0.10 costs less on PVQD than L2-SP (−0.06 vs. −0.13 dB). KD therefore behaves as a better-targeted regulariser than a pull toward the initial weights, though only one λ was tried. Moving the KD term to healthy inputs (E2b) separates the two goals: the supervised loss drives PVQD adaptation, and the teacher constrains behaviour only on data where it is reliable.

The held-out result narrows what “forgetting” means here. FT loses 3.2 dB on VoiceBank–DEMAND but gains 1.1 dB on LibriSpeech + WHAM!, so the loss is tied to the DEMAND noise and recording conditions, not to healthy speech in general. One possible reason is that WHAM! urban noise (restaurants, cafés, bars) resembles the CHiME noise used for PVQD–CHiME. A second is that the held-out set was mixed with the same SNR range, U\[−6, 14\] dB, as PVQD–CHiME, so the students' adaptation to that SNR distribution may transfer directly. The teacher was also trained on CHiME noise, so noise type alone does not explain why the students beat it; an SNR-binned breakdown would separate the two explanations.

The curriculum likely failed for two reasons. First, all six runs selected the last epoch (EMA weights), which trains on the full data; in a 5-epoch fine-tune, the two full-data epochs at the end seem to wash out the easy-to-hard ordering. Second, the teacher-based difficulty is driven mainly by SNR (5.2 dB in the lowest SNR band vs. 16.1 dB in the highest) rather than pathology (9.8 vs. 12.7 dB for pathological vs. healthy), so the schedule is closer to “high SNR first” than “mild pathology first”. A curriculum built on clinical severity ratings, or one that keeps the easy pool longer, would test the idea more directly.

Noise augmentation at a fixed step budget did not help pathological speech, and its small gains went to healthy speakers. This points to the speech itself, not noise variety, as the source of the healthy–pathological gap, consistent with Hou et al. \[1\], who also find that the gap persists after augmentation. Two caveats limit this conclusion. Our noise pool is 1,157 short residual segments recombined from the training set, not the full CHiME3 background recordings used in \[1\], so the augmentation adds less noise diversity than the original method. And the PVQD test set uses CHiME noise likely cut from the same recordings, so any PVQD gain from augmentation could partly reflect noise familiarity.

**Limitations.**

- PVQD train and test likely share CHiME noise recordings, and all speakers read the same six sentences. The PVQD results measure generalisation to new speakers, not to new noise or text.
- The PVQD test has 45 speakers (29 pathological), and VoiceBank test has only 2. VoiceBank test was first read as an exploratory diagnostic, which motivated E2b; β was then chosen on a separate VoiceBank dev split.
- E2b saw VoiceBank training audio, so its VoiceBank result is not out-of-domain in the same sense as for E1 and E2.
- The teacher's source domain (WSJ0–CHiME3) is under LDC licence and was not available, so retention of the teacher's original ability is measured only indirectly.
- The VoiceBank drop shows up in SI-SDR but hardly in PESQ or eSTOI; perceptual degradation may be smaller than the SI-SDR numbers suggest.
- The held-out set has seed-level spread only, without speaker-level confidence intervals. The combination run, the held-out set, the curriculum runs and the noise-augmentation runs were added after reading the PVQD test and are exploratory.

## Conclusion

The answer to the research question is **no**: distillation on pathological speech does not beat plain fine-tuning. Applied to healthy speech, however, KD prevents degradation in other noise domains at a small cost.

1. **Fine-tuning is best for pathological speech.** Pathological SI-SDR rises from 9.12 to 12.73 dB (+3.6 dB). Every KD and regularised variant scores significantly lower. The healthy–pathological gap on PVQD shrinks from 3.62 dB (teacher) to 2.10 dB.
2. **KD on PVQD is only a trade-off.** Larger α keeps more VoiceBank performance (−3.22 → −1.36 dB) but gives up more PVQD gain (−0.06 → −1.63 dB); it never improves both.
3. **Healthy-speech KD (E2b) is the recommended setting.** It is only 0.19 dB below FT on pathological speech and keeps VoiceBank almost intact (−0.11 dB vs. −3.22 dB for FT). Adding PVQD KD on top brings no benefit.
4. **Fine-tuning's forgetting has a clear scope.** It appears on VoiceBank–DEMAND, whose noise differs from the training noise; on a new healthy corpus with CHiME-like noise, all fine-tuned students beat the teacher by about 1.1 dB.
5. **Easy-to-hard curriculum training does not help.** Ordering training clips by teacher difficulty changes pathological SI-SDR by less than 0.02 dB for both FT and E2b, with confidence intervals that include zero.
6. **Noise augmentation does not close the gap.** Three extra noise mixes per utterance change pathological SI-SDR by at most +0.02 dB for FT and E2b; the small gains go to healthy speakers, so the remaining gap appears to come from the pathological speech itself.

## References

1. M. Hou, E. Hermann, I. Kodrasi, “Data Augmentation for Pathological Speech Enhancement,” EUSIPCO 2026. [arXiv:2602.14671](https://arxiv.org/abs/2602.14671)
2. B. Gholami, M. El-Khamy, K. Song, “Knowledge Distillation for Tiny Speech Enhancement with Latent Feature Augmentation,” Interspeech 2024, pp. 652–656. [ISCA archive](https://www.isca-archive.org/interspeech_2024/gholami24_interspeech.html)
