# Knowledge distillation for pathological speech enhancement

Dec 11, 2026 · @Kunyang

## Summary

Plain fine-tuning (FT) gives the best pathological-speech enhancement; knowledge distillation (KD) on PVQD does not beat it. KD applied to healthy speech (E2b) keeps the teacher's out-of-domain performance at a cost of only 0.19 dB SI-SDR on pathological speech.

**Question.** Starting from a pretrained predictive speech-enhancement model (the teacher), can distilling the frozen teacher's outputs into a student improve pathological speech more than plain fine-tuning, while preserving performance on healthy speech?

**Findings** (PVQD–CHiME test, 3 seeds, configurations locked before the test set was read):

- Fine-tuning raises pathological SI-SDR from 9.12 dB (teacher) to 12.73 dB (+3.61 dB, 95% CI \[+2.72, +4.61\]). Healthy PVQD speakers also improve (+2.09 dB).
- Every regularised variant (KD on PVQD with α = 0.10, 0.25 or 0.50, L2-SP, healthy KD) scores slightly but significantly below FT on pathological speech.
- On VoiceBank–DEMAND, FT loses 3.22 dB SI-SDR relative to the teacher. KD on PVQD recovers part of this loss, and more as α grows, but at a matching cost on PVQD.
- Healthy-speech KD (E2b, β = 1) nearly removes the VoiceBank loss (−0.11 dB vs. teacher) while staying 0.19 dB below FT on pathological speech. It is the best trade-off among the methods tested.
- On a held-out healthy set (LibriSpeech + WHAM!), all students beat the teacher by about 1.1 dB and the methods differ by at most 0.1 dB (α = 0.50 excepted). The VoiceBank drop therefore reflects a specific noise and recording domain (DEMAND), not a general loss on healthy speech.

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

## Data and evaluation

The main test is unseen PVQD speakers mixed with CHiME noise; two healthy sets measure what the student keeps outside PVQD.

| Set | Speakers | Pairs | Role |
| --- | --: | --: | --- |
| PVQD–CHiME train | 206 | 1,230 | Supervised training (all methods) |
| PVQD–CHiME validation | 45 | 269 | Checkpoint and weight (raw/EMA) selection |
| PVQD–CHiME test | 45 (16 healthy, 29 pathological) | 264 (96 / 168) | Final evaluation, read once |
| VoiceBank–DEMAND train (minus dev) | 26 | 10,802 | Healthy KD inputs for E2b |
| VoiceBank–DEMAND dev | 2 (p226, p287) | 770 | β selection |
| VoiceBank–DEMAND test | 2 (p232, p257) | 824 | Out-of-domain healthy evaluation |
| LibriSpeech test-clean + WHAM! tt | 40 | 796 | Held-out healthy evaluation (exploratory) |

PVQD–CHiME mixes each of the 1,763 PVQD utterances once with CHiME noise at SNR drawn from U\[−6, 14\] dB. The split is by speaker (seed 433), stratified by diagnosis group and gender. “Healthy” means diagnosis N or BL. All audio is 16 kHz. The held-out set mixes LibriSpeech test-clean (at most 20 utterances of 2–15 s per speaker) with WHAM! test noise at the same SNR range.

**Metrics.** SI-SDR (primary), eSTOI, PESQ (PESQC2) and fwSSNR, scored per utterance against the clean reference and averaged per subset.

**Checkpoint selection.** After each epoch, both raw and EMA weights are scored on all 269 validation clips. The checkpoint with the highest pathological SI-SDR is kept, provided healthy SI-SDR drops by no more than 0.5 dB relative to the teacher. All configurations were locked before the PVQD test set was read; the combination run and the held-out set were added afterwards and are reported as exploratory.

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

Every confidence interval against FT excludes zero on pathological SI-SDR. PESQ and fwSSNR vary more across seeds (fwSSNR std up to 0.43 dB) and do not separate the methods; E2's slightly higher PESQ (2.59) is within that spread. Healthy PVQD speakers improve under every method (about +2 dB over the teacher), so no forgetting is visible inside PVQD. By diagnosis, gains over the teacher are largest for atrophy and paralysis/paresis (about +5 dB) and the method ranking is the same in every group.

E2b beats E2 on pathological speech by +0.18 dB \[+0.05, +0.30\]. The combination run is 0.09 dB \[0.05, 0.15\] below E2b, so adding PVQD KD on top of healthy KD only costs PVQD performance.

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

On VoiceBank, the SI-SDR loss shrinks steadily as α grows, while PVQD performance falls (chart below). The loss is concentrated in SI-SDR: FT's PESQ stays at the teacher's level (3.28 vs. 3.27) and eSTOI drops by only 0.013. E2b removes almost all of the drop, but it trains on VoiceBank's noise and recording conditions, so VoiceBank test only measures unseen speakers for E2b.

![Trade-off between PVQD pathological SI-SDR and VoiceBank retention](figures/kd_tradeoff_en.png)

*PVQD–CHiME test and VoiceBank–DEMAND test, 3 seeds per method (test\_summary.md, all\_methods\_summary.md)*

On LibriSpeech + WHAM!, every student is about 1.1 dB above the teacher and the methods lie within 0.1 dB of each other, α = 0.50 excepted. E2b has no advantage there.

## Discussion and limitations

KD helps only where the teacher is right. On PVQD inputs the teacher's output is worse than the clean target, so pulling the student toward it trades pathological gains for out-of-domain retention, as a regulariser would. At equal VoiceBank retention (about +0.29 dB over FT for both), KD α = 0.10 costs less on PVQD than L2-SP (−0.06 vs. −0.13 dB). KD therefore behaves as a better-targeted regulariser than a pull toward the initial weights, though only one λ was tried. Moving the KD term to healthy inputs (E2b) separates the two goals: the supervised loss drives PVQD adaptation, and the teacher constrains behaviour only on data where it is reliable.

The held-out result narrows what “forgetting” means here. FT loses 3.2 dB on VoiceBank–DEMAND but gains 1.1 dB on LibriSpeech + WHAM!, so the loss is tied to the DEMAND noise and recording conditions, not to healthy speech in general. One possible reason is that WHAM! urban noise (restaurants, cafés, bars) resembles the CHiME noise used for PVQD–CHiME. A second is that the held-out set was mixed with the same SNR range, U\[−6, 14\] dB, as PVQD–CHiME, so the students' adaptation to that SNR distribution may transfer directly. The teacher was also trained on CHiME noise, so noise type alone does not explain why the students beat it; an SNR-binned breakdown would separate the two explanations.

**Limitations.**

- PVQD train and test likely share CHiME noise recordings, and all speakers read the same six sentences. The PVQD results measure generalisation to new speakers, not to new noise or text.
- The PVQD test has 45 speakers (29 pathological), and VoiceBank test has only 2. VoiceBank test was first read as an exploratory diagnostic, which motivated E2b; β was then chosen on a separate VoiceBank dev split.
- E2b saw VoiceBank training audio, so its VoiceBank result is not out-of-domain in the same sense as for E1 and E2.
- The teacher's source domain (WSJ0–CHiME3) is under LDC licence and was not available, so retention of the teacher's original ability is measured only indirectly.
- The VoiceBank drop shows up in SI-SDR but hardly in PESQ or eSTOI; perceptual degradation may be smaller than the SI-SDR numbers suggest.
- The held-out set has seed-level spread only, without speaker-level confidence intervals. The combination run and the held-out set were added after reading the PVQD test and are exploratory.

## Conclusion

The answer to the research question is **no**: distillation on pathological speech does not beat plain fine-tuning. Applied to healthy speech, however, KD prevents degradation in other noise domains at a small cost.

1. **Fine-tuning is best for pathological speech.** Pathological SI-SDR rises from 9.12 to 12.73 dB (+3.6 dB). Every KD and regularised variant scores significantly lower.
2. **KD on PVQD is only a trade-off.** Larger α keeps more VoiceBank performance (−3.22 → −1.36 dB) but gives up more PVQD gain (−0.06 → −1.63 dB); it never improves both.
3. **Healthy-speech KD (E2b) is the recommended setting.** It is only 0.19 dB below FT on pathological speech and keeps VoiceBank almost intact (−0.11 dB vs. −3.22 dB for FT). Adding PVQD KD on top brings no benefit.
4. **Fine-tuning's forgetting has a clear scope.** It appears on DEMAND-type noise, which differs from the training noise; on a new healthy corpus with CHiME-like noise, all fine-tuned students beat the teacher by about 1.1 dB.
