# Q

멀티 모달이 제대로 동작하려면, 최소/안정적인 모델 사이즈와 데이터 사이즈가 얼마정도라 생각해?
친칠라 law이후 멀티모달 FM들을 조사해서 리즈닝해봐. 다음 나의 커맨트도 참고하고

[Kimi K2.5: Visual Agentic Intelligence](https://www.kimi.com/blog/kimi-k2-5.html) report has interesting sentence. Make sense.
> This capability stems from massive-scale vision-text joint pre-training. At scale, the trade-off between vision and text capabilities disappears — they improve in unison.

My guess is that we need at least around 20B parameters, with roughly 10T text tokens, 5T vision tokens, and 5T audio tokens (20T, 20T, 20T are more ideal tho). For example, when we were working on the G model flash about 1.5 years ago, multimodality barely worked at all below 20B parameters. Even at 20B, it only worked because we distilled from a 400B model. Without distillation, 20B might still be too small to see genuine cross-modality synergy, and even 30B could be insufficient.


# ChatGPT answer: At least 30B, 10T

Your intuition (there is a real threshold where multimodality stops being zero-sum) matches what we see in publicly described systems, but the threshold is more naturally expressed as a pair:

* **Enough active parameters to model joint representations without “stealing capacity” from text**
* **Enough joint pretraining tokens per modality so the model is not forced to treat non-text as a regularizer noise source**

Chinchilla gives a useful baseline: for compute-optimal training, tokens and parameters should scale together (roughly proportional scaling). ([[arXiv](https://arxiv.org/abs/2203.15556?utm_source=chatgpt.com)][1])
That was derived for text-only LMs, but it still helps reason about when you are starving a model.

## What recent multimodal reports suggest about the “non-zero-sum” regime

### Kimi K2.5 is a strong clue for a practical threshold

Kimi K2.5’s model card says it is trained with continual pretraining on **~15T mixed visual and text tokens**, and it is an MoE with **32B activated parameters** (1T total) plus a **400M vision encoder**, with **256K context**. ([[Hugging Face](https://huggingface.co/moonshotai/Kimi-K2.5)][2])

If you take that at face value, it is evidence that “synergy starts showing” around:

* **30B-ish active capacity**
* **10T-plus joint tokens**

This lines up with your “20B might be too small without distill” experience.

### Qwen3-Omni explicitly claims “no degradation vs single-modal counterparts” at 30B-class scale

Qwen3-Omni’s technical report claims it maintains state of the art across **text, image, audio, video without degradation relative to single-modal counterparts** within the Qwen series. ([[arXiv](https://arxiv.org/abs/2509.17765?utm_source=chatgpt.com)][3])
That is basically the “zero-sum disappears” claim, and again it is in the 30B-class family.

### Gemini 1.5 indicates the frontier view: multimodal works when you can scale compute and context

Gemini 1.5 is described as a compute-efficient multimodal family capable of reasoning over long multimodal context (text, video, audio). ([[arXiv](https://arxiv.org/abs/2403.05530)][4])
They do not disclose the training token counts, so it is less useful for your “how many tokens” question, but it supports the idea that multimodal quality is not inherently zero-sum if you can scale properly.

## My best estimate for “minimum stable” vs “real synergy”

Because “vision tokens” and “audio tokens” are not standardized (patch tokens vs VQ tokens, different rates, different information density), I’ll give ranges in the same spirit as your guess.

### Minimum stable multimodality (it mostly works, but can still feel zero-sum)

* **Active params:** ~10B to 20B (dense or active MoE)
* **Joint pretraining:** ~3T to 8T total mixed tokens
* **Per modality floor:** you still want “multiple-trillion scale” for vision if you expect strong vision, otherwise text dominates and vision becomes a bolt-on.

This is the regime where distillation can make it look better than it really is, which matches your “20B only worked because distilled from 400B”.

### Real synergy regime (text, vision, audio all improve together)

* **Active params:** ~30B to 60B
* **Joint pretraining:** ~10T to 20T mixed tokens
* **Per modality (very rough):**

  * Text: 8T to 15T
  * Vision: 3T to 8T
  * Audio: 3T to 8T
* This is consistent with Kimi K2.5: ~15T mixed tokens and 32B activated params. ([[Hugging Face](https://huggingface.co/moonshotai/Kimi-K2.5)][2])
* It is also consistent with Qwen3-Omni’s “no degradation” positioning in a 30B-class model family. ([[arXiv](https://arxiv.org/abs/2509.17765?utm_source=chatgpt.com)][3])

So your **20B + (10T text, 5T vision, 5T audio)** guess is plausible as a lower edge, but if you want “clean synergy without distill”, I would bet the safer line is closer to **30B active** and **10T-plus mixed tokens**, and likely closer to **15T to 20T** mixed tokens in practice.

## Why the threshold exists (the non-handwavy explanation)

Zero-sum happens when one of these is true:

1. **Capacity bottleneck:** shared backbone layers do not have enough degrees of freedom to represent text competence plus cross-modal alignment plus modality-specific nuisances. You see “regression” because the optimizer reallocates representational budget.

2. **Data bottleneck:** you introduce a new modality but do not give it enough high-quality joint signal. The model learns shortcuts and you get weak grounding or shallow alignment that competes with text.

3. **Optimization mismatch:** mixing modalities changes gradient statistics; at small scale this can destabilize, and the model learns to ignore the hard modality.

At larger scale, you have enough capacity and enough data that the model can allocate separate subspaces and still share abstractions, so improvements can become correlated rather than competing.

If you want, I can translate this into a crisp doc paragraph and a rule-of-thumb formula in “Chinchilla-style” terms (active params, effective multimodal token-equivalents, and what changes when you use distillation).

[1]: https://arxiv.org/abs/2203.15556?utm_source=chatgpt.com "Training Compute-Optimal Large Language Models"
[2]: https://huggingface.co/moonshotai/Kimi-K2.5 "moonshotai/Kimi-K2.5 · Hugging Face"
[3]: https://arxiv.org/abs/2509.17765?utm_source=chatgpt.com "Qwen3-Omni Technical Report"
[4]: https://arxiv.org/abs/2403.05530 "[2403.05530] Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context"


# Gemini Answer: 30B, 15T
