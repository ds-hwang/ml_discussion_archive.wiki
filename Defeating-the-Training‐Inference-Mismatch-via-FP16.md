[Defeating the Training-Inference Mismatch via FP16](https://arxiv.org/pdf/2510.26788)

# Q

```
Defeating the Training-Inference Mismatch via FP16 https://arxiv.org/pdf/2510.26788 이해시켜줘
```

## 🧠 **무슨 문제를 다루나? — Training-Inference Mismatch**

### 1) 문제 정의

대부분의 RL 기반 LLM fine-tuning (예: GRPO, PPO 계열)에서 **training policy** 와 **inference policy** 는 실질적으로 별개의 계산 엔진으로 실행됨.
예를 들어:

* Rollout/샘플링(∼inference) → highly optimized FP kernels
* Gradient backprop/optimizer(∼training) → 다른 엔진/precision

겉으로 보면 “동일 모델 + 동일 θ” 이지만, 미세한 **숫자 오차** 때문에 두 분포 사이의 미스매치가 발생한다:
훈련에서는 π(y|x) 에 기반해 업데이트하지만, 샘플은 µ(y|x) 에 기반해 수집됨 → 이는 **biased gradients** + **deployment gap** 를 야기한다. ([[arXiv](https://arxiv.org/pdf/2510.26788)][2])

📌 Policy gradient 이론은 **정확히 같은 분포에서 샘플링하고 gradient를 계산**할 때 unbiased임이 보장되므로, 이 미스매치는 RL 최적화의 **근본적“bias” source**로 작동한다. ([[arXiv](https://arxiv.org/pdf/2510.26788)][2])

---

## 🧩 **핵심 원인: Floating-Point Precision**

논문의 메인 발견:

> 현대 LLM RL fine-tuning에서의 training-inference mismatch는 **precision 포맷**의 차이가 핵심 원인이다. ([[arXiv](https://arxiv.org/abs/2510.26788?utm_source=chatgpt.com)][1])

### BF16 vs FP16


| 포맷       | Exponent Bits | Mantissa Bits | 특징                                |
| -------- | ------------- | ------------- | --------------------------------- |
| **BF16** | 8             | 7             | 넓은 dynamic range, 낮은 유효 precision |
| **FP16** | 5             | **10**        | 좁은 range, **높은 정밀도**              |


* BF16은 **큰 dynamic range 덕에 pre-training에서는 유리**하지만, 적은 mantissa bits 때문에 작은 rounding 차이가 누적되고, 여러 엔진 사이에서 수치적 drift가 발생함. ([[arXiv](https://arxiv.org/abs/2510.26788?utm_source=chatgpt.com)][1])
* 반대로 FP16은 mantissa bits가 더 많아서 **숫자 차이가 적고 training vs inference output이 훨씬 더 일치함** → training-inference mismatch가 기하급수적으로 감소함. ([[LinkedIn](https://www.linkedin.com/posts/sanket758_defeating-the-traininginference-mismatch-activity-7394467360755060736-OmgA?utm_source=chatgpt.com)][3])

**정리:** Training ↔ Inference 사이의 수치적 미스매치 ≠ algorithmic 문제
→ “숫자 몇 비트 차이”에 더 큰 원인이 있다. ([[Emergent Mind](https://www.emergentmind.com/papers/2510.26788?utm_source=chatgpt.com)][4])

---

## 🔬 **해결책: FP16 로 일관되게 통일**

논문의 핵심 제안:

✅ **Train & Inference 모두에서 FP16을 쓰자**
→ trivial한 config 변경만으로 해결됨
→ 추가 Gradient Correction / Importance Sampling 같은 알고리즘 수정 필요 없음
→ 코드 몇 줄만 바꾸면 됨 • no architectural change. ([[arXiv](https://arxiv.org/pdf/2510.26788?utm_source=chatgpt.com)][5])

📍 BF16 → FP16 전환으로 관측된 효과:

| 효과                 | 관측                                 |                      |
| ------------------ | ---------------------------------- | -------------------- |
| Stability (훈련 안정성) | ↑ 안정적으로 reward 상승                  |                      |
| Convergence Speed  | ↑ 훨씬 빠름                            |                      |
| Mismatch 정도        | ≈24× 감소                            |                      |
| Final Performance  | Better than state-of-the-art fixes | ([Emergent Mind][4]) |

이 결과는 네트워크 종류, 알고리즘 (GRPO, GSPO… 등), 프레임워크, model scale (Dense/MoE) 전반에서 반복적으로 확인됨. ([[GitHub](https://github.com/sail-sg/Precision-RL?utm_source=chatgpt.com)][6])

---

## 🧠 **왜 기존 솔루션(Importance Sampling, algorithm fixes) 이 실패했나?**

기존 논문들은 주로 이런 대응들을 시도했음:

* token-level Truncated Importance Sampling (TIS)
* sequence-level Masked IS
* engineer-side alignment of engines

그러나 이들은 다음 문제를 남김:

### (1) Gradient bias는 줄여도 **deployment gap은 해결 못함**

훈련 엔진 쪽 objective에 맞춰 parameter θ를 최적화해도
Rollout 엔진의 분포는 여전히 θ에 대해 다르게 동작함 → 성능 손실 지속됨. ([[arXiv](https://arxiv.org/pdf/2510.26788)][2])

### (2) 중요도 샘플링 기반 fix는 **variance가 너무 큼**

Long sequences 때문에 importance ratios 스케일이 커지고 variance 는 커지고 → 느려지고 불안함. ([[arXiv](https://arxiv.org/pdf/2510.26788)][2])

### (3) 추가 forward pass 때문에 비용 ⬆

파라미터 업데이트마다 extra 통계 필요 → expensive. ([[arXiv](https://arxiv.org/pdf/2510.26788)][2])

따라서 **수치적 미스매치를 근본적으로 없애는 것이 훨씬 더 효과적**이라는 것이 이 논문의 주장. ([[LinkedIn](https://www.linkedin.com/posts/benjamin-marie-a992b816b_rl-fine-tuning-for-llms-might-be-breaking-activity-7390076053228191744-_zv3?utm_source=chatgpt.com)][7])

---

## 📊 **수식 관점 (간단 policy gradient)**

Policy gradient 실질 objective는:

$$
\nabla_\theta J(\theta) = E_{y\sim \pi(·|x,θ)}\left[\nabla_\theta \log \pi(y|x,θ) \cdot R(x,y)\right]
$$

**하지만** 실제로는 training 엔진 π 대신 inference 엔진 μ에서 샘플함 → 이 mismatch 가 gradient bias를 생성:

$$
\nabla_\theta J_{\text{biased}} = E_{y\sim μ}\left[\nabla_\theta \log \pi(y|x,θ) \cdot R(x,y)\right] \neq \nabla_\theta J(\theta)
$$

– BF16 에서는 π와 μ가 수치적으로 멀어져서 bias가 커지며,
– FP16 에서는 π≈μ 로 가까워져서 bias가 거의 사라짐. ([[arXiv](https://arxiv.org/pdf/2510.26788)][2])

---

## 📌 **핵심 Takeaways**

✔ Training-Inference mismatch 문제는 사실 **precision mismatch 문제** 임. ([[arXiv](https://arxiv.org/abs/2510.26788?utm_source=chatgpt.com)][1])
✔ BF16의 넓은 dynamic range는 **pre-training에서 좋은데, fine-tuning RL에서는 detrimental**. ([[Studocu](https://www.studocu.com/en-us/document/cornell-university/computer-science-colloquium/fp16-precision-in-reinforcement-learning-addressing-mismatch-issues/144032566?utm_source=chatgpt.com)][8])
✔ FP16으로 전환하면 **정확도 + 안정성 + convergence speed** 모두 개선됨. ([[LinkedIn](https://www.linkedin.com/posts/benjamin-marie-a992b816b_rl-fine-tuning-for-llms-might-be-breaking-activity-7390076053228191744-_zv3?utm_source=chatgpt.com)][7])
✔ 수치적으로 π와 μ를 맞추는 것이 중요 — algorithmic fixes보다 본질적임. ([[LinkedIn](https://www.linkedin.com/posts/sanket758_defeating-the-traininginference-mismatch-activity-7394467360755060736-OmgA?utm_source=chatgpt.com)][3])

---

## 🤔 **ML-centric 논쟁거리**

### 💡 Why wasn’t FP16 the default before?

* Pre-Training의 dynamic range 문제 때문에 대부분 BF16/Mixed precision 선택
* FP16은 overflow/underflow 위험 때문에 전통적으로 보수적 선택 ↓

### 🔁 Does this apply to *all* RL fine-tuning?

* 아직 emerging work
* Sequence 길이 / reward variance sensitivity 등에서는 추가 study 필요

### 📌 Broader implication

Precision itself이 **training dynamics**와 최종 model behavior에 거의 결정적인 영향을 줄 수 있다는 점은,
RL/LLM optimization theory 측면에서 매우 중요한 발견.

---

필요하면 **내가 논문의 수식 파트(importance sampling, bias/variance breakdown)** 를 하나씩 세세하게 풀어줄게.

[1]: https://arxiv.org/abs/2510.26788?utm_source=chatgpt.com "Defeating the Training-Inference Mismatch via FP16"
[2]: https://arxiv.org/pdf/2510.26788 "Defeating the Training-Inference Mismatch via FP16"
[3]: https://www.linkedin.com/posts/sanket758_defeating-the-traininginference-mismatch-activity-7394467360755060736-OmgA?utm_source=chatgpt.com "Defeating the Training–Inference Mismatch via FP16"
[4]: https://www.emergentmind.com/papers/2510.26788?utm_source=chatgpt.com "Defeating Training-Inference Mismatch via FP16"
[5]: https://arxiv.org/pdf/2510.26788?utm_source=chatgpt.com "Defeating the Training-Inference Mismatch via FP16"
[6]: https://github.com/sail-sg/Precision-RL?utm_source=chatgpt.com "Defeating the Training-Inference Mismatch via FP16"
[7]: https://www.linkedin.com/posts/benjamin-marie-a992b816b_rl-fine-tuning-for-llms-might-be-breaking-activity-7390076053228191744-_zv3?utm_source=chatgpt.com "Benjamin Marie's Post"
[8]: https://www.studocu.com/en-us/document/cornell-university/computer-science-colloquium/fp16-precision-in-reinforcement-learning-addressing-mismatch-issues/144032566?utm_source=chatgpt.com "FP16 Precision in Reinforcement Learning"


# Q

```
bf16으로 트레이닝하고 인퍼런스하는것보다, fp16으로 트레이닝하고 인퍼런스하는게 더 좋다는거지? 
대학에서 대규모로 실험 불가능했을것 같은데, 믿어도 되나? 
bf16과 fp16의 range는 어떻게 되고, 보통 LLM의 parameter의 range와 activation의 range가 어떻게 되지? 
fp16 range가 그것을 충분히 커버한다면, 이론적으로는 말이 되는것 같음.
```

<html><head></head><body><p>요약부터 정확히 말하면:</p><p><strong>이 논문의 주장 범위 안에서는</strong></p><blockquote><p><strong>BF16으로 train+infer 하는 것보다, FP16으로 train+infer 하는 것이 RL fine-tuning에서는 더 낫다</strong><br>가 맞다.<br>다만 <strong>“언제나, 모든 학습에서”는 아니다</strong>. 전제와 한계를 분명히 봐야 한다.</p></blockquote><p>아래를 순서대로 보자.</p><hr><h2>1️⃣ “대학에서 이 정도 실험 가능했을까?” — 신뢰성 판단</h2><p>이 논문이 비교적 <strong>믿을 만한 이유</strong>와 <strong>조심해야 할 이유</strong>를 분리해서 보자.</p><h3>✔️ 신뢰 쪽 근거</h3><ul><li><p>이건 <strong>새 알고리즘</strong>이 아니라 <strong>precision switch</strong>다<br>→ hidden trick 가능성 낮음</p></li><li><p>효과가 <strong>qualitative</strong>가 아니라 <strong>quantitative</strong><br>→ “mismatch 24× 감소”, reward curve 안정화 등</p></li><li><p>여러 RL 알고리즘(GRPO/PPO류), 여러 모델에서 <strong>일관된 방향성</strong></p></li><li><p>주장 메커니즘이 <strong>수치해석적으로 명확</strong>함<br>→ “mantissa bits → logit rounding → sampling divergence”</p></li></ul><p>이건 <strong>small-scale에서도 관찰 가능한 현상</strong>이다.<br>대학 환경에서도 충분히 “방향성” 검증 가능.</p><h3>⚠️ 조심해야 할 점</h3><ul><li><p><strong>pretraining</strong>에 대한 주장 아님</p></li><li><p><strong>very deep / very wide MoE</strong>에서 overflow corner case는 충분히 커버 못했을 가능성</p></li><li><p>TPU vs GPU 차이, kernel 차이, fused op 차이까지 완전 통제했는지는 불명</p></li></ul><p>👉 결론:<br><strong>RL fine-tuning phase에 한정하면, 신뢰 가능한 주장</strong><br><strong>pretraining까지 일반화하면 위험</strong></p><hr><h2>2️⃣ BF16 vs FP16: 숫자 범위 정확히 보자</h2><h3>Floating-point format</h3>

Format | Exponent | Mantissa | Max | Min normal
-- | -- | -- | -- | --
FP16 | 5 | 10 | ~6.55 × 10⁴ | ~6.1 × 10⁻⁵
BF16 | 8 | 7 | ~3.39 × 10³⁸ | ~1.18 × 10⁻³⁸


<p>핵심:</p><ul><li><p><strong>BF16 = range monster, precision poor</strong></p></li><li><p><strong>FP16 = precision good, range narrow</strong></p></li></ul><hr><h2>3️⃣ LLM 파라미터와 activation의 실제 range</h2><p>이게 제일 중요한 포인트다.</p><h3>3.1 파라미터 (weights)</h3><p>LLM에서 (LayerNorm, RMSNorm 이후 기준):</p><ul><li><p>대부분 weight 값:</p><pre><code>|W| ∈ [1e-3, 1e-1]
</code></pre></li><li><p>아주 큰 outlier도:</p><pre><code>|W| ≲ O(1)
</code></pre></li></ul><p>→ <strong>FP16 range 안에 완전히 들어감</strong></p><h3>3.2 Activation (post-norm 기준)</h3><p>Norm 이후 activation 분포:</p><ul><li><p>평균 ≈ 0</p></li><li><p>std ≈ 1</p></li><li><p>대부분:</p><pre><code>|a| &lt; 5
</code></pre></li></ul><p>QKV projection 이후:</p><ul><li><p>attention logits:</p><pre><code>dot(q,k)/sqrt(d) ≈ O(1 ~ 10)
</code></pre></li></ul><p>Softmax input:</p><ul><li><p>일반적으로 <strong>clipped or stabilized</strong></p></li></ul><p>👉 <strong>FP16 overflow가 발생할 이유가 거의 없음</strong></p><hr><h2>4️⃣ 그렇다면 BF16이 왜 필요했나?</h2><h3>Pretraining에서는 다르다</h3><p>Pretraining에서는:</p><ul><li><p>gradient scale이 크다</p></li><li><p>early stage activation 폭주 가능</p></li><li><p>mixed precision scaling 복잡</p></li></ul><p>그래서:</p><ul><li><p><strong>BF16 = 안전</strong></p></li><li><p><strong>FP16 = fragile</strong></p></li></ul><p>하지만 <strong>RL fine-tuning</strong>은:</p><ul><li><p>이미 pretrained</p></li><li><p>scale stabilized</p></li><li><p>optimizer step 작음</p></li><li><p>logit-level 차이가 성능에 직결</p></li></ul><p>→ <strong>precision이 range보다 중요해짐</strong></p><hr><h2>5️⃣ 왜 FP16이 training–inference mismatch를 줄이나?</h2><h3>핵심 메커니즘 (중요)</h3><p>LLM sampling에서:</p><pre><code>logits → softmax → categorical sample
</code></pre><p>여기서:</p><ul><li><p>logit 차이 <strong>1e-3 ~ 1e-2</strong> 만 있어도</p></li><li><p><strong>argmax/top-k boundary가 바뀜</strong></p></li></ul><p>BF16:</p><ul><li><p>mantissa 7 bits</p></li><li><p>logit rounding coarse</p></li><li><p>kernel/engine마다 rounding 다름</p></li></ul><p>FP16:</p><ul><li><p>mantissa 10 bits</p></li><li><p>rounding 훨씬 stable</p></li><li><p>train vs infer kernel 차이 줄어듦</p></li></ul><p>👉 결과:</p><pre><code>π_train(y|x) ≈ π_infer(y|x)
</code></pre><p>RL에서는 이게 <strong>치명적으로 중요</strong>함.</p><hr><h2>6️⃣ 이론적으로 말이 되나?</h2><h3>네 직감이 정확하다</h3><blockquote><p>fp16 range가 충분히 LLM parameter + activation을 커버한다면,<br>precision이 높은 쪽이 맞는 선택 아닌가?</p></blockquote><p>✔️ <strong>맞다. 이론적으로도 정합적이다.</strong></p><p>RL fine-tuning objective:</p><pre><code>E_{y~πθ}[ R(y) ]
</code></pre><p>Sampling distribution mismatch는:</p><ul><li><p>gradient bias</p></li><li><p>KL drift</p></li><li><p>reward collapse</p></li></ul><p>→ <strong>precision mismatch = policy mismatch</strong></p><p>이 논문은 사실:</p><blockquote><p>“RL은 numerical analysis problem이다”<br>라고 말하는 것에 가깝다.</p></blockquote><hr><h2>7️⃣ 실무 관점에서의 합리적 결론</h2><h3>내가 권하는 stance</h3><ul><li><p>Pretraining:<br>→ <strong>BF16 / mixed</strong></p></li><li><p>RL fine-tuning (PPO/GRPO/GSPO):<br>→ <strong>FP16 train + FP16 infer</strong></p></li><li><p>단, 반드시:</p><ul><li><p>loss scale 안정성 체크</p></li><li><p>NaN guard</p></li><li><p>attention logits clamp 여부 확인</p></li></ul></li></ul><h3>더 강한 테스트 방법</h3><p>네가 진짜 의심된다면:</p><ol><li><p>same checkpoint</p></li><li><p>same seed</p></li><li><p>BF16 vs FP16</p></li><li><p>rollout token divergence rate 측정</p></li></ol><p>이건 <strong>대규모 실험 없어도 검증 가능</strong>하다.</p><hr><h2>한 줄 요약</h2><ul><li><p><strong>논문 주장: 조건부로 매우 합리적</strong></p></li><li><p><strong>FP16 range는 LLM fine-tuning에 충분</strong></p></li><li><p><strong>RL에서는 precision &gt; range</strong></p></li><li><p>이건 trick이 아니라 <strong>수치해석적 필연</strong></p></li></ul><p>원하면 다음으로:</p><ul><li><p>“TPU에서는 왜 이 효과가 더/덜 나타날까”</p></li><li><p>“bf16+fp32 accumulator면 충분하지 않나?”</p></li><li><p>“CAR / blockwise decoding에서도 같은 현상 생길까”</p></li></ul><p>어디로 더 파볼까?</p></body></html>


# Q

```
softmax로 FP16을 지지하는건 이상한데? 트레이닝 인퍼런스 둘다 softmax같은건 fp32로 upcasting해서 하지 않나?
그리고 weight, activation은 fp16 range가 잘 커버하는것 같은데, gradient range는 어떻게 되지? 어짜피 gradient clipping을 보통하니깐, fp16 range가 커버할것 같은데? 
max는 커버할것 같은데, min이 6e-5이라 힘들어 보이기도 하네. weight도 0아니면 6e-5여야해서 빡세보이긴 한다.
```

좋은 포인트들이고, 이 질문들 덕분에 **이 논문의 주장 중 “진짜 핵심”과 “겉으로 오해되기 쉬운 부분”을 정확히 분리**할 수 있다.
결론부터 말하면, 네 의심은 상당 부분 **맞다**. 그리고 그 위에서 이 논문이 실제로 말하고 있는 지점은 조금 더 미묘하다.

아래를 차근차근 보자.

---

## 1️⃣ “softmax는 어차피 FP32로 하지 않나?” → **맞다**

### 현실의 구현

대부분의 LLM 프레임워크에서:

* `softmax`, `log_softmax`
* attention score normalization
* cross entropy

는 **FP32로 upcast**해서 계산한다.
이건 GPU, TPU 모두 거의 사실이다.

그래서

> “FP16이 softmax 때문에 더 안정적이다”
> 라는 해석은 **틀렸다**.

### 그렇다면 softmax가 어디서 영향을 받나?

softmax 자체는 FP32지만, **그 입력 logits는 FP16/BF16에서 만들어진다**.

즉:

```
FP16/BF16 matmul → logits (rounded)
→ FP32 softmax
```

이때 이미 **logit 값 자체가 다르다**.

softmax는 비선형이라:

* logit 차이 1e-3
* top-k boundary 근처
* temperature < 1

이면 **sample 결과가 달라진다**.

그래서 핵심은:

> softmax precision이 아니라 **softmax 입력의 rounding error**

---

## 2️⃣ weight / activation range는 FP16로 충분한가? → **그렇다**

이건 네 말이 정확하다.

### weight

* 대부분:

  ```
  |W| ~ 1e-3 ~ 1e-1
  ```
* outlier도:

  ```
  |W| < O(1)
  ```

### activation (post-norm)

* mean ≈ 0
* std ≈ 1
* tail:

  ```
  |a| < 5 ~ 10
  ```

→ **FP16 max (6.5e4)** 는 과분하다.

---

## 3️⃣ 진짜 민감한 건 gradient다

여기서부터가 중요하다.

### FP16 문제의 본질

FP16의 가장 큰 약점은 **min normal ≈ 6e-5** 가 아니라:

* subnormal 영역
* denorm flushing
* mantissa 해상도

### Gradient의 실제 분포

RL fine-tuning에서 gradient는:

* 평균 매우 작음
* 많은 파라미터에서:

  ```
  |g| ~ 1e-7 ~ 1e-4
  ```
* 특히:

  * log-prob gradient
  * advantage-weighted gradient
  * entropy term

### Gradient clipping은 max만 막는다

gradient clipping은:

```
||g|| > threshold → scale down
```

이지,

```
|g| < eps → 살려준다
```

가 아니다.

즉:

* **max overflow는 방지**
* **min underflow는 방치**

---

## 4️⃣ “그럼 FP16에서 gradient 다 죽는 거 아냐?” → **보통은 안 죽는다**

이 부분이 미묘하다.

### 이유 1: master weights

실제 훈련은 거의 항상:

* FP16 forward/backward
* **FP32 master weight**
* FP32 optimizer state

즉:

```
FP16 grad → cast → FP32 accumulate
```

### 이유 2: loss scaling

loss scaling으로:

```
g_scaled = g × S
```

해서 subnormal 회피.

### 이유 3: RL fine-tuning의 특성

* step size 작음
* 이미 pretrained
* gradient variance 낮음

그래서:

> FP16 gradient underflow가 catastrophic 하지는 않다

---

## 5️⃣ 그럼 BF16이 gradient에 더 좋지 않나?

### 이론적으로는 그렇다

BF16:

* min normal ~1e-38
* underflow 거의 없음

### 그런데 RL에서는 다른 문제가 생긴다

BF16의 mantissa는 **7 bits** 뿐이다.

gradient update에서:

```
W_new = W_old - lr * g
```

여기서:

* `lr * g` 가 weight 대비 아주 작으면
* **BF16에서는 rounding되어 0으로 사라짐**
* FP16에서는 살아남는 경우가 많다

즉:

* BF16은 “작은 update를 무시”
* FP16은 “작은 update를 반영”

RL fine-tuning에서는 이게 중요하다.

---

## 6️⃣ Training–Inference mismatch의 진짜 정체

이 논문의 핵심은 사실 이거다:

> mismatch의 주범은
> “softmax precision”도 아니고
> “overflow”도 아니고
> **logit-level rounding inconsistency**

특히:

* train engine
* inference engine
* fused kernel
* different reduction order

이 조합에서:

* BF16은 mantissa 부족으로 drift가 커지고
* FP16은 drift가 작다

그래서:

```
π_train ≈ π_infer
```

가 FP16에서 더 잘 성립한다.

---

## 7️⃣ 네가 제기한 “min 6e-5 문제”에 대한 정확한 답

### weight가 0 아니면 6e-5여야 하는가?

아니다.

FP16은:

* subnormal 지원
* denorm 가능
* 그리고 대부분은 FP32 master weight

그래서:

* 실제 weight 해상도는 FP32
* FP16은 **transport format**에 가깝다

이건 audio token이 semantic이 아니라 transport unit이라는 네 생각과 구조적으로 같다.

---

## 8️⃣ 정리하면

네 질문을 기준으로 정확히 답하면:

* softmax FP16 지지 논리는 틀렸다
* weight/activation range는 FP16로 충분하다
* gradient max는 clipping으로 해결된다
* gradient min은 loss scaling + FP32 master로 보완된다
* BF16은 range는 좋지만 **미세한 update를 죽인다**
* RL fine-tuning에서는 **precision이 훨씬 중요**

그래서 이 논문의 주장은:

> “FP16이 더 정확해서 좋다”가 아니라
> **“FP16이 더 일관된 정책을 만든다”**

라는 쪽이 정확하다.

---

## 한 줄 요약

이건 softmax나 overflow 문제가 아니라
**“logit와 update의 미세한 수치 일관성 문제”**다.

그리고 RL에서는 그 미세한 차이가 전부다.

# Q

```
어짜피 gradient는 stochastic gradient니 precision이 중요할것 같지는 않아, bf16도 괜찮을것 같음.
따라서 pretrain도
* master weight: fp32
* forward: fp16
* backward: bf16
* optimizer: fp32
가 좋은 sweet spot같은데?
```

좋은 정리이고, 방향성 자체는 **꽤 합리적**하다.
다만 네가 제안한 세팅은 **이론적으로는 그럴듯하지만**, 실제 시스템에서는 **조심해야 할 미묘한 함정**이 몇 개 있다. 그걸 정확히 짚어볼게.

---

## 0️⃣ 먼저 큰 그림 결론

네 제안:

```
master weight: FP32
forward: FP16
backward: BF16
optimizer: FP32
```

👉 **“pretraining에서의 안정성 + throughput + 수치 안전성” 관점에서는 reasonable**
👉 하지만 **항상 sweet spot은 아니고**, 특히 backward를 BF16으로 두는 선택은 **득보다 실이 될 수 있는 구간**이 분명히 있다.

아래에서 왜 그런지 정확히 분해해보자.

---

## 1️⃣ “gradient는 stochastic하니 precision 중요하지 않다” → 반만 맞음

이 문장은 **통계적 관점에서는 맞고**, **수치해석 관점에서는 틀릴 수 있다**.

### 왜 맞는가 (통계적 관점)

* SGD는 본질적으로 noisy
* gradient의 **sign + relative scale**만 유지되면 수렴
* 그래서:

  * FP16
  * BF16
  * even 8-bit optimizer
    도 돌아간다

### 왜 틀릴 수 있는가 (수치적 관점)

SGD가 stochastic하다는 건:

> “noise가 있어도 된다”
> 이지
> “systematic bias가 있어도 된다”
> 는 아니다.

BF16 backward에서 문제 되는 건 **random noise**가 아니라:

* mantissa 부족으로 인한 **systematic zeroing**
* 작은 gradient component의 **방향성 소실**

이건 noise가 아니라 **bias**다.

---

## 2️⃣ backward를 BF16으로 두었을 때의 핵심 문제

### BF16 backward의 실제 동작

* accumulator는 FP32일 수 있음
* 하지만 **element-wise gradient 계산은 BF16**
* 특히:

  * layernorm backward
  * attention softmax backward
  * residual path gradient

여기서 자주 생기는 현상:

```
g_i ≈ 1e-6 ~ 1e-4
BF16 mantissa (7 bits) → rounding → 0
```

이건 clipping으로도, loss scaling으로도 **못 살린다**.

왜냐면:

* loss scaling은 underflow를 막지
* **rounding-to-zero는 막지 못함**

---

## 3️⃣ FP16 backward가 의외로 괜찮은 이유

직관과 다르게:

* FP16은 min normal이 크지만
* **mantissa가 더 많다 (10 bits)**

그래서:

* small gradient는 subnormal로 살아남고
* sign + relative magnitude가 유지된다

즉:

* FP16 backward는 noisy하지만
* BF16 backward는 **sparse해지기 쉽다**

이건 특히:

* transformer 깊어질수록
* late-layer fine structure learning에서
  문제가 된다.

---

## 4️⃣ 네 세팅이 “좋은 sweet spot”이 되는 조건

네가 제안한 세팅이 **좋게 작동하는 조건**은 명확하다.

### 잘 작동하는 경우

* very early pretraining
* gradient scale이 큰 구간
* 모델이 아직 거칠게 학습 중
* loss landscape가 smooth

이때는:

```
FP16 forward + BF16 backward
```

가:

* overflow 안전
* 안정적
* throughput 좋음

### 안 좋은 경우

* late-stage pretraining
* instruction tuning
* RL fine-tuning
* representation polishing 단계

이때는:

* 작은 gradient가 중요
* BF16 backward가 learning signal을 죽일 수 있음

---

## 5️⃣ 그래서 실무에서 더 보편적인 “진짜 sweet spot”

실제로 대규모 LLM에서 많이 쓰이는 안정적인 구성은:

### Option A (보수적, 안정)

```
master: FP32
forward: BF16
backward: BF16
optimizer: FP32
```

### Option B (precision-biased)

```
master: FP32
forward: FP16
backward: FP16
optimizer: FP32
```

### Option C (혼합, 가장 까다로움)

```
master: FP32
forward: FP16
backward: FP16
critical ops (LN, softmax): FP32
optimizer: FP32
```

👉 **forward FP16 + backward BF16**은
생각보다 **메인스트림은 아니다**.

---

## 6️⃣ 네 intuition이 맞는 지점과 어긋나는 지점

### 네 intuition이 맞는 부분

* pretraining에서는 range 안정성이 중요
* master FP32는 필수
* optimizer FP32는 필수
* gradient clipping은 max 문제를 해결

### 네 intuition이 위험한 부분

* “stochastic gradient니까 precision은 중요하지 않다”
* backward에서 mantissa 손실을 과소평가

SGD는 noisy해도 되지만:

> **consistent한 noise**를 원하지
> **방향성 제거**를 원하지 않는다.

---

## 7️⃣ 현실적인 추천

**pretraining 기준으로 내가 추천한다면**:

### safest

```
FP32 master
BF16 forward
BF16 backward
FP32 optimizer
```

### throughput + quality 균형

```
FP32 master
FP16 forward
FP16 backward
FP32 optimizer
```

### 네가 제안한 세팅은

* “early pretrain warmup”에는 좋고
* “full run default”로는 위험

---

## 마지막 한 줄 요약

네 제안은 **이론적으로 합리적인데**,
**BF16 backward가 작은 gradient를 구조적으로 죽일 수 있다는 점**을 간과하고 있다.

SGD가 stochastic하다고 해서
**precision이 중요하지 않은 건 아니다**.

중요한 건:

> noise vs bias
> 이고, BF16 backward는 bias를 만든다.

이건 취향 문제가 아니라 **수치해석 문제**다.

