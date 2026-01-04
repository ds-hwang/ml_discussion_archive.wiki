[mHC: Manifold-Constrained Hyper-Connections](https://arxiv.org/abs/2512.24880)

# Q
```
mHC: Manifold-Constrained Hyper-Connections https://arxiv.org/abs/2512.24880 이해시켜줘. 새 아키텍쳐를 제안했는데, 재현 가능할정도로 이해시켜줘. 수도코드도 보여줘
```

좋아. 이 논문에서 “새 아키텍처”라고 부르는 mHC는, 핵심적으로는 **Residual stream을 n개로 늘린 Hyper-Connections(HC)** 위에, 그중 가장 위험한 **residual mixing 행렬 (H^{res}_l)** 을 **특정 manifold(여기서는 doubly stochastic matrices, Birkhoff polytope)** 로 **projection** 해서 “identity mapping 성질(안정적인 신호 보존)”을 되살리는 설계야. ([[arXiv](https://arxiv.org/pdf/2512.24880)][1])

아래는 재현 가능한 수준으로, 수식과 텐서 shape 기준으로 설명할게.

---

## 0) 기본: HC가 뭘 바꾸는가

표준 residual은
[
x_{l+1} = x_l + F(x_l)
]
인데, HC는 residual “통로”를 n개 스트림으로 확장해서 (x_l \in \mathbb{R}^{n\times C}) 로 만든 뒤, 한 레이어에서 다음처럼 업데이트해. ([[arXiv](https://arxiv.org/pdf/2512.24880)][1])

[
x_{l+1} = H^{res}_l x_l ;+; (H^{post}_l)^\top , F(H^{pre}_l x_l, W_l)
]

* (H^{pre}_l \in \mathbb{R}^{1\times n}): n개 스트림을 1개로 “모아서” 블록 (F) 입력 (C) 차원으로 만듦
* (H^{post}_l \in \mathbb{R}^{1\times n}): 블록 출력 (C) 를 n개 스트림으로 “뿌림”
* (H^{res}_l \in \mathbb{R}^{n\times n}): residual stream 내부에서 스트림끼리 섞는 행렬 ([[arXiv](https://arxiv.org/pdf/2512.24880)][1])

문제는, (H^{res}) 를 unconstrained learnable로 두면 여러 레이어 곱해질 때 신호 평균/노름이 폭주하거나 사라질 수 있다는 것. ([[arXiv](https://arxiv.org/pdf/2512.24880)][1])

---

## 1) mHC의 핵심: (H^{res}_l) 를 “doubly stochastic”로 강제

mHC는 (H^{res}_l) 를 **doubly stochastic matrix** 로 제한해:

* 원소는 non-negative
* 각 row sum = 1
* 각 column sum = 1 ([[arXiv](https://arxiv.org/pdf/2512.24880)][1])

이 집합이 Birkhoff polytope(perm matrix들의 convex hull)라서,
결과적으로 (H^{res}_l x_l) 이 “스트림들의 convex combination”이 되고,
스펙트럴 노름이 1 이하라서 non-expansive가 되어 안정성이 좋아진다는 논리야. ([[arXiv](https://arxiv.org/pdf/2512.24880)][1])

또 중요한 포인트: doubly stochastic 집합은 행렬 곱에 대해 closure라서, 여러 레이어를 거친 composite mapping도 계속 doubly stochastic로 남아서 깊어져도 안정성이 유지된다고 주장해. ([[arXiv](https://arxiv.org/pdf/2512.24880)][1])

---

## 2) 실제 구현 디테일: 이 행렬들을 “어떻게 계산”하나

여기가 재현의 핵심인데, 논문이 Eq.(7)-(9)로 꽤 명확히 써놨어. ([[arXiv](https://arxiv.org/pdf/2512.24880)][1])

### 입력 텐서

* 레이어 입력 residual stream: (x_l \in \mathbb{R}^{n\times C})

좋아. **2.1 단원만 수식이 안 깨지게, 재현 가능한 형태로 다시 깔끔하게** 써줄게.
아래는 **논문 그대로의 계산 그래프**를 기준으로, 기호와 shape을 명확히 정리한 버전이야.

---

## 2.1 Dynamic Hyper-Connection 생성 (수식 정리 버전)

이 단계의 목표는, 현재 레이어의 residual stream 상태
[
x_l \in \mathbb{R}^{n \times C}
]
로부터 **세 개의 hyper-connection 행렬**
[
H^{pre}_l,; H^{post}_l,; H^{res}_l
]
의 **raw logits**를 생성하는 것이다.

---

### Step 1. Residual stream flatten

먼저 residual stream을 하나의 벡터로 펼친다.

[
\bar{x}_l = \mathrm{vec}(x_l)
]

* shape:
  [
  \bar{x}_l \in \mathbb{R}^{1 \times (nC)}
  ]

여기서 `vec`은 단순한 reshape이며, 스트림 차원과 채널 차원을 모두 펼친다.

---

### Step 2. RMSNorm 적용

flatten된 벡터에 RMSNorm을 적용한다.

[
\bar{x}'_l = \mathrm{RMSNorm}(\bar{x}_l)
]

* shape 유지:
  [
  \bar{x}'_l \in \mathbb{R}^{1 \times (nC)}
  ]

이 단계의 목적은 **scale 안정화**이며, 이후 hyper-network가 너무 큰 logit을 만들지 않게 한다.

---

### Step 3. Linear projection으로 raw logits 생성

정규화된 벡터 (\bar{x}'_l)를 세 개의 linear map에 통과시킨다.

#### (a) Pre-connection logits

[
\tilde{H}^{pre}_l
= \alpha^{pre}_l \cdot \big( \bar{x}'_l , \phi^{pre}_l \big) + b^{pre}_l
]

* (\phi^{pre}_l \in \mathbb{R}^{(nC) \times n})

* (\alpha^{pre}_l \in \mathbb{R}^{1 \times n})

* (b^{pre}_l \in \mathbb{R}^{1 \times n})

* 결과 shape:
  [
  \tilde{H}^{pre}_l \in \mathbb{R}^{1 \times n}
  ]

---

#### (b) Post-connection logits

[
\tilde{H}^{post}_l
= \alpha^{post}_l \cdot \big( \bar{x}'_l , \phi^{post}_l \big) + b^{post}_l
]

* (\phi^{post}_l \in \mathbb{R}^{(nC) \times n})

* (\alpha^{post}_l \in \mathbb{R}^{1 \times n})

* (b^{post}_l \in \mathbb{R}^{1 \times n})

* 결과 shape:
  [
  \tilde{H}^{post}_l \in \mathbb{R}^{1 \times n}
  ]

---

#### (c) Residual-mixing logits

[
\tilde{H}^{res}_l
= \alpha^{res}_l \cdot \big( \bar{x}'_l , \phi^{res}_l \big) + b^{res}_l
]

* (\phi^{res}_l \in \mathbb{R}^{(nC) \times (n^2)})
* (\alpha^{res}_l \in \mathbb{R}^{1 \times 1}) (또는 scalar)
* (b^{res}_l \in \mathbb{R}^{n \times n})

먼저 결과를 벡터로 계산한 뒤 reshape한다.

[
\tilde{H}^{res}_l
;;\xrightarrow{\text{reshape}};;
\tilde{H}^{res}_l \in \mathbb{R}^{n \times n}
]

---

### 요약 (2.1의 출력)

이 단계가 끝나면 다음 세 개의 **unconstrained raw logits**를 얻는다.

* (\tilde{H}^{pre}_l \in \mathbb{R}^{1 \times n})
* (\tilde{H}^{post}_l \in \mathbb{R}^{1 \times n})
* (\tilde{H}^{res}_l \in \mathbb{R}^{n \times n})

이들은 **아직 제약을 만족하지 않으며**,
다음 2.2 단원에서 각각

* sigmoid
* scaled sigmoid
* Sinkhorn-Knopp projection

을 통해 manifold 제약을 적용한다.

---

### 핵심 직관 (짧게)

* 2.1은 **“현재 residual 상태 → 다음 레이어에서 쓸 mixing rule 생성”** 단계
* hyper-connection 자체가 **data-dependent**로 변함
* 아직 안정성은 없음 → 안정성은 전부 **2.2의 manifold projection**에서 보장됨

---

원하면 다음으로:

* **왜 (H^{post})만 (2\sigma(\cdot)) 인지**
* **왜 (H^{res})만 doubly stochastic여야 하는지**
* **이 구조가 실제로 identity mapping을 어떻게 보존하는지 (spectral 관점)**

중 하나를 이어서 더 파줄게.


### 2.2. manifold projection / constraint 적용 (Eq. 8-9)

최종 constrained mapping은:

* (H^{pre}_l = \sigma(\tilde H^{pre}_l))  (non-negative 강제) ([[arXiv](https://arxiv.org/pdf/2512.24880)][1])
* (H^{post}_l = 2\sigma(\tilde H^{post}_l)) (non-negative + 스케일 2) ([[arXiv](https://arxiv.org/pdf/2512.24880)][1])
* (H^{res}_l = \mathrm{SinkhornKnopp}(\tilde H^{res}_l)) ([[arXiv](https://arxiv.org/pdf/2512.24880)][1])

Sinkhorn-Knopp는:

* 먼저 (M^{(0)} = \exp(\tilde H^{res}_l)) 로 양수화
* row normalize, column normalize를 번갈아 반복해서 doubly stochastic로 수렴 ([[arXiv](https://arxiv.org/pdf/2512.24880)][1])
* 실험에서는 반복 횟수 (t_{max}=20) 사용 ([[arXiv](https://arxiv.org/pdf/2512.24880)][1])

---

## 3) 레이어 forward가 실제로 어떻게 생겼나 (shape까지)

이제 forward를 텐서 shape로 쓰면 재현이 쉽다.

* (x: [n, C])
* (Hpre: [1, n])
* (Hpost: [1, n])
* (Hres: [n, n])

1. 블록 입력 만들기:
   [
   u = H^{pre} x ;;;\Rightarrow;; u \in \mathbb{R}^{1\times C}
   ]
   (스트림 가중합으로 C-dim 입력 만들기)

2. 본체 블록:
   [
   y = F(u) \in \mathbb{R}^{1\times C}
   ]

3. 블록 출력을 스트림으로 뿌리기:
   [
   v = (H^{post})^\top y ;;;\Rightarrow;; v \in \mathbb{R}^{n\times C}
   ]

4. residual mixing:
   [
   r = H^{res} x ;;;\Rightarrow;; r \in \mathbb{R}^{n\times C}
   ]

5. 합치기:
   [
   x_{next} = r + v
   ]

이 구조 자체는 HC 식 Eq.(3) 그대로고, mHC는 여기서 (H^{res}) 를 doubly stochastic로 강제하는 게 핵심이야. ([[arXiv](https://arxiv.org/pdf/2512.24880)][1])

---

## 4) 수도코드: PyTorch/JAX 스타일로 바로 구현 가능한 형태

아래는 논문 Eq.(7)-(9) 그대로를 구현하는 최소 pseudocode야.

```python
def sinkhorn_knopp(logits: Tensor, iters: int = 20, eps: float = 1e-6) -> Tensor:
    """
    logits: [n, n]
    returns: doubly stochastic matrix [n, n]
    """
    M = exp(logits)  # elementwise, make positive  (Eq. 8-9)  :contentReference[oaicite:18]{index=18}
    for _ in range(iters):
        # row normalize: each row sums to 1
        M = M / (M.sum(axis=-1, keepdims=True) + eps)
        # col normalize: each col sums to 1
        M = M / (M.sum(axis=-2, keepdims=True) + eps)
    return M  # approx doubly stochastic


class mHCBlock:
    def __init__(self, C: int, n: int):
        self.C = C
        self.n = n

        # linear projections for dynamic mappings (Eq. 7) :contentReference[oaicite:19]{index=19}
        self.phi_pre  = Linear(in_dim=n*C, out_dim=n)     # [nC -> n]
        self.phi_post = Linear(in_dim=n*C, out_dim=n)     # [nC -> n]
        self.phi_res  = Linear(in_dim=n*C, out_dim=n*n)   # [nC -> n^2]

        # per-layer learnable scales and biases in Eq.(7) :contentReference[oaicite:20]{index=20}
        self.alpha_pre  = Parameter(shape=[1, n])
        self.alpha_post = Parameter(shape=[1, n])
        self.alpha_res  = Parameter(shape=[1, 1])  # could be scalar or [1, n*n]

        self.b_pre  = Parameter(shape=[1, n])
        self.b_post = Parameter(shape=[1, n])
        self.b_res  = Parameter(shape=[n, n])

        self.F = TransformerSubLayer(C)  # attention+ffn etc

    def __call__(self, x: Tensor) -> Tensor:
        """
        x: [n, C]  (HC residual stream) :contentReference[oaicite:21]{index=21}
        returns: [n, C]
        """
        # (1) flatten + RMSNorm (Eq. 7) :contentReference[oaicite:22]{index=22}
        x_bar = x.reshape([1, self.n * self.C])
        x_bar = RMSNorm(x_bar)

        # (2) raw mappings (Eq. 7) :contentReference[oaicite:23]{index=23}
        Hpre_tilde  = self.alpha_pre  * self.phi_pre(x_bar)  + self.b_pre     # [1, n]
        Hpost_tilde = self.alpha_post * self.phi_post(x_bar) + self.b_post    # [1, n]
        Hres_tilde  = self.alpha_res  * self.phi_res(x_bar)                  # [1, n^2]
        Hres_tilde  = Hres_tilde.reshape([self.n, self.n]) + self.b_res      # [n, n]

        # (3) constraints / projection (Eq. 8-9) :contentReference[oaicite:24]{index=24}
        Hpre  = sigmoid(Hpre_tilde)                  # non-negative
        Hpost = 2.0 * sigmoid(Hpost_tilde)           # non-negative + factor 2
        Hres  = sinkhorn_knopp(Hres_tilde, iters=20) # doubly stochastic

        # (4) HC forward (Eq. 3) :contentReference[oaicite:25]{index=25}
        u = Hpre @ x              # [1, C]
        y = self.F(u)             # [1, C]
        v = Hpost.T @ y           # [n, C]
        r = Hres @ x              # [n, C]
        return r + v
```

이걸로 “아키텍처” 자체는 재현 가능해. 논문에서 추가로 강조하는 건 대규모 학습에서의 커널 fusion, mixed precision, Sinkhorn iteration을 단일 커널로 넣는 infra 최적화인데, 그건 성능 최적화 파트고 “정확한 알고리즘”은 위가 핵심이야. ([[arXiv](https://arxiv.org/pdf/2512.24880)][1])

---

## 5) 재현할 때 중요한 하이퍼파라미터 체크리스트

논문에서 명시된 것 중 최소 구현에 영향을 주는 것들:

* residual stream 개수: 논문은 예시로 (n=4) 를 언급 ([[arXiv](https://arxiv.org/pdf/2512.24880)][1])
* Sinkhorn-Knopp 반복 횟수: (t_{max}=20) ([[arXiv](https://arxiv.org/pdf/2512.24880)][1])
* (H^{pre}), (H^{post}) 는 sigmoid로 non-negative, 특히 (H^{post}) 는 (2\sigma(\cdot)) ([[arXiv](https://arxiv.org/pdf/2512.24880)][1])
* dynamic mapping은 (x_l) 을 vec한 뒤 RMSNorm하고 linear projection하는 방식 ([[arXiv](https://arxiv.org/pdf/2512.24880)][1])

---

원하면 내가 다음도 이어서 정리해줄게.

1. 이 구조가 “왜 identity mapping을 복원한다”는 주장인지, 실제로는 어떤 quantity(평균 보존, spectral norm bound, closure)가 안정성을 주는지 더 수학적으로 풀기 ([[arXiv](https://arxiv.org/pdf/2512.24880)][1])
2. 구현 시 자주 부딪히는 디테일: Sinkhorn의 gradient 안정화(overflow, eps), bf16에서 exp, log-sum-exp 트릭 같은 실전 팁
3. mHC를 Transformer 전체에 어떻게 끼우는지: “각 residual branch”에 붙이는지, attention/ffn마다 붙이는지(논문 실험 세팅 기준)

[1]: https://arxiv.org/pdf/2512.24880 "mHC: Manifold-Constrained Hyper-Connections"


# Q

```
C가 dim이고 n이 layer개수인가? 아래 activation은 위로만 연결되는게 아니라 위에서 아래로도 오는건가?
```

<html><head></head><body><p>아주 좋은 질문이야. 이 부분이 <strong>mHC를 오해하기 가장 쉬운 지점</strong>이기도 하고, 여기서 구조가 정확히 잡혀야 재현도 제대로 된다.<br>결론부터 명확히 말할게.</p><hr><h2>1) <strong>C와 n의 정확한 의미</strong></h2><h3>❌ n = layer 개수 ?</h3><p>아님. <strong>절대 아님.</strong></p><h3>✅ 정확한 정의</h3><ul><li><p><strong>C</strong>: 각 residual stream의 <strong>feature dimension</strong><br>→ 일반 Transformer의 hidden size와 동일</p></li><li><p><strong>n</strong>: <strong>동시에 존재하는 residual streams의 개수</strong><br>→ 한 레이어 안에서 병렬로 유지되는 상태 슬롯(slot) 수</p></li></ul><p>즉, mHC에서는 <strong>한 레이어의 activation이</strong><br>[<br>x_l \in \mathbb{R}^{n \times C}<br>]<br>형태로 존재한다.</p><ul><li><p>layer index: (l)</p></li><li><p>stream index: (i \in {1,\dots,n})</p></li><li><p>channel index: (c \in {1,\dots,C})</p></li></ul><p>레이어가 깊어지면 (l)만 증가하고,<br><strong>n은 고정된 하이퍼파라미터</strong>다 (논문에서는 보통 (n=4)).</p><hr><h2>2) 이게 의미하는 구조 (중요)</h2><p>표준 Transformer:</p><pre><code>x_l  ──►  F  ──►  x_{l+1}
</code></pre><p>mHC:</p><pre><code>x_l[1] ─┐
x_l[2] ─┼─►  hyper mixing  ─►  x_{l+1}[1]
x_l[3] ─┼─►                  x_{l+1}[2]
x_l[4] ─┘                   ...
</code></pre><p>즉:</p><ul><li><p><strong>한 레이어 안에서 n개의 parallel residual streams</strong></p></li><li><p>이들은 <strong>다음 레이어로 같이 넘어감</strong></p></li><li><p>레이어 수와는 완전히 다른 축</p></li></ul><hr><h2>3) “아래 activation은 위로만 가나? 위에서 아래로도 오나?”</h2><h3>답: <strong>둘 다 있다.</strong></h3><p>이 질문의 핵심은</p><blockquote><p>residual stream 간 정보 흐름이 단방향이냐, 양방향이냐<br>인데, mHC에서는 <strong>완전히 양방향</strong>이다.</p></blockquote><hr><h2>4) 왜 위 ↔ 아래가 모두 연결되는가</h2><h3>핵심 수식 다시 보자</h3><p>[<br>x_{l+1} = H^{res}_l x_l + (H^{post}_l)^\top F(H^{pre}_l x_l)<br>]</p><p>여기서 가장 중요한 항은:<br>[<br>H^{res}_l x_l<br>]</p><ul><li><p>(H^{res}_l \in \mathbb{R}^{n \times n})</p></li><li><p>(x_l \in \mathbb{R}^{n \times C})</p></li></ul><h3>풀어서 쓰면:</h3><p>[<br>x_{l+1}^{(i)} = \sum_{j=1}^n H^{res}_{l,, i j} ; x_l^{(j)} ;+; \text{block output}<br>]</p><p>즉:</p><ul><li><p><strong>위 스트림 → 아래 스트림</strong></p></li><li><p><strong>아래 스트림 → 위 스트림</strong></p></li><li><p>자기 자신도 포함</p></li></ul><p>모든 stream 쌍이 연결된다.</p><hr><h2>5) 직관적으로 보면 이 구조는 “depth-wise attention”</h2><p>mHC의 residual mixing은 사실상:</p><ul><li><p>query/key/value가 없는</p></li><li><p><strong>stream dimension에서의 attention</strong><br>과 매우 유사하다.</p></li></ul><p>차이:</p><ul><li><p>attention은 token-wise</p></li><li><p>mHC는 <strong>stream-wise</strong></p></li></ul><p>그래서:</p><blockquote><p>“아래 activation은 위로도 가고, 위 activation은 아래로도 간다”</p></blockquote><p>라는 표현이 정확하다.</p><hr><h2>6) 왜 이렇게까지 복잡하게 했나?</h2><p>여기서 논문의 의도가 드러난다.</p><h3>문제의식</h3><ul><li><p>깊은 네트워크에서 residual path가 하나뿐이면</p><ul><li><p>특정 subspace로 수렴하거나</p></li><li><p>identity mapping이 깨지기 쉬움</p></li></ul></li></ul><h3>mHC의 해법</h3><ul><li><p>residual path를 <strong>n개로 분산</strong></p></li><li><p>이 n개를 <strong>doubly stochastic mixing</strong>으로 섞음</p></li></ul><p>이렇게 하면:</p><ul><li><p>각 stream은 평균적으로 <strong>자기 자신 + 타 스트림의 convex combination</strong></p></li><li><p>평균 신호, 분산, 에너지가 깊이에 따라 안정됨</p></li></ul><p>그래서 논문에서</p><blockquote><p>“identity mapping is restored in expectation”<br>이라는 표현이 나온다.</p></blockquote><hr><h2>7) 흔한 오해 정리 (중요)</h2>
오해 | 정답
-- | --
n = layer 수 | ❌
stream은 아래→위만 흐른다 | ❌
stream 간 연결은 sparse | ❌
각 stream은 독립적 | ❌
mHC는 단순 skip connection | ❌

<p>정확한 이해:</p><blockquote><p><strong>한 레이어마다 n개의 병렬 residual state가 있고,<br>그들 사이에서 완전 연결 mixing이 일어난다.</strong></p></blockquote><hr><h2>8) 네가 만약 구현한다면 꼭 기억해야 할 포인트</h2><ol><li><p><code inline="">x</code>는 항상 <code inline="">[n, C]</code></p></li><li><p>레이어 수 L과 무관하게 n은 고정</p></li><li><p><code inline="">H_res @ x</code>는 <strong>양방향 stream mixing</strong></p></li><li><p>Sinkhorn으로 row/col sum = 1을 강제하지 않으면<br>깊어질수록 exploding/vanishing 가능성 큼</p></li></ol><hr><h3>한 문장 요약</h3><blockquote><p><strong>C는 feature dimension, n은 “레이어 안에 병렬로 존재하는 residual streams 수”이고,<br>mHC에서는 residual stream들이 위↔아래로 완전히 섞이며 전달된다.</strong></p></blockquote><p>원하면 다음으로:</p><ul><li><p>이 구조가 <strong>왜 attention보다 싸게 동작하는지</strong></p></li><li><p>n을 늘리면 어떤 현상이 생기는지 (capacity vs stability)</p></li><li><p>이걸 <strong>MoE / DepthFormer / multi-token reasoning</strong> 관점에서 해석</p></li></ul><p>중 하나로 이어가자.</p></body></html>


# Q

```
레이어마다 n개의 activation이 있다는거군. 레지듀얼에서 mix and match로 다음 n개의 activation으로 연결되고. 때문에 아래에서 위로만 흐르는것 같은데? dim을 줄이는 테크닉 같은데? 4d를 쓰면 attn, ffn의 weight가 16배 커지는데, n=4로 하면 weight는 섭리니어하게 커지는것을 노리는듯?
```


거의 다 맞는 직감이야. 다만 **핵심에서 한 단계만 더 정확히 정리**하면 mHC가 무엇을 노렸는지가 또렷해져. 아래에서 네 질문을 하나씩 바로잡아 볼게.

---

## 1) “아래에서 위로만 흐르는 것 같은데?”에 대한 정확한 답

### 결론부터

* **시간(레이어) 축으로는 당연히 아래 → 위로만 흐른다**
* 하지만 **같은 레이어 안에서의 stream 축에서는 위/아래 구분 자체가 없다**
* 즉, **layer-wise는 단방향**, **stream-wise는 완전 양방향 mixing**

네가 느낀 “아래에서 위로만”이라는 감각은 **layer 방향**에서는 맞는 말이야.
하지만 mHC가 새로 추가한 자유도는 **layer가 아니라 stream 축**이야.

수식으로 보면 명확해:

[
x_{l+1}^{(i)} ;=; \sum_{j=1}^n H^{res}_{l,ij} , x_l^{(j)} ;+; \text{block output}
]

* 여기서 (i,j)는 **같은 레이어 안의 stream index**
* “아래 stream → 위 stream” 같은 개념은 없음
* 그냥 **n개의 병렬 상태가 서로 섞인다**

그래서 구조적으로는:

```
(layer l)
  stream 1 ─┐
  stream 2 ─┼─ fully mixed ─► (layer l+1)
  stream 3 ─┼─ fully mixed
  stream 4 ─┘
```

➡️ **depth 방향의 DAG 구조는 그대로**,
➡️ **width(stream) 방향에서만 mixing을 허용**한 것.

---

## 2) “dim을 줄이는 테크닉 같다?” → ❌ / “dim을 분산하는 테크닉” → ✅

이게 핵심 오해야.

### ❌ 잘못된 해석

> “n=4니까 hidden dim을 4등분해서 계산량 줄이려는 거 아냐?”

아님. **C는 줄지 않는다.**

* 각 stream은 여전히 **C-dim**
* 그래서 전체 state는 사실 (n \times C)

즉, **표현 차원은 오히려 커진다**.

---

### ✅ 정확한 해석

mHC는 **representation dimension을 줄이는 게 아니라**
**residual pathway의 표현을 분산(distribute)하는 방식**이야.

표준 Transformer:

* residual path = 1개의 C-dim 벡터
* 모든 정보가 이 하나의 통로를 반복 통과

mHC:

* residual path = n개의 C-dim 벡터
* 각 레이어에서 **convex mixing**으로 재조합

그래서 효과는:

* “차원을 줄인다” ❌
* “한 통로에 몰리는 것을 막는다” ✅

---

## 3) 그럼 네가 말한 **“weight가 16배 안 커진다”**는 직감은?

👉 **이건 정확히 맞다. 이게 논문의 진짜 engineering 포인트 중 하나야.**

### 비교를 정확히 해보자

#### (A) hidden dim을 4배 키우는 경우

* (C \to 4C)
* Attention, FFN weight:

  * (W_Q, W_K, W_V, W_O \sim O((4C)^2) = 16C^2)
  * FFN도 동일
* **연산량, 파라미터 16배**

#### (B) mHC에서 n=4인 경우

* 각 stream은 여전히 C-dim
* **Attention/FFN은 딱 1번만 계산**

  * 입력: (u = H^{pre} x \in \mathbb{R}^{1 \times C})
* 추가 비용:

  * hyper-network: (O(nC))
  * residual mixing: (O(n^2 C))

즉 전체 비용:
[
O(C^2) ;+; O(n^2 C)
]

n=4면:

* (16C) 추가 비용
* **(C^2)에 비하면 섭리니어(sublinear)**

➡️ 네가 말한

> “n=4로 하면 weight는 섭리니어하게 커진다”
> 이건 **정확한 관찰**이야.

---

## 4) 그러면 mHC는 “width를 싸게 늘리는 방법”인가?

### 거의 맞는데, 한 단어만 고치면 정확해진다

> ❌ width를 늘린다
> ✅ **residual capacity를 늘린다**

mHC는:

* Attention/FFN의 표현력을 직접 키우지 않음
* 대신 **residual pathway의 상태 공간(state space)** 을 넓힘

그래서 효과는:

* 각 레이어에서

  * 서로 다른 “기억 슬롯”들이 유지되고
  * 다음 레이어로 넘어갈 때 섞이며 재구성됨

이건 Transformer를

> “layer-by-layer feature extractor”
> 에서
> “layer-by-layer state evolution system”
> 으로 바꾸는 느낌이야.

---

## 5) 왜 이게 attention 4배 확장과 다른가 (중요)

attention hidden dim을 키우면:

* 한 step에서 표현력이 커짐
* 하지만 여전히 **single residual trajectory**

mHC는:

* 한 step의 계산은 그대로
* 대신 **여러 개의 trajectory를 병렬 유지**
* mixing은 constrained (doubly stochastic)

그래서:

* 표현력 증가 방식이 **폭발적(expand)** 이 아니라
* **조합적(combinatorial)**

이게 논문에서 말하는

> identity mapping recovery
> stability at depth
> 의 핵심 이유야.

---

## 6) 네 해석을 한 문장으로 다듬으면 (정답 버전)

> “mHC는 레이어마다 n개의 residual activation을 유지하고,
> 이들을 convex하게 mix해서 다음 레이어의 n개 activation으로 넘긴다.
> 이는 hidden dim을 키우는 대신 residual state space를 분산시켜
> 파라미터는 섭리니어하게 늘리면서 깊이 안정성과 표현 다양성을 얻으려는 설계다.”

이 문장은 **논문 저자도 거의 그대로 동의할 표현**이야.

---

## 7) 마지막으로 중요한 구분 하나

mHC는:

* ❌ **low-rank trick**
* ❌ **dimension reduction**
* ❌ **MoE**

이고,

* ✅ **state-space expansion under constrained mixing**
* ✅ **depth-wise stability engineering**
* ✅ **identity-preserving residual generalization**

이쪽에 훨씬 가깝다.

---

원하면 다음으로 이어서:

* 왜 **doubly stochastic**가 핵심인지 (row-only stochastic이면 왜 깨지는지)
* n을 늘리면 언제부터 이득이 사라지는지
* 이 구조를 **multi-token / reasoning depth / OPD** 관점에서 해석

중 하나로 더 파볼까?



# Q

```
원하면 다음으로: * **왜 HpostH^{post}Hpost만 2σ(⋅)2\\sigma(\\cdot)2σ(⋅) 인지** * **왜 HresH^{res}Hres만 doubly stochastic여야 하는지** * **이 구조가 실제로 identity mapping을 어떻게 보존하는지 (spectral 관점)** 중 하나를 이어서 더 파줄게.

* sinkhorn_knopp 을 spectra norm에서 본것같은데, 똑같은건가? eigen value를 모두 1로 만들고 싶은거지?
* 왜 doubly stochastic이라고 부르는거지? 뭐가 stochastic한거야? 이거 왜 쓰는거야?
* Muon같이 NS5를 써도 됬을것 같은데, orthonormal matrix보다, eigen value만 1로 만든 matrix를 쓰는 이유가 뭘까?

* representation capacity가 늘어나는지점이
  * activation이 n배로 커짐
  * gating을 F(x) 위 아래에 붙이는데, 데이터 dependent함 이네.

* Hpost 는 2 * sigmoid인 이유가 뭐지?  variance를 preserve하는건가?

* 몇개의 n x C weight과 n x n x C weight이 추가되는데, n=4정도니깐 큰 부담은 없을것 같기도 하네.

* F(x)는 트렌스포머같이 attn과 FFN을 쓰는건가? 아니면 attn을 안쓰나?

* 그래서 무슨 데이터와 로스로 트레이닝했고, 어떤 결과가 있었지?
```

