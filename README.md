# TrioFormer: side-by-side transformer inference service

 **Product pitch.** A learning-and-development team is briefing engineering leadership on *"what kind of
 transformer fits which job."* They want one hosted demo that takes a paragraph and, at the same time,
 **(a)** fills a masked word with **BERT**, **(b)** continues the text with **GPT-2**, and **(c)** summarizes it with
 **T5**, with a side-by-side latency comparison so they can tell the cost story honestly, and a persistent log
 of every comparison so their recommendation rests on real numbers. TrioFormer is that demo's engine and the data
 behind it: a FastAPI service on Render, logging to Supabase Postgres, with a hand-written transformer encoder
 block for teaching. The customer-facing Streamlit interface is Product 5B ("TrioDeck"), built against this API.

![CI](https://github.com/KomalKhan776/CST-435-Transformer-Project/actions/workflows/ci.yml/badge.svg)

## Links

| What | Link |
|---|---|
| GitHub repository | https://github.com/KomalKhan776/CST-435-Transformer-Project |
| Render API (FastAPI) | https://trioformer-api-l0rn.onrender.com (interactive docs at [`/docs`](https://trioformer-api-l0rn.onrender.com/docs)) |
| Supabase project reference | `hlbddtxvhwfmnddymeus` |
| Product presentation video | TODO (one per team member) |
| Engineering report | This README, section [Engineering Report](#engineering-report) |
| TrioDeck (5B) Streamlit apps that use this API | https://xvjdscwbmksbf2ns9hvidp.streamlit.app |

## Architecture (three clouds)

```
 Streamlit Cloud (Product 5B)        Render.com (this repo)                     Supabase Postgres
 ─────────────────────────           ───────────────────────────────           ──────────────────────────
 TrioDeck UI  ── HTTPS JSON ──►  FastAPI  api/main.py                         inputs      (hash only)
                                   ├─ POST /bert_fillmask   DistilBERT  ──┐   inferences  (model, output,
                                   ├─ POST /gpt2_continue   DistilGPT-2 ──┼─►               latency_ms, served_at)
                                   ├─ POST /t5_summarize    T5-small    ──┘   benchmarks  (materialized view:
                                   ├─ POST /encoder_attention  src/transformer.py        median/p95 per model)
                                   ├─ GET  /benchmarks  ◄──── reads the view ─────────────┘
                                   └─ GET  /healthz, /version
 TrioDeck ── anon key, read-only ──────────────────────────────────────────►  benchmarks view only
```

* **Render** hosts the three pretrained pipelines (one per archetype) and our own encoder block. It is the only
  component that writes to the database.
* **Supabase** holds `inputs` (one row per distinct prompt, **hashed**), `inferences` (model name, output,
  server-side `latency_ms`, `served_at`) and the `benchmarks` materialized view that aggregates latency by model
  (per hour and all-time). Migration: [`db/migrations/001_trioformer.sql`](db/migrations/001_trioformer.sql).
* **Every model endpoint logs before it responds.** The request runs the model, writes the input hash, the output and
  the latency to Supabase, and only then returns. If the write fails the caller gets HTTP 503, never an unlogged
  result. The API contract that 5B depends on is in [`docs/API.md`](docs/API.md).

## Repository map

| Path | What it is |
|---|---|
| `src/transformer.py` | Hand-written scaled dot-product attention, multi-head attention, sinusoidal positional encoding, pre-norm encoder block (attention + MLP + residual), all typed and documented |
| `tests/test_transformer.py` | Shape, attention rows sum to 1, gradient flow, permutation equivariance only without positional encoding, equality with `torch.nn.TransformerEncoderLayer` |
| `scripts/benchmark_encoder.py` | Our block vs `torch.nn.TransformerEncoderLayer`, matched initialization: loss curves + timing |
| `api/` | FastAPI app (`main.py`), model loading and the three tasks (`models.py`), logging (`store.py`), schemas |
| `db/migrations/001_trioformer.sql` | Tables, materialized view, row level security, read grant for the anon key |
| `tests/test_api.py`, `tests/test_db.py` | Every endpoint, the response contract, validation, log-before-respond, hashing, Postgres round trip |
| `render.yaml`, `scripts/render_build.sh` | Render deployment (CPU-only PyTorch, models downloaded at build time) |
| `run_local.bat`, `run_tests.bat`, `run_benchmark.bat`, `smoke_test.bat` | Double-click helpers for Windows |
| `MODEL_CARD.md` | The three checkpoints and the hand-written block: sources, settings, intended use, limitations |
| `.github/workflows/memory-check.yml`, `scripts/memory_check.py` | 512 MB / 0.1 CPU container test with the real models |
| `docs/` | Walkthrough, API contract, plain-language explainer, rubric audit, video outline, contribution template |

## Run it

Windows: double-click **`run_local.bat`** (first run installs everything and downloads the models, about 10 minutes),
then use the page that opens at `http://localhost:8000/docs`. Deployment problems and fixes: [`docs/5B/DEPLOYMENT_LOG.md`](docs/5B/DEPLOYMENT_LOG.md).

```bash
pip install -r requirements-dev.txt
python run_local.py                      # API on :8000, opens /docs
pytest -v                                # 46 tests offline, plus 4 Postgres tests when TEST_DATABASE_URL is set (CI does)
python -m scripts.benchmark_encoder      # writes docs/benchmark/loss_curves.png and results.json
python -m scripts.smoke_test https://trioformer-api-l0rn.onrender.com
```

## Theory: multi-head attention and positional encoding

This is the reference for the hand-written encoder in `src/transformer.py`; each step names the code that implements
it. Notation: $B$ batch, $T$ tokens, $D$ model width (`d_model`), $H$ heads, $d_k = D/H$.

### Scaled dot-product attention (`scaled_dot_product_attention`)

Each token vector $x_i$ is projected three ways: a query $q_i = x_i W_Q$ ("what am I looking for?"), a key
$k_i = x_i W_K$ ("what do I contain?") and a value $v_i = x_i W_V$ ("what do I pass on?"). Stacked over tokens:

$$\mathrm{Attention}(Q,K,V) = \mathrm{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V$$

1. $S = QK^{\top}$ is a $T \times T$ table: $S_{ij}$ is how well token $i$'s query matches token $j$'s key.
2. **Why divide by $\sqrt{d_k}$.** If the entries of $q$ and $k$ are independent with mean 0 and variance 1, then
   $q \cdot k = \sum_{m=1}^{d_k} q_m k_m$ has variance $d_k$. For $d_k = 64$ the scores have a standard deviation of 8,
   softmax then puts nearly all weight on one key, and its gradient $\partial a_i / \partial s_j = a_i(\delta_{ij} - a_j)$
   is close to zero everywhere. Dividing by $\sqrt{d_k}$ brings the variance back to 1.
3. **Softmax over the key axis** (last axis) makes each row a probability distribution:
   $A_{ij} \ge 0$ and $\sum_j A_{ij} = 1$ (`test_attention_weights_sum_to_one_over_keys`).
4. Output row $i$ is $\sum_j A_{ij} v_j$: a weighted average of the values. Padding is excluded by setting its
   scores to $-\infty$ before the softmax, which gives it weight exactly 0
   (`test_attention_sums_to_one_with_padding_mask_and_ignores_padding`).

### Multi-head attention (`MultiHeadAttention`)

$$\mathrm{MultiHead}(X) = \mathrm{Concat}(\mathrm{head}_1, \dots, \mathrm{head}_H)\,W_O,\qquad
\mathrm{head}_h = \mathrm{Attention}(XW_Q^{h}, XW_K^{h}, XW_V^{h})$$

One head produces one averaging pattern per token. Several heads, each working on its own $d_k$-wide slice, can
follow different relationships at the same time (for example a neighbouring word and the subject of the sentence).
The total cost is the same as one wide head, because the $H$ slices add up to $D$. In code all heads are computed in
one batched matrix multiply: project to $D$ features, reshape to $(B, H, T, d_k)$, attend, reshape back, apply $W_O$.

### Tensor shapes through the block (as used by `/encoder_attention`: $D = 32$, $H = 4$, $d_k = 8$)

| Step | Operation | Shape |
|---|---|---|
| input | token embeddings (+ positional encoding) | $(B, T, 32)$ |
| `norm1` | LayerNorm over the last axis | $(B, T, 32)$ |
| `w_q`, `w_k`, `w_v` | three $32 \times 32$ linear maps | $(B, T, 32)$ each |
| `_split` | view as heads, swap axes | $(B, 4, T, 8)$ |
| scores | $QK^{\top}/\sqrt{8}$ | $(B, 4, T, T)$ |
| weights | softmax over the last axis (returned as the heatmap) | $(B, 4, T, T)$ |
| context | weights $\times V$ | $(B, 4, T, 8)$ |
| concat | swap back and reshape | $(B, T, 32)$ |
| `w_o` + residual | $x + \mathrm{Attn}(\mathrm{LN}(x))$ | $(B, T, 32)$ |
| `mlp` + residual | $32 \to 128 \to 32$ with GELU, then $+$ | $(B, T, 32)$ |

The output shape equals the input shape (`test_output_shape_matches_input_shape`), which is what lets blocks stack.
**Pre-norm** (LayerNorm before each sub-layer) keeps the residual path an exact identity, so gradients reach early
layers without the learning-rate warm-up that the original post-norm layout needs.

### Why positional encoding is needed

Nothing in attention looks at where a token is. If $P$ is a permutation matrix, then
$\mathrm{softmax}((PQ)(PK)^{\top})(PV) = P\,\mathrm{softmax}(QK^{\top})V$, and the LayerNorm and MLP act on each
token separately, so $\mathrm{Block}(PX) = P\,\mathrm{Block}(X)$: shuffling the words only shuffles the outputs. "Dog
bites man" and "man bites dog" would look the same. Adding a position-dependent vector to each token breaks this
symmetry. Our tests show both sides: equivariant without positional encoding, not equivariant with it
(`test_block_is_permutation_equivariant_without_positional_encoding`, `test_not_permutation_equivariant_with_positional_encoding`).

### Sinusoidal positional encoding (implemented: `sinusoidal_positional_encoding`)

$$PE_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{2i/D}}\right),\qquad
PE_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/D}}\right)$$

Each pair of columns is a clock running at its own speed, from a full turn every $2\pi$ positions down to one every
$10000 \cdot 2\pi$ positions, so every position gets a distinct pattern. Because
$\sin(a+b)$ and $\cos(a+b)$ are linear combinations of $\sin a$ and $\cos a$, the encoding of position $pos + k$ is a
fixed linear function (a rotation) of the encoding of $pos$, which makes relative offsets easy for the model to learn.
It has no parameters and is defined for any length.

### Comparing positional encodings

| | Sinusoidal | Learned absolute | Rotary (RoPE) |
|---|---|---|---|
| What it is | fixed sin/cos table added to the embeddings | a trainable $L_{max} \times D$ table added to the embeddings | rotates each pair of query/key dimensions by an angle proportional to position |
| Applied to | the input, once | the input, once | $Q$ and $K$ inside every attention layer ($V$ unchanged) |
| Parameters | none | $L_{max} \cdot D$ | none |
| Position it encodes | absolute (relative recoverable) | absolute | relative, directly in the score |
| Beyond the training length | defined, quality usually drops | impossible past $L_{max}$ | defined; extendable by rescaling the angles |
| Used by | original Transformer | BERT, GPT-2 (our DistilBERT and DistilGPT-2) | most current open LLMs |
| In this project | implemented and tested | inside the pretrained checkpoints only | explained here, not implemented |

T5 uses a fourth approach: a learned bias added to the attention scores that depends only on the (bucketed)
distance between two tokens.

**Rotary encoding in one derivation.** Split a $d$-dimensional query or key into $d/2$ pairs and rotate pair $i$ of
the token at position $m$ by the angle $m\theta_i$, with $\theta_i = 10000^{-2i/d}$:

$$R_{m,i} = \begin{pmatrix}\cos m\theta_i & -\sin m\theta_i\\ \sin m\theta_i & \cos m\theta_i\end{pmatrix},\qquad
\tilde q_m = R_m q_m,\quad \tilde k_n = R_n k_n$$

Rotations satisfy $R_m^{\top}R_n = R_{n-m}$, so the attention score is
$\tilde q_m^{\top}\tilde k_n = q_m^{\top} R_{n-m}\, k_n$: it depends on the two tokens' content and only on their
distance $n - m$. That is why modern LLMs prefer it: relative position appears exactly where tokens are compared,
there is no table with a maximum length, rotations do not change vector lengths, and the angles can be rescaled to
stretch a trained model to longer contexts.

## Hand-written encoder block vs `torch.nn.TransformerEncoderLayer`

Both models share the same embedding, positional encoding and output head; only the block differs. Our block's
weights are copied into PyTorch's layer before training (matched initialization), and both see the same batches in
the same order. Task: reverse a sequence of 16 tokens (vocabulary 20), which needs positional information.

![Loss curves and timing](docs/benchmark/loss_curves.png)

| Measure (CPU, 1 thread, batch 64) | Hand-written block | `torch.nn.TransformerEncoderLayer` |
|---|---|---|
| Output difference at step 0 | 0 (identical) | |
| Largest loss difference over 400 steps | 4.8 × 10⁻⁷ | |
| Final training loss | 0.0010 | 0.0010 |
| Test token accuracy | 100% | 100% |
| One training step (forward + backward + Adam), median | 5.5 ms | 5.8 ms |
| Forward pass only, median | 1.6 ms | 1.4 ms |

The curves lie on top of each other: our block computes the same function as PyTorch's (a unit test checks this to
10⁻⁵), so it learns identically. PyTorch's layer is slightly faster on the forward pass because, in evaluation mode, it
uses a fused C++ "fast path"; during training both run ordinary operations and take about the same time. Numbers are
from `docs/benchmark/results.json`; re-run `run_benchmark.bat` to measure on your own machine.

## Engineering tradeoff: fitting three transformers into 512 MB

Render's free instance has 512 MB of memory and a fraction of one CPU. BERT-base, GPT-2 and T5-base together need
more than 1.5 GB, so this service uses the distilled or small checkpoint of each archetype:
`distilbert/distilbert-base-uncased` (66 M parameters), `distilbert/distilgpt2` (82 M) and `google-t5/t5-small` (60 M).
On top of that, on Render (`render.yaml`):

* **Lazy loading, one model at a time** (`MAX_LOADED_MODELS=1`): a model is loaded on its first request, and
  calling a different model unloads the previous one. The time spent loading is reported as `load_ms` and
  `cold_start`, and is **not** included in `latency_ms`, so a cold start never inflates the benchmark numbers.
* **bfloat16 weights** (`MODEL_DTYPE=bfloat16`): half the memory of float32, with slightly less precise outputs.
* **CPU-only PyTorch**, models downloaded during the build, and `transformers` 4.46 (it imports about 140 MB lighter
  than 5.x).

Measured before deployment with full-size models in bfloat16, one model loaded at a time, a single model in memory
added about 230 to 470 MB on top of PyTorch itself. That is **close to the 512 MB limit**. Before deploying, run the
**Memory check** workflow (GitHub → Actions → "Memory check (512 MB, 0.1 CPU)" → Run workflow): it builds the service
exactly as Render does, with the real checkpoints, runs it in a container capped at 512 MB and 0.1 CPU, switches
models fifteen times, and reports the peak memory and whether the container was killed. That is a simulation on
GitHub's machines, so label it as such; after deploying, also check `memory_mb` in `GET /healthz`. If Render reports "out of memory", the honest fallbacks are
to upgrade the instance (Render → Settings → Instance Type) or report it as a limit. On a larger machine, set
`MAX_LOADED_MODELS=3` and `MODEL_DTYPE=float32` (the local default), or the full-size checkpoints
(`BERT_MODEL=bert-base-uncased`, `GPT2_MODEL=openai-community/gpt2`, `T5_MODEL=google-t5/t5-base`).

## Data: what is logged and what is not

| Recorded in `inferences` / `inputs` | Deliberately **not** recorded |
|---|---|
| keyed SHA-256 hash of the input (HMAC with a secret pepper), its length in characters and words | the input text itself |
| model name, task, generation parameters (top-k, max tokens, seed), app version | IP address, user agent, any account or identity |
| the output: BERT's top tokens and scores, GPT-2's continuation (without the prompt), T5's summary | BERT's filled-in full sentence (it would contain the input) |
| server-side `latency_ms`, `load_ms`, `cold_start`, `served_at` | network time or the time the user's browser waited |

Only the server can write. The public anon key can read only the aggregated `benchmarks` view; row level security
blocks it from `inputs` and `inferences`. A T5 summary or a GPT-2 continuation can still repeat words from the input,
which is a known limit of the hashing approach and is discussed in the reflection.

## Latency benchmarking: how the numbers are produced

* **What is timed.** In `api/models.py` (`ModelRegistry.run`) a `time.perf_counter()` stopwatch wraps tokenizing,
  the model computation and decoding for one request. Model loading is timed separately (`load_ms`, `cold_start`);
  the database write, queueing behind another request and the network are not included.
* **Where it goes.** The value is written to `inferences.latency_ms` before the response is sent. The `benchmarks`
  materialized view turns those rows into n, median, p95 and mean per model (per hour and all-time). It is refreshed
  in the background after each logged call and again on every `GET /benchmarks`.
* **Fair comparison.** Each archetype does a different job (one masked word, 40 new tokens, a summary of up to 60
  tokens), so the numbers compare *cost per typical request*, not speed on an identical task. Send the same paragraph
  to all three (`smoke_test.bat` does) so the input length is matched.

**Pre-deployment measurement (not Render, not real weights).** On the build machine, one CPU thread, bfloat16,
one model in memory at a time, a 480-token input, and full-size DistilBERT / DistilGPT-2 / T5-small architectures with
random weights (latency depends on the shapes, not on the weight values). Range over two rounds:

| Model | Work per request | Inference `latency_ms` | Load on a cold start |
|---|---|---:|---:|
| DistilBERT | 1 forward pass | 160 to 230 ms | 0.25 to 0.6 s |
| DistilGPT-2 | 40 forward passes (one per new token) | 1.3 to 1.9 s | under 0.15 s |
| T5-small | 1 encoder pass + up to 60 decoder steps × 2 beams | 1.5 to 1.8 s | about 0.2 s |

**Render measurements (the evidence for the report).** Measured on 2026-12-18 against https://trioformer-api-l0rn.onrender.com (Render Free:
512 MB, 0.1 CPU, bfloat16, one model in memory). Input: the 88-token paragraph in `scripts/smoke_test.py`, GPT-2 asked
for 30 new tokens. The `all_time` rows from `GET /benchmarks`:

| Model | n | median `latency_ms` | p95 `latency_ms` | mean `latency_ms` | cold starts |
|---|---:|---:|---:|---:|---:|
| `distilbert/distilbert-base-uncased` | 22 | 3,305 | 3,528 | 3,327 | 15 |
| `distilbert/distilgpt2` | 23 | 10,902 | 43,694 | 32,631 | 16 |
| `google-t5/t5-small` | 23 | 16,347 | 16,883 | 16,352 | 16 |
| `handwritten-encoder` | 13 | 1 | 24 | 6 | 0 |

Warm versus cold (same calls, split by whether the model was already in memory; `latency_ms` excludes loading):

| Model | warm `latency_ms` (median of 7, range) | load on a cold start (`load_ms`, median of 9) | what a user waits on a cold call (median of 9) |
|---|---:|---:|---:|
| DistilBERT | 3,269 (3,179 to 3,534) | 3.0 s | 7.8 s |
| DistilGPT-2 | 10,582 (10,380 to 10,788) | 2.8 s | 15.1 s |
| T5-small | 16,278 (15,861 to 16,765) | 3.1 s | 21.2 s |

What the numbers say: inference itself is steady (warm calls vary by under 10%), so the model's **architecture sets
the cost**: one encoder pass (BERT) is about 3 s, 30 decoder steps (GPT-2) about 11 s, and an encoder pass plus up to
60 decoder steps with 2 beams (T5) about 16 s. With one model in memory, switching models adds about 3 s of loading,
plus the network. DistilGPT-2's mean and p95 are pulled up by two slow calls (45 s, and one of several minutes whose
HTTP response never arrived although the call was logged); the median is the fair figure. I did not confirm the cause;
the 0.1-CPU free instance being throttled is the likely one. `GET /healthz` reported `memory_mb` between 242 (idle) and
553 MB with one model loaded, and the service was never restarted for memory during these calls.

**Memory check before deploying (simulated Render Free on GitHub Actions, not a Render measurement).** 5 rounds of
BERT → GPT-2 → T5 in a container capped at 512 MB and 0.1 CPU: 15 calls, 0 failed, container peak (cgroup
`memory.peak`) 509 MB, not killed for running out of memory. Highest process memory reported was 706.7 MB, which
includes memory-mapped model files the kernel can drop.

Expect Render to be several times slower than the build machine: the free instance has a fraction of one CPU.

## Architecture archetype comparison

| | BERT (encoder-only) | GPT-2 (decoder-only) | T5 (encoder-decoder) |
|---|---|---|---|
| Checkpoint here | DistilBERT, 66 M parameters | DistilGPT-2, 82 M | T5-small, 60 M |
| Attention | bidirectional: every token sees every token | causal mask: a token sees only earlier tokens | bidirectional encoder; causal decoder that also cross-attends to the encoder |
| Pre-training objective | masked-language modelling (recover hidden words) | next-token prediction | text-to-text span corruption, then many tasks with a prefix such as `summarize:` |
| Positions | learned absolute | learned absolute | relative-distance bias in the scores |
| Natively good at | understanding a whole input: classification, tagging, retrieval, fill-in | open-ended continuation and drafting | transforming one text into another: summarizing, translating, rewriting |
| Cost shape | one pass; grows with input length only | one pass per generated token | one encoder pass + decoder steps × beams |
| Weakness to expect | cannot write new text of any length | drifts, repeats, invents facts | small checkpoint often copies sentences instead of abstracting |

### Recommendation matrix: which transformer fits which job

| If the job is… | Choose | Why | Watch out for |
|---|---|---|---|
| Route, tag or classify thousands of short texts quickly | Encoder (BERT) | one cheap pass per item, sees full context both ways | needs a fine-tuned head for real classification |
| Search or find similar documents | Encoder (BERT) | its sentence representations compare well | domain words outside its vocabulary |
| Draft text, autocomplete, brainstorm | Decoder (GPT-2 family) | generation is what it was trained for | made-up facts; a person must review |
| Summarize notes or reports, translate, rewrite | Encoder-decoder (T5) | output is conditioned on the whole encoded input | slowest per request; input cut at 512 tokens |
| Lowest latency on a free CPU | Encoder (BERT) | no decoding loop | cannot generate |
| Highest quality, cost no object | a large hosted model | far stronger generation | see the next table |

### Small open models on a free tier vs a paid hosted LLM (qualitative)

No prices or latencies of commercial APIs were measured for this project, so none are quoted.

| | This project (small open models on Render Free) | Paid hosted LLM API |
|---|---|---|
| Cost | no compute bill on the free plan | pay per token; grows with traffic |
| Quality | limited, as described above | much stronger for writing and summarizing |
| Latency | measured above, plus cold starts and model switching | managed by the provider; not measured here |
| Control | open weights; we can read the attention and change anything | only the interface is visible |
| Privacy | text stays on our server and is not stored (hash only) | text is sent to a third party under its terms |
| Fits | teaching, demos, comparing architectures | production volume and quality |

## Responsible release: what is built in, and what is not

Built in: inputs stored only as a keyed hash; no IP, user agent or identity logged; the public key can read only the
aggregate view; every result logged before it is shown, so the record is complete; failures return an error instead
of a fabricated or cached answer; cold starts reported instead of hidden in the averages; input length capped at 4,000
characters; model names and versions exposed in `/version` so every number can be traced to a checkpoint.

Not done, and needed before any real use: no authentication or rate limiting on the API; no evaluation of the
outputs for bias, toxicity or factual accuracy; no retention limit on `inferences` (rows are kept until deleted);
outputs can repeat words from the input, so the hash is not full anonymity. The pretrained models' own limitations
are summarized in [`MODEL_CARD.md`](MODEL_CARD.md).

---

## Engineering Report

### 1. Comparing the three archetypes

**What each is natively good at.** BERT is an encoder-only model trained with masked-language modelling: it sees the
whole sentence in both directions at once and learns to recover hidden words. That makes it good at understanding
tasks such as classification, entity tagging, search ranking and filling in a blank, but it cannot write new text of
any length. GPT-2 is decoder-only and trained to predict the next token from the tokens before it, with a causal mask
that hides the future. It is natively a writer: continuation, drafting and open-ended generation. T5 is an
encoder-decoder trained to turn one text into another ("text-to-text"); the encoder reads the full input
bidirectionally and the decoder writes the output while attending to it through cross-attention. That makes it
natural for summarization, translation and rewriting, where the output depends tightly on an input.

**Compute profile.** The latency numbers logged in Supabase show the architectures' cost structure directly. BERT
fill-mask needs one forward pass, so its median server-side latency was **3,305** ms (p95 **3,528** ms
over **22** calls). GPT-2 runs one forward pass per generated token, so its cost grows with output length: **10,902**
ms for 30 new tokens. T5 encodes the input once and then decodes token by token, here with a beam of two,
which doubles the decoder work: **16,347** ms for up to 60 tokens. In a pre-deployment test on one CPU thread
with 480-token inputs, the same pattern appeared (BERT about 0.2 s, GPT-2 about 1.3 s, T5 about 1.6 s), so the ranking
is a property of the architectures, not of one run. The log also separates cold starts: on Render's free tier the
first call after a model is unloaded spent about **3,000** ms loading it, which is excluded from `latency_ms` but is
what a user feels. All three models are the distilled or small versions; the full-size models would be roughly two to
three times slower and would not fit in 512 MB.

**When I would choose each.** I would choose BERT for a high-volume, low-latency understanding job, such as routing
support tickets or tagging documents, where one cheap forward pass per item matters and no new text is needed. I would
choose GPT-2-style decoders for drafting, autocomplete or brainstorming, where fluency matters and a human reviews the
output, accepting a cost that grows with every token. I would choose T5 for summarizing meeting notes or incident
reports, where the output must stay grounded in a specific input and the encoder-decoder structure keeps it attached
to that input.

### 2. Reflection:

TrioFormer is a thin layer: about 1,500 lines of our code around three pretrained models that took industrial
labs large datasets and compute to build. The fact that a student team can deploy it across three clouds in a few weeks
means the technical bar to ship a transformer-powered tool is now low. The bar to ship one *responsibly* has not moved;
it has simply shifted onto whoever wraps the model. We did not train these models, we cannot fully explain their
outputs, and we inherit their biases and their tendency to produce confident nonsense (DistilGPT-2 will happily
invent facts in a continuation). The new responsibilities are therefore about honesty and data: labelling outputs as
model guesses, measuring and publishing what the tool costs, and deciding deliberately what to keep.

Our `inferences` table records, for every call, the model name, task, the output, the server-side latency, the load
time, whether it was a cold start, the generation parameters and the time. It deliberately does not record the input
text: `inputs` stores only a keyed hash, so we can count repeated prompts without being able to read them. It also does
not record IP addresses, user agents or any identity, and it does not store the network time, because that is not the
server's cost. The limit is that outputs are stored in full, and a summary or continuation can quote the input, so
the hash is protection against casual exposure, not a guarantee of anonymity. That is why only the server writes and
the public key can read nothing but averages.

### 3. Worldview reflection:

"Everyone to whom much was given, of him much will be required" (Luke 12:48, ESV). We were given a great deal that we
did not earn: open models, free hosting and libraries that make a transformer service a weekend's work. The
responsibility I accept by shipping this is truthful measurement and restraint with data: every number on the
dashboard comes from a logged call, cold starts are reported rather than hidden, and the tool keeps no text it does not
need. The responsibility I am deferring is the content of the outputs themselves. I have not evaluated these models
for bias or factual accuracy, and I am relying on the original authors' model cards and on the L&D team treating the
demo as a teaching tool, not a decision maker. Naming that deferral is part of accepting the first responsibility; it
would have to be paid before this tool was used for anything that affects people.

### 4. Deployment

* Render (FastAPI): **https://trioformer-api-l0rn.onrender.com** · Supabase project reference: **`hlbddtxvhwfmnddymeus`** · Videos: **TODO**
* Deployed from `render.yaml`; database created with `db/migrations/001_trioformer.sql`; verified with
  `scripts/smoke_test.py` against the Render URL (see [`docs/5B/DEPLOYMENT_LOG.md`](docs/5B/DEPLOYMENT_LOG.md)).

## Checklist

Checked only where it is done and verified. Unchecked items need your accounts or your own work.

- [x] `src/transformer.py`: attention, multi-head attention, sinusoidal encoding, pre-norm block, typed and documented
- [x] Pytest for shape, attention sums to 1, gradient flow, permutation equivariance (46 pass offline, 4 more on Postgres in CI)
- [x] Benchmark vs `torch.nn.TransformerEncoderLayer` with matched initialization (loss curves + timing)
- [x] All seven endpoints, logging to the database before responding (tested on Postgres 16)
- [x] Migration with `inputs`, `inferences`, `benchmarks` materialized view, row level security
- [x] API contract documented for Product 5B (`docs/API.md`)
- [x] Repository pushed; CI green
- [x] Migration applied to Supabase; project reference in the Links table
- [x] Deployed on Render; `/healthz` shows `"database":"ok"`; memory check passed
- [x] Render latency table filled from `/benchmarks` (report numbers still to be written in my own words)
- [x] `MODEL_CARD.md` example outputs filled from the live service
- [ ] Video recorded and linked

## Acknowledgements

Pretrained models by Hugging Face (DistilBERT, DistilGPT-2) and Google (T5), used under their published licenses.
The encoder block follows Vaswani et al., "Attention Is All You Need" (2017). AI assistance is disclosed in
[`docs/AI_USAGE.md`](docs/AI_USAGE.md).
