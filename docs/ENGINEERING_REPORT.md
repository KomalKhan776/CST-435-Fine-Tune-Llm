# Engineering Report: InboxBrief

**Author:** Komal Khan · AIT-204, Topic 6, Product 6 (FineTuneFleet) · Variant B: short-email summarization

## 1. Decision justification

**Customer and question.** A small communications team receives about 150 short work e-mails per working day and wants a morning digest with one line per message. They asked whether a fine-tuned small model on free-tier compute would be cheaper, faster and good enough compared with a frontier LLM API.

**Model and data.** I chose variant B and `t5-small` because T5 was pre-trained with span corruption in an encoder-decoder: the encoder reads the whole input and the decoder writes new text, which is the same shape as summarization. At 60 million parameters it trains in minutes and fits on a CPU-only host. For data I used AESLC, where each Enron e-mail is paired with the subject line its own author wrote. A subject line is a human-written, one-line summary of a short e-mail, which is exactly what a digest entry is. After redaction and de-duplication, I used 6000 training, 600 validation and 600 test e-mails.

**Experiments.** The zero-shot baseline is `t5-small` with its pre-training `summarize:` prefix and no fine-tuning: validation ROUGE-L 0.108. I then pre-registered three Trainer configurations that vary learning rate, batch size and epochs. Each run wrote one row to the Supabase `experiments` table:

| Run | Configuration | Validation ROUGE-L [95% CI] | Training time (s) |
|---|---|---|---|
| ft_t5_small_cfg_c_lr0.0005_bs32_ep4 | lr 0.0005, batch 32, 4 epochs | 0.324 [0.298, 0.349] | 132 |
| ft_t5_small_cfg_b_lr0.0003_bs16_ep3 | lr 0.0003, batch 16, 3 epochs | 0.319 [0.293, 0.344] | 177 |
| ft_t5_small_cfg_a_lr0.0001_bs16_ep3 | lr 0.0001, batch 16, 3 epochs | 0.297 [0.270, 0.322] | 160 |

The best validation run, `ft_t5_small_cfg_c_lr0.0005_bs32_ep4`, was then scored once on the untouched test split (600 e-mails). Fine-tuned ROUGE-L was **0.332** [0.303, 0.358] against **0.110** [0.100, 0.119] for zero-shot. The paired-bootstrap difference was **+0.222** (95% CI [+0.196, +0.246]). Where two sweep runs have overlapping intervals, I do not claim one is better; the leaderboard marks them as not distinguishable.

**Cheaper?** At 150 e-mails a day, 22 working days a month, and about 180 input and 20 output tokens per e-mail, a mid-tier frontier model (Claude Sonnet 5.5 at $2 and $10 per million tokens) would cost about **$1.85 per month**, and a small one (Claude Haiku 5.5) about **$0.09**. The PyTorch service ran out of memory on Render's free and $7 plans (512 MB), so it runs on the $25-per-month Standard plan (2 GB). In fees alone, the fine-tuned model is therefore **not** cheaper at this volume: it breaks even with Sonnet only above about 2,029 e-mails a day. The repository also contains an int8 ONNX build that measured about 280 MB, which would fit the free plan, but I have not deployed it. The stronger cost argument is that no e-mail leaves the team's own service.

**Faster?** On the deployed service, the fine-tuned model averaged **1071 ms** per e-mail on a fixed 10-e-mail batch, against 3581 ms for zero-shot. I did not measure a frontier API's latency, so I make no claim that it is slower.

**Good enough?** I set the bar before testing: the fine-tuned model must beat the baseline with a difference interval that excludes zero. It does. Because ROUGE-L only measures word overlap with one reference, my recommendation is to ship it as a digest aid with a person reading the original e-mail, and to move it to the ONNX build on a cheaper plan before calling it a cost saving.

## 2. Ethical reflection

**Risk.** The training e-mails come from one US energy-trading firm two decades ago. The model has learned that firm's vocabulary and topics, so e-mails written in other dialects, by non-native writers or about unfamiliar subjects may get worse or misleading summaries. A digest that quietly summarizes some senders worse than others means their messages get less attention.

**Mitigation built into the service.** The API returns `warnings` when the input is mostly non-English, very short or longer than the model reads, and FleetDeck shows those warnings beside the summary. Every model output is passed through the same redaction as the training data, so an e-mail address or phone number is not repeated into the digest or the database. A per-address rate limit makes the service a poor tool for bulk processing of other people's mail.

**What is persisted.** Supabase stores the public research corpus, the experiment results, and for each prediction only an HMAC-SHA256 hash of the input (keyed with a server secret, so a short e-mail cannot be recovered by guessing), the two summaries, latency, input length and the serving experiment id. The e-mail text itself is never written to the database or to logs. The dashboard's anon key can read `experiments` and an aggregate latency view, and nothing else.

## 3. Worldview reflection

Proverbs 3:27 says, "Do not withhold good from those to whom it is due, when it is in your power to do it." The writers of these e-mails never chose to train a model; their mail became public through a legal investigation. What my service owes them is restraint and care: to use their words only to learn the general skill of summarizing, to strip out the contact details they never meant to publish, and not to rebuild their messages in my own database. That is why the training corpus is redacted and the prediction log keeps a hash rather than text. I also owe the people who will use the digest an honest statement of the model's limits, so that the good it does is real and not just convenient.

## 4. Tests

`test_schema.py` checks that `/predict` accepts a valid request, rejects empty, oversized, mistyped and unknown fields with HTTP 422, and returns 503 rather than an invented answer while models load. `test_regression.py` pins text cleaning and hashing, and checks that five frozen test e-mails still produce the frozen summaries. `test_behavioral.py` requires the fine-tuned model's held-out ROUGE-L to be strictly higher than zero-shot, with a paired 95% interval above zero. `test_supabase.py` checks that each `/predict` call writes a row joined to an `experiments` row, in memory and in the live database, and that an outage keeps serving with `logged: false` and then recovers.

## 5. Deployment

The FastAPI service runs on Render's free 512 MB instance. PyTorch alone used most of that memory and the first deployments were killed, so both models are served through ONNX Runtime as int8 graphs, one in memory at a time (peak about 733 MB). Supabase holds `documents`, `experiments` and `predictions` with row-level security on every table. Links are in the README.
