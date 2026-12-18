## InboxBrief t5-small (fine-tuned)

**Author:** Komal Khan

**What it does.** Reads the body of one short work e-mail and writes a one-line summary in the style of a subject line, for a team's daily digest.

**Model.** `t5-small` (60 M parameters, Raffel et al., 2020), fine-tuned with the Hugging Face `Seq2SeqTrainer`. Served run: `ft_t5_small_cfg_c_lr0.0005_bs32_ep4`. It is served on CPU through ONNX Runtime as an int8 quantized copy (see `results/onnx_check.json` for its test score). In the PyTorch int8 check on 100 test e-mails the int8 copy scores ROUGE-L 0.330 against 0.341 for full precision, with 49/100 identical outputs.

**Baseline.** The same `t5-small` with its pre-training `summarize:` prefix and no fine-tuning.

### Intended use
- Drafting digest lines for English business e-mails of roughly 5 to 250 words.
- A person still reads the original e-mail before acting on it. The summary helps with sorting, not deciding.

### Not intended for
- Long threads, attachments, or non-English text (the API adds a warning when it sees these).
- Legal, medical, HR or disciplinary decisions, or anything where a wrong summary changes what happens to a person.
- Summarizing other people's private mail without their knowledge.

### Training data
- AESLC (Zhang & Tetreault, 2019): e-mails from the public Enron corpus, each paired with the subject line its author wrote. Hugging Face id `Yale-LILY/aeslc`.
- Cleaning: e-mail addresses, phone numbers and URLs replaced with `[EMAIL]`, `[PHONE]`, `[URL]`; `RE:`/`FW:` removed from subjects; content-free subjects such as "Hi" dropped; bodies kept between 5 and 250 words; duplicates and any validation or test e-mail that also appears in train removed.
- Used: 6000 train, 600 validation and 600 test e-mails.

### Results on the held-out test split (600 e-mails)
| Model | ROUGE-1 | ROUGE-L | ROUGE-L 95% CI |
|---|---|---|---|
| Fine-tuned | 0.339 | 0.332 | [0.303, 0.358] |
| Zero-shot | 0.123 | 0.110 | [0.100, 0.119] |

Difference in ROUGE-L (paired bootstrap, 2,000 resamples): **+0.222**, 95% CI [+0.196, +0.246].

### Limitations
- The writers are mostly employees of one US energy-trading company around 2000 to 2002. Their vocabulary, names and topics are over-represented; e-mail from other industries, cultures or dialects may get worse summaries.
- ROUGE rewards word overlap with one reference subject line. A good summary in different words scores low, so the numbers understate quality in some cases and cannot catch a fluent but wrong summary.
- The model can drop a negation or a date and produce a confident, wrong one-liner.

### Foreseeable misuse
- **Bulk surveillance:** summarizing many people's mail so a manager can skim it. The service has a per-address rate limit and stores no e-mail text, which makes it a poor tool for building such an archive, but it cannot stop someone from feeding it mail they should not read.
- **Over-trust:** treating the digest as the record. The dashboard and the API label every output as a model summary.

### What is stored
Only a keyed hash of each submitted e-mail, the two generated summaries (with contact details redacted), latency, and which experiment served it. The e-mail text itself is never written to the database or to logs.
