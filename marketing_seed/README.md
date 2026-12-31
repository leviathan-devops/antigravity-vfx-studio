# Open Marketing Seed — User-in-the-Loop Auto-Research & Recursive Self-Improvement

This folder is your **brand's living creative brain**. You do **not** need to know anything technical to fill it out — you can either edit the two Markdown files directly or simply tell your Antigravity agent:

> *"Interview me to fill out `marketing_seed/` for my brand, then run Round 1 of the Marketing Auto-Research RSI workflow (`workflows/marketing_rsi_loop.py`)."*

## What Lives Here

| File | Purpose |
| :--- | :--- |
| `BRAND_AND_CUSTOMER_SEED.md` | Your product URL, real customer profile, daily pain points in customers' own words, common skepticism/objections, reviews, and store goals. |
| `MARKETING_STYLE_SEED.md` | Your desired vibe (organic indirect TikTok UGC vs. hybrid direct-response), CTA softness dial (`0–5`), everyday creator settings, voice style, and banned ad clichés. |
| `EXPERIMENT_LEDGER.json` | Permanent memory of every marketing hypothesis tested, your exact thumbs-up / thumbs-down feedback, why it worked or failed, and what got promoted into saved templates or studio skills. |
| `rounds/` *(auto-created)* | Plain-English research & script proposal packets emitted by `workflows/marketing_rsi_loop.py` for your review between rounds. |
| `templates/` *(auto-created)* | Proven winning scene formats, voice locks, and hook skeletons promoted once you approve them. |

## How the Human-in-the-Loop RSI Loop Works

1. **You supply the seed** (product, customer reality, marketing taste — or let your agent interview you in 2 minutes).
2. **Your agent runs parallel auto-research** (`workflows/marketing_rsi_loop.py`): 4 specialist agents mine customer language, design lived-in non-ad UGC hooks, pressure-test conversion psychology, and propose studio skill/template upgrades.
3. **You stay in the driver's seat:** The workflow pauses after every round and shows you crisp plain-English proposals (plus optional `$0` `2K` visual keyframe previews). You tell the agent what feels real and what feels fake.
4. **The studio upgrades itself:** Your feedback is recorded into `EXPERIMENT_LEDGER.json`, winning formats become reusable templates, banned clichés become automatic rules, and the next round starts smarter — repeating until you love the creative direction and are ready to render `1080p60` videos.
