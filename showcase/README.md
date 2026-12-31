# Worked Showcase — Musabela Ortho Pro Plus™ (5 Finished `1080p60` UGC Examples)

This showcase bundles **5 complete, verified `1080p60` production videos** (`~22 MB` each, `1080×1920`, `60/1` fps, `bt709/tv`, `-14 LUFS` stereo AAC) generated end-to-end by **Antigravity VFX Studio** for a single e-commerce brief:

- **Product:** Musabela Ortho Pro Plus™ Orthopedic Shoes (Women, Triple-Black Knit Mesh)
- **URL:** `https://musabela.com/products/ortho-pro-plus-our-most-advanced-orthopedic-shoes-women`
- **Marketing Angle:** Reduces daily foot & heel pain for women 45+
- **Core Product Benefit:** *"The most comfortable shoes you'll ever wear"*

![5-Ad Production Showcase Overview](keyframes/FULL_5_AD_SHOWCASE_BOARD.jpg)

---

## Why Both V2 (Indirect Organic UGC) and V1 (Baseline) Are Included

1. **V2 Indirect Organic UGC (`AD1_V2`, `AD2_V2`, `AD3_V2`) — Recommended Default:** Three completely different lived-in everyday creator locations and outfits (parked SUV after errands, morning front porch with coffee, sunny neighborhood sidewalk with iced coffee), zero QVC product-holding, zero `"stop scrolling"` / `"tap below"` pitch copy, natural ambient sound, and effortless on-foot product reveals (`DEFECT_QVC_DIRECT_AD_STAGING = 0.0071`, `DEFECT_PLASTIC_AI_LOOK = 0.0207`).
2. **V1 Baseline Reference Pair (`V1_AD2`, `V1_AD3`) — Creative Range & Origin:**
   - **`V1_AD2_HARD_FLOOR_RELIEF_1080p60.mp4`** proves **100% same-room continuity** (`[Shot-A Keyframe, Clean Product]`) for a sharper direct-response problem-to-relief cut (seated rubbing an aching heel -> standing upright in the exact same hallway wearing the shoes).
   - **`V1_AD3_OUTDOOR_WEAR_TEST_1080p60.mp4`** is the original candid outdoor walk-and-talk that felt noticeably more authentic than staged indoor ads and directly inspired the V2 indirect organic UGC upgrade.

---

## Complete Asset Inventory (`final_ads_1080p60/`)

| File | Track | Setting & Format | QA Verdict (`qa_receipts/`) |
| :--- | :--- | :--- | :--- |
| `AD1_V2_CAR_CONFESSION_1080p60.mp4` | V2 Indirect UGC | Parked SUV errands -> open car door with groceries (`20s`) | `ALLOW / ALLOW` (`0` vetoes) |
| `AD2_V2_PORCH_COFFEE_1080p60.mp4` | V2 Indirect UGC | Front porch coffee steps -> red brick walkway (`20s`) | `ALLOW / ALLOW` (`0` vetoes) |
| `AD3_V2_SIDEWALK_ICEDCOFFEE_1080p60.mp4` | V2 Indirect UGC | Dappled sunlit sidewalk iced-coffee walk -> mid-stride (`20s`) | `ALLOW / ALLOW` (`0` vetoes) |
| `V1_AD2_HARD_FLOOR_RELIEF_1080p60.mp4` | V1 Direct-Response | Oak entryway bench heel-pain -> standing same hallway (`20s`) | `ALLOW / ALLOW` (`0` vetoes) |
| `V1_AD3_OUTDOOR_WEAR_TEST_1080p60.mp4` | V1 Outdoor Baseline | Original candid suburban sidewalk wear-test vlog (`20s`) | `ALLOW / ALLOW` (`0` vetoes) |

---

## Reproducing the Polish Pipeline Locally

```bash
python3 scripts/polish_1080p60.py \
  --inputs raw_shot_a.mp4 raw_shot_b.mp4 \
  --out showcase/final_ads_1080p60/AD_OUTPUT_1080p60.mp4 \
  --qa-dir showcase/qa_receipts
```

Inspect `qa_receipts/` for every video's verified `V_FIDELITY_UNIVERSAL` and `V_AUDIO_UNIVERSAL` receipt plus `CROSS_AD_V2_SYSTEM_ONE_RECEIPT.json`.
