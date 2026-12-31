# Worked Showcase — Musabela Ortho Pro Plus™ (Indirect Organic TikTok UGC v2)

This showcase demonstrates the complete **Antigravity VFX Studio** 5-stage pipeline end-to-end on a real e-commerce brief engineered for **authentic, indirect organic TikTok UGC** (zero QVC shoe-holding, zero `"stop scrolling"` / `"tap below"` direct-pitch infomercial copy):

- **Product:** Musabela Ortho Pro Plus™ Orthopedic Shoes (Women, Triple-Black Knit Mesh)
- **URL:** `https://musabela.com/products/ortho-pro-plus-our-most-advanced-orthopedic-shoes-women`
- **Marketing Angle:** Reduces daily foot & heel pain for women 45+ (told through relatable lived-in moments)
- **Core Product Benefit:** *"The most comfortable shoes you'll ever wear"*
- **Target Platform:** TikTok (`9:16` vertical `1080×1920`, `60/1` fps, `bt709/tv`, `-14 LUFS` stereo AAC, `<25 MB` delivery masters)

---

## Indirect UGC Creative Principle (Why This Converts Better Than Direct Pitch Ads)

Instead of staging the same outfit in a bright kitchen holding a shoe up to the lens, all three variations are shot as **genuinely different everyday TikTok lifestyle moments** featuring the exact same 48-year-old creator (**Claire**) across **3 distinct real-world outfits and locations** — talking to her phone like a real friend before cutting naturally to full-body on-foot wear in the exact same scene:

![Indirect Organic UGC v2 Storyboard](keyframes/V2_INDIRECT_UGC_STORYBOARD_BOARD.jpg)

1. **Product Isolation (`product_refs/musabela_ortho_pro_plus_black_clean.jpg`):** Stripped website badges and text overlays onto a clean neutral background so every full-body Shot-B frame renders the exact breathable black knit mesh, crisp white forefoot/tongue `M` mark, black laces, and chunky matte-black cushioned sole with zero text artifacts.
2. **Consistent 48-Year-Old Avatar (`avatar_canon/CLAIRE_CANON_MASTER_2K.jpg` & `4K`):** Locked once with natural overcast daylight skin texture, fine smile lines, warm chestnut hair with subtle silver strands, small gold hoops, and slim gold wristwatch.
3. **6 Audited `2K` (`1530×2720`) Keyframes (`keyframes/`):**
   - **Shot-A Hooks (3 distinct lived-in settings & outfits):** Parked SUV post-errands in cream cardigan (`v2_kf1a`), front porch morning coffee in oatmeal crewneck (`v2_kf2a`), and sunny suburban sidewalk iced-coffee walk in olive utility jacket (`v2_kf3a`).
   - **Shot-B Natural On-Foot Reveals (`[Shot-A, Clean Product]` multi-ingredient lock):** Exact same car/parking lot (`v2_kf1b`), exact same weathered porch & red brick path (`v2_kf2b`), and exact same tree-lined concrete sidewalk mid-stride (`v2_kf3b`) wearing the triple-black Musabela Ortho Pro Plus sneakers naturally on both feet.

---

## The 3 Production Indirect UGC Variations (`final_ads_1080p60/`)

| File | Format & Setting | Indirect UGC Story Arc | Spoken Script (Conversational Peer Delivery) |
| :--- | :--- | :--- | :--- |
| `AD1_V2_CAR_CONFESSION_1080p60.mp4` | Post-Errands Parked SUV Confession (`20s`, 2-shot parking-lot cut) | Relatable post-errands dashboard rant in parked SUV with quiet cabin acoustics -> cuts cleanly to stepping out beside the open car door holding groceries in the exact triple-black sneakers | **Shot A:** *"Okay, why did nobody warn me that after forty-five, just surviving a normal Saturday errand run makes your heels throb?"* **Shot B:** *"Honestly, switching to these little black Musabelas saved my feet. Zero heel ache all day—easily the most comfortable shoes I own."* |
| `AD2_V2_PORCH_COFFEE_1080p60.mp4` | Front-Porch Morning Coffee Storytime (`20s`, 2-shot porch-to-path cut) | Casual morning coffee vent on weathered porch steps (with genuine natural coffee sip & distant birds) -> cuts cleanly to standing effortlessly on the red brick walkway wearing the shoes | **Shot A:** *"I used to kick my shoes off the second I got home because my arches were literally burning by three o'clock."* **Shot B:** *"My friend finally made me try these Musabela Ortho Pro Plus sneakers, and oh my gosh—most comfortable shoes I've ever worn."* |
| `AD3_V2_SIDEWALK_ICEDCOFFEE_1080p60.mp4` | Neighborhood Iced-Coffee Walk-and-Talk (`20s`, 2-shot handheld street vlog) | Candid selfie walk down dappled sunlit sidewalk laughing off the "ugly orthopedic shoe" myth -> cuts cleanly to full-body mid-stride proof with real footsteps and soft organic creator sign-off | **Shot A:** *"Wait—I swore I'd never wear orthopedic shoes because I thought they all looked hideous, until my heels gave up last month."* **Shot B:** *"Six miles in these black Musabelas today and zero foot pain. Seriously the most comfortable shoes ever—I'll drop them in my bio."* |

---

## Reproducing the Polish Pipeline Locally

```bash
python3 scripts/polish_1080p60.py \
  --inputs raw_shot_a.mp4 raw_shot_b.mp4 \
  --out showcase/final_ads_1080p60/AD_OUTPUT_1080p60.mp4 \
  --qa-dir showcase/qa_receipts
```

See `qa_receipts/` for the verified `V_FIDELITY_UNIVERSAL` (`1080×1920`, `60/1` fps, `bt709/tv`, strobe/sharpness/ringing), `V_AUDIO_UNIVERSAL` (A/V sync, TruePeak, clipping, loudness, spectral cleanliness), and cross-ad multimodal audit (`CROSS_AD_V2_SYSTEM_ONE_RECEIPT.json`, `DEFECT_QVC_DIRECT_AD_STAGING=0.0071`, `DEFECT_PLASTIC_AI_LOOK=0.0207`, `PASS_IDENTITY_LOCKED=0.9123`) receipts for all three variations.
