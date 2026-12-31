---
name: authenticated-flow-browser
description: Zero-API-burn Google Flow Ultra (`Nano Banana 3` images at 0 credits + `Omni 1.2 Flash` 9:16 speaking/silent video) automation workflow over an already-authenticated Chrome DevTools Protocol (CDP) session.
---

# Authenticated Google Flow Browser Workflow (CDP Pattern)

## Why Drive Authenticated Flow Over CDP?
- **Zero Per-Call Image API Spend:** Google Flow Ultra includes `0`-credit `Nano Banana 3` `2K` generation (`9:16`, `3:4`, `16:9`) with multi-ingredient anchoring (`[Locked Avatar Master, Clean Product Ref]`).
- **Native Lip-Synced Speaking Video (`Omni 1.2 Flash`):** Generates `3s–15s` `9:16` clips with synchronized natural voice, micro-expressions, and room/outdoor ambience using subscription credits instead of per-second API billing.
- **Zero Blind Polling:** Every step verifies attached ingredient chips, duration settings, and live DOM state immediately—catching UI popovers or policy refunds in 1 second instead of stalling.

## Core Production Loop
1. **Launch Chrome with Remote Debugging** (e.g., `--remote-debugging-port=9222 --user-data-dir=<profile_dir>`), sign in once to your Google AI Ultra account, and open `https://flow.google.com/?pli=1` (always append `?pli=1` so Flow skips the signed-out landing shell).
2. **Create One Isolated Flow Project per Campaign:** Click `Projects` -> `New project`, rename it, and switch to `All media`.
3. **Upload Clean Product / Reference Assets:** Open `+ Add ingredients` -> `Upload media` (intercepting the file chooser over CDP with zero OS dialogs).
4. **Generate Keyframes via `/image` (`Nano Banana 3 | 9:16 | 2K | High`):**
   - Generate `x2` candidates for your master avatar anchor, download lossless `=s0` masters (`replace =s512-rw with =s0`), inspect natively, and lock 1 winner.
   - Attach `[Locked Avatar, Clean Product]` for every scene keyframe (`x1`, `0` credits), pull lossless `=s0` `2K` masters, and inspect natively before spending any video credits.
5. **Animate via `/video` (`Omni 1.2 Flash | 9:16 | 720p | x1`):**
   - Note Flow's duration slider mapping: `value = seconds - 3` (`7 -> 10s`, `12 -> 15s`). Always assert the `Settings trigger` text displays your target duration before clicking `Start generation`.
   - Attach exactly `1` audited keyframe per clip, submit clean single-take narrative prompts with consistent vocal timbre locks, and download the signed high-bitrate MP4 stream directly from the player `<video>.currentSrc`.
6. **Finish Locally on GPU:** Run `scripts/polish_1080p60.py` on your downloaded clips to produce final `1080p60` BT.709/TV masters with verified fidelity & audio receipts.
