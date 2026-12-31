---
name: broll-film-reels
description: Git-DAG B-Roll Film Reel architecture for sequencing, validating, motion-bridging, and auditing multi-frame keyframe sequences (`c1 -> c2 -> c3 -> ...`) prior to video animation.
---

# B-Roll Film Reels — Git-DAG Keyframe Architecture

Treat sequential B-roll still frames like **commits and branches in Git** before animating them into video:

| Git Concept | B-Roll Film Reel Equivalent | Rule |
| :--- | :--- | :--- |
| **Commit (`sha256_16`)** | One visually audited keyframe still | Immutable pixel hash, exact pose/wardrobe/prop state |
| **Branch (`track_*`)** | One linear chronological keyframe reel (`>= 3` frames) | Strict `parent_sha` chain, zero consecutive duplicate hashes |
| **Rebase / Re-Order** | Re-sequencing beats into smoother physical progression | Non-destructive: hashes stay intact while motion flow improves |
| **Cherry-Pick + Motion-Bridge** | Inserting a beat from another variant with `bridge_in` (`50%` entry) + `bridge_out` (`50%` exit) | Eliminates sudden limb/pose teleports across adjacent frames |
| **Storyboard Strip** | Left-to-right equal-scale visual strip (`reel_strip_1080p.jpg`) | Enables instant single-glance continuity QA before spending video credits |

## Motion-Bridge Pair Law
Never place an abrupt full-limb or posture jump between two adjacent keyframes intended for continuous interpolation. Generate `bridge_in` (`[start_frame, target_frame]`, prompting the `50%` midpoint) and `bridge_out` (`[target_frame, return_frame]`) so every animated edge stays physically smooth.

## CLI Usage (`vfx_studio.broll_reel`)
```bash
# Build a SHA-locked linear reel + storyboard strip
python3 -m vfx_studio.cli reel-create \
  --track-dir reels/scene_01_track_a \
  --frames keyframes/k01.jpg keyframes/k02.jpg keyframes/k03.jpg \
  --deltas "unobserved_rest" "notices_camera" "warm_smile"

# Validate chain integrity (EXIT 0 = ALLOW, EXIT 2 = REJECT)
python3 -m vfx_studio.cli reel-validate --track-dir reels/scene_01_track_a
```
