# Youtube-Automation-GTA

Cheap first-pass filter for [HypeCuts](https://www.youtube.com/@HypeCuts-j4v) GTA 6 clips. This public repo runs on GitHub Actions every two hours, throws out obvious junk, and pings a private webhook only when a clip survives. Final judgment, captions, render and posting still happen on the HypeCuts machine — never here.

The repo holds **no** YouTube or Instagram tokens, no video files, and no secrets. Webhook credentials live in repository secrets.

## Flow

1. **Discover** official Twitch clips (and short videos on enabled YouTube channels) with yt-dlp, only from streamers who permit or tolerate clipping (`channels.yaml` + `streamers.csv`). Lysium is never searched.
2. **Metadata filters** (no download): GTA 6 title/game tag, length 10–60s, skip story-cutscene titles, NSFW titles, leaked-ending titles, clipper re-uploads, and clip slugs already listed in `state/seen_slugs.json`.
3. **Media filters** on the top few new clips (downloaded temporarily, then deleted):
   - near-silent / no audio
   - music-heavy audio (YAMNet, CPU)
   - too-dark frames
   - static menu / cutscene-like frames (letterbox + missing HUD)
   - NudeNet nudity screen (hard-reject only when most frames are explicit; lighter hits are flagged for the box to blur or drop)
4. If any clips survive, the workflow `POST`s a small JSON payload to `HYPECUTS_WEBHOOK_URL`. The HypeCuts box then runs `python -m hypeclips ingest payload.json`, downloads the source, and does the real analysis.
5. Seen slugs are written back to `state/seen_slugs.json` (and cached) so the same clip is not re-sent.

## Webhook payload and signature

The request body is compact JSON:

```json
{"clips":[{"slug":"...","channel":"rubius","url":"https://www.twitch.tv/rubius/clip/...","title":"...","duration":28.4,"game":"Grand Theft Auto VI","score":0.71,"flags":["music spans 1 (ratio 8%)"]}]}
```

The workflow **only POSTs when `clips` is non-empty**.

Headers:

- `Content-Type: application/json`
- `X-Hub-Signature-256: sha256=<hex>` — HMAC-SHA256 of the **exact raw request body** (the compact UTF-8 bytes above), using the `HYPECUTS_WEBHOOK_SECRET` repository secret. This is the same scheme GitHub uses for webhook deliveries.

Verify with:

```python
import hmac, hashlib
expected = "sha256=" + hmac.new(secret.encode(), body, hashlib.sha256).hexdigest()
hmac.compare_digest(expected, header)
```

## Local run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# ffmpeg must be on PATH
python -m prefilter run --hours 24 --channels rubius caseoh_ --media-top 3 --no-webhook --out survivors.json
```

`--dry-run` skips both the webhook and the seen-slug update. `--no-media` applies only the metadata filters (no downloads).

## What this repo will never do

- Store or upload YouTube / Instagram credentials
- Commit or artifact video files
- Post a clip, write captions, or make a keep/drop quality judgment beyond the cheap screens above

## Growth analytics (`growth.yml`)

Twice a day (07:10 and 19:10 IST) a separate workflow reads **public** YouTube data only and writes `state/growth_params.json`:
@HypeCuts-j4v subscribers and Shorts views vs the Shorts YPP tiers (500 subs + 3M views / 90 days, 1,000 subs + 10M), what GTA 6
Shorts are trending (title styles, keywords, hashtags, length), the best posting hours in IST, and how our own posts perform.
`state/growth_history.json` keeps 30 days of observations so the hour-of-day estimate sharpens over time, and `state/our_posts.json`
is the public list of our uploads (`python -m hypeclips growth-export --push` on the box refreshes it).
The HypeCuts box reads the JSON as suggestions only; every guardrail (truthful titles, no leak/ending bait, credits, pacing caps)
stays enforced there. Optional repo secret `YT_API_KEY` (YouTube Data API key) gives exact subscriber counts and publish times;
without it the job degrades gracefully. No OAuth tokens or other secrets are used here.

## Dedupe, pre-roll gate, reaction check and prep package

Before the webhook fires, each survivor now also has to pass:

- **Moment dedupe**: same VOD within +-90 s of an already-sent moment (or same slug) is skipped. History is kept in `state/sent_moments.json` and pruned after 14 days.
- **Usable pre-roll**: >= 10 s of earlier footage must be fetchable from the VOD (direct HLS segments, audio-aligned to the clip). Clips with no VOD, at the VOD start/end, or with music in the pre-roll (a music-only start is trimmed if >= 10 s stay clean) are skipped. See `prefilter/preroll.py`.
- **Reaction**: `filters.reaction` in `config.yaml` (loudness spike vs median, and a dead silent+static last ~6 s).

Accepted clips (<= `max_survivors`) get a prep package built on the runner (`prefilter/prep.py`): stitched `source.mp4` (pre-roll + clip),
`transcript.json` (word timestamps, faster-whisper base), `sheets/sheet_NN.jpg` (1 frame/s contact sheets with timestamps),
`metrics.json` (loudness curve, silence spans, music, reaction) and `preroll.json`. It is uploaded as the asset of a **draft release**
(`pkg-<slug>-<epoch>`, private to collaborators although the repo is public, pruned after 3 days) and the payload carries
`package.url` (GitHub API asset URL), `package.sha256`, `metrics` and `preroll_seconds`.
Packages also carry `prep.json` (`prefilter/narration.py`, deterministic, optional for old consumers): word-timed transcript and spoken
lines, speech-free/quiet gaps (>= 0.8 s), loudness stats (LUFS/LRA/peak, speech ratio, words per minute), a suggested setup start /
payoff / reaction end (audio energy peak + transcript, chat spike for VOD moments) and ranked intro windows for a voiceover.
The box uses it to place the narration and to size the intro/outro word budgets; packages without it keep working.
The box downloads it with `gh api -H "Accept: application/octet-stream" <path>` (done by `hypeclips ingest`).

`python -m prefilter prep --url <twitch clip url> [--publish]` builds one package by hand; the `prep-test` workflow does the same on a runner.

## Ready queue (no webhook wakes)

`deliver: queue` (default) stops the pre-filter from POSTing to the Grok Bot webhook. Accepted + prepared clips are appended to
`state/ready_queue.json` (committed each pass) with the old payload fields plus `queued_at`. The queue keeps the 30 highest scores,
entries expire after 48 h (their draft-release packages are deleted), and packages of queued clips are protected from age pruning
(`prep.keep_days: 4`). Moment dedupe still applies. `deliver: webhook` restores the old POST.

The box pulls with `cd /workspace/hypeclips && .venv/bin/python -m hypeclips queue-pull --max 2`: it syncs this clone, ingests the top N
unconsumed entries (package-aware, falls back to local download), removes them from the queue and records them in `state/consumed.json`
(plus a local copy in `data/ready_queue_consumed.json`), then pushes. Failed ingests are not marked consumed.

Loop: each loop runs ~348 min with a pass every ~6 min (+ pass time) and dispatches the next loop when it ends (concurrency group
`prefilter`, one running + one pending). The `*/20` schedule is a backup kick.

### Lean review files (`plan_draft.json`, `review_grid.jpg`, `review.txt`)
Added to every prep package so the posting routine reads ONE image and ONE short text file per clip. `prefilter/review.py` builds them
deterministically: suggested setup/payoff/reaction window, exclude ranges (black frames, menu/static screens), slur mute ranges (word-timed
wordlist), caption slots, narrator word budgets, credit text from the streamer's permission, and risk flags (music %, black/menu runs,
cutscene ratio, late-story/"final"/"ending" keywords, NudeNet hits). Everything is a suggestion: the box analysis stays authoritative, and a
failure in this step never blocks the package.
