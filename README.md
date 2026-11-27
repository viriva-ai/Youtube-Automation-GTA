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
