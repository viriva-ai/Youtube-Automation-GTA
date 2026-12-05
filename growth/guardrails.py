"""Hard guardrails shared by every growth recommendation. Anything matching is never recommended."""
from __future__ import annotations
import re

# sexualised / explicit language (mirrors hypeclips.plan.SEXUAL_LANGUAGE_RE plus common bait words)
SEXUAL_RE = re.compile(
    r"nsfw|\bnude|naked|nudity|strip\s*club|stripper|only\s*fans|porn|xxx|boob|titt|\btits\b|penis|pussy|vagina|"
    r"genital|blowjob|handjob|sex\b|sexy|masturbat|horny|hentai|cumshot|orgasm|topless|underwear|without\s*pants|"
    r"no\s*pants|thong|lingerie|bikini|\b18\+",
    re.I,
)
# leaks, spoilers and ending bait (owner rule: banned)
LEAK_RE = re.compile(r"\bleak(?:s|ed)?\b|spoil(?:er|ers|ed)?\b|\bending\b|final\s*boss|secret\s*ending|"
                     r"end\s*credits|post[- ]?credits|\bfinale\b|\bwho\s*dies\b|\bdies\b|\bdeath\s*of\b", re.I)
TAG_LEAK_RE = re.compile(r"leak|spoil|ending|finale|secret", re.I)   # substring match: #GTA6Leaks
# spam-style / irrelevant growth hashtags: tag stuffing, engagement bait, follow-for-follow
SPAM_TAG_RE = re.compile(r"^#?(fyp|foryou|foryoupage|viral|trending|trend|xyzbca|follow\w*|like\w*|sub(?:scribe)?\w*|"
                         r"views|explore|reels|tiktok|f4f|l4l|shortsvideo|shortsfeed|youtubeshorts|ytshorts|"
                         r"shortsyoutube|youtube|new|best|top|fypシ|blowup|goviral|1million\w*)$", re.I)
# clickbait / misleading phrases never suggested in titles
CLICKBAIT_RE = re.compile(r"you\s*won'?t\s*believe|gone\s*wrong|\bexposed\b|\bshocking\b|\bbanned\b|\bsecret\b|"
                          r"\bfake\b|\bfree\b|giveaway|\b100%\b|\bmust\s*watch\b|\bclickbait\b", re.I)

STOPWORDS = set("""a an and are as at be but by for from had has have he her his how i if in into is it its just me my
no not of on or our out she so than that the their them then there they this to too up was we were what when where
which who why will with you your do did does done get got gets going gonna can could would should one two all any
more most some such only own same very like also about after before over under again here now new vs via ft feat
gta gta6 gtavi vi six 6 6th video videos shorts short clip clips live stream streamed full part episode ep official
trailer game gaming gameplay time day days playing play played everything thing things way make look back still really even
people guy guys best top video watch see use using need want know take come say said much many every first-person
little big good bad""".split())

# generic, always-relevant tags we allow even when the clip text does not repeat them.
# Any other tag is "topical" and only used when the clip itself mentions it.
GENERIC_TAGS = {"#gta6", "#gtavi", "#gta6gameplay", "#gaming", "#gamingshorts", "#rockstargames", "#funnymoments",
                "#gamingclips", "#streamerclips", "#shorts"}
# topical tags need the clip's own text to mention the topic


def text_ok(text: str) -> bool:
    """True when text has no sexual, leak/ending or clickbait wording."""
    return not (SEXUAL_RE.search(text or "") or LEAK_RE.search(text or "") or CLICKBAIT_RE.search(text or ""))


def tag_ok(tag: str) -> bool:
    t = (tag or "").strip()
    if not re.fullmatch(r"#?[A-Za-z0-9_]{2,30}", t):
        return False
    return not (SEXUAL_RE.search(t) or TAG_LEAK_RE.search(t) or SPAM_TAG_RE.match(t))
