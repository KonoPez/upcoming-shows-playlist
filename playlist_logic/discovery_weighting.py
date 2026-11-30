"""
Artist scoring and slot allocation for the discovery playlist.

Unlike the prep playlist (where every calendar artist is included), the
discovery pipeline must decide *which* artists to include based on how
much the user is likely to enjoy them.

Enjoyment score formula:
  score = (FAMILIARITY_W * familiarity
         + SIMILARITY_W  * similarity        (two-step Last.fm similarity to your artists)
         + TAG_W         * tag_similarity)   (Last.fm tags vs your tag profile)
          / weights of the signals present
        + small_act_boost(listeners)

Every signal is on an absolute scale, so an artist's score does not depend on
who else is playing nearby.

Selection and slot allocation share one weight per artist:
  weight = enjoyment^ENJOYMENT_EXPONENT * proximity_decay

The exponent means the top artists claim a disproportionately larger
share of the playlist than the tail — intentionally steeper than the
prep playlist, since there's no sunk cost from having bought tickets.
"""

import logging
import math
from collections import defaultdict
from datetime import date
from typing import Optional

from playlist_logic.weighting import concert_weight
from sources.models import Artist
from sources.lastfm import LastFmClient

logger = logging.getLogger(__name__)

FAMILIARITY_W        = 0.65
SIMILARITY_W         = 0.175
TAG_W                = 0.175
ENJOYMENT_EXPONENT   = 1.5      # steeper decay toward low-scoring artists
SMALL_ACT_BOOST      = 0.025    # added for an act with no Last.fm listeners...
SMALL_ACT_LISTENERS  = 10_000   # ...tapering linearly to nothing at this many
CANDIDATE_NEIGHBOURS = 50       # a candidate's similar artists that count, strongest first
MIN_TAG_COUNT        = 10       # Last.fm tag counts are 0–100, relative to the artist's top tag


def small_act_boost(listeners: Optional[int]) -> float:
    """
    Enjoyment bonus for acts too small for Last.fm to know their taste
    neighbours. None means the lookup failed, which earns nothing: a famous
    act whose request timed out must not be mistaken for an unknown one.
    """
    if listeners is None:
        return 0.0
    return SMALL_ACT_BOOST * max(0.0, 1.0 - listeners / SMALL_ACT_LISTENERS)


def score_artist_enjoyment(
    familiarity: float,
    similarity: Optional[float] = None,
    tag_similarity: Optional[float] = None,
    listeners: Optional[int] = None,
) -> float:
    """
    Blend the taste signals by FAMILIARITY_W / SIMILARITY_W / TAG_W, normalised
    by the weights of the signals present (None = no data), then add the
    small-act boost.
    """
    total_w = FAMILIARITY_W
    score   = FAMILIARITY_W * familiarity

    if similarity is not None:
        total_w += SIMILARITY_W
        score   += SIMILARITY_W * similarity

    if tag_similarity is not None:
        total_w += TAG_W
        score   += TAG_W * tag_similarity

    return score / total_w + small_act_boost(listeners)


def taste_neighbourhood(taste_profile: dict[str, float], lastfm_client: LastFmClient) -> dict[str, float]:
    """
    Return {artist_name_lower: closeness} for your artists and everyone Last.fm
    lists as similar to them. Your own artists count at their taste score;
    a neighbour counts at match weight × the taste score of the artist it
    neighbours, keeping the strongest route.
    """
    neighbourhood: dict[str, float] = {}
    for name, score in taste_profile.items():
        neighbourhood[name] = max(neighbourhood.get(name, 0.0), score)
        for similar_name, weight in lastfm_client.get_similar_artists(name).items():
            neighbourhood[similar_name] = max(neighbourhood.get(similar_name, 0.0), weight * score)
    return neighbourhood


def compute_artist_similarity_scores(
    candidate_names: list,
    taste_profile: dict[str, float],
    lastfm_client: LastFmClient,
) -> dict[str, Optional[float]]:
    """
    Return {artist_name_lower: similarity} for each candidate, or None when
    Last.fm lists no similar artists for them.

    Two steps, met in the middle: a candidate's similar artists are looked up
    in `taste_neighbourhood`, so a candidate counts as close when it shares
    neighbours with your artists, not only when it names them outright. The
    cost is one request per taste artist rather than one per neighbour.

        raw = sum(match weight * neighbourhood closeness)   over the candidate's
                                                            CANDIDATE_NEIGHBOURS
        similarity = raw / (raw + 1)

    The scale is absolute, so one weak match no longer becomes 1.0 because
    nobody else nearby matched at all.

    taste_profile keys must already be lowercased.
    """
    neighbourhood = taste_neighbourhood(taste_profile, lastfm_client)

    scores: dict[str, Optional[float]] = {}
    for name in candidate_names:
        similar = lastfm_client.get_similar_artists(name)
        if not similar:
            scores[name.lower()] = None
            continue
        nearest = sorted(similar.items(), key=lambda kv: -kv[1])[:CANDIDATE_NEIGHBOURS]
        raw = sum(weight * neighbourhood.get(other, 0.0) for other, weight in nearest)
        scores[name.lower()] = raw / (raw + 1)
    return scores


def _tag_vector(tags: dict[str, int]) -> dict[str, float]:
    kept = {tag: count for tag, count in tags.items() if count >= MIN_TAG_COUNT}
    total = sum(kept.values())
    return {tag: count / total for tag, count in kept.items()} if total else {}


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    dot = sum(value * b.get(key, 0.0) for key, value in a.items())
    norm = math.sqrt(sum(v * v for v in a.values())) * math.sqrt(sum(v * v for v in b.values()))
    return dot / norm if norm else 0.0


def compute_tag_similarity_scores(
    candidate_names: list,
    taste_profile: dict[str, float],
    lastfm_client: LastFmClient,
) -> dict[str, Optional[float]]:
    """
    Return {artist_name_lower: cosine similarity} between each candidate's
    Last.fm tags and your tag profile, or None when the candidate has no tag
    of at least MIN_TAG_COUNT.

    The profile is each taste artist's tags, normalised to sum to 1 and
    weighted by their taste score, so heavily played artists define it.
    """
    profile: dict[str, float] = defaultdict(float)
    for name, score in taste_profile.items():
        for tag, share in _tag_vector(lastfm_client.get_top_tags(name)).items():
            profile[tag] += score * share

    scores: dict[str, Optional[float]] = {}
    for name in candidate_names:
        vector = _tag_vector(lastfm_client.get_top_tags(name))
        scores[name.lower()] = _cosine(vector, profile) if vector else None
    return scores


def compute_discovery_weights(
    artists: dict[str, Artist],
    enjoyment_scores: dict[str, float],
    today: date,
) -> dict[str, float]:
    """
    weight = enjoyment^ENJOYMENT_EXPONENT * proximity, using each artist's
    nearest upcoming concert.
    """
    weights: dict[str, float] = {}
    for artist_id, artist in artists.items():
        enjoyment  = enjoyment_scores.get(artist_id, 0.0)
        proximity  = max(
            (concert_weight(c.days_until(today)) for c in artist.concerts),
            default=0.0,
        )
        weights[artist_id] = (enjoyment ** ENJOYMENT_EXPONENT) * proximity

    return weights


def select_discovery_artists(
    artists: dict[str, Artist],
    enjoyment_scores: dict[str, float],
    today: date,
    max_artists: int,
) -> dict[str, float]:
    """
    Return {artist_id: weight} for the max_artists heaviest candidates, by the
    same enjoyment × proximity weight that allocates their time.

    Selecting on enjoyment alone spent slots on shows two months out that then
    drew a minute each, while a good match playing this week went unpicked.
    Discovery reruns every few days, so a far-off show is reconsidered as it
    approaches. There is no score floor; only an artist with zero weight — no
    signal at all — is left out, since it would draw no time.
    """
    weights = compute_discovery_weights(artists, enjoyment_scores, today)
    ranked = sorted((aid for aid, w in weights.items() if w > 0), key=lambda aid: -weights[aid])
    selected = {aid: weights[aid] for aid in ranked[:max_artists]}

    logger.info(
        f'Discovery: {len(artists)} candidates → {len(ranked)} with any signal '
        f'→ {len(selected)} selected'
    )
    return selected
