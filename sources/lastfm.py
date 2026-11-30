"""
Last.fm integration — score tracks by global listener popularity.

Requires a free API key from https://www.last.fm/api/account/create
Set LASTFM_API_KEY in .env to enable.

The returned score dict maps normalized track names to a log-normalized
popularity score between 0.0 and 1.0. The most-played track for an artist
scores 1.0; other tracks are scored relative to that maximum using log
scaling to handle the power-law distribution of streaming counts.
"""

import logging
import math
import time
from typing import Optional

import requests

from cache import Cache

logger = logging.getLogger(__name__)

BASE_URL = 'http://ws.audioscrobbler.com/2.0/'
LASTFM_TTL = 7 * 24 * 3600   # 7 days — play counts shift slowly
MAX_TRACKS = 50
MAX_SIMILAR = 250            # the most Last.fm returns; your artists' neighbourhood needs the depth
REQUEST_DELAY = 0.25         # the API intro warns of suspension for "several calls per second"
ARTIST_NOT_FOUND = 6         # Last.fm error code, returned with HTTP 200


class LastFmClient:
    """
    Every lookup caches a definitive answer — including "no such artist" — for
    LASTFM_TTL, and caches nothing when the request fails, so the next run
    retries rather than living with a blank for a week.
    """

    def __init__(self, api_key: str, cache: Cache):
        self.api_key = api_key
        self.cache = cache
        self._last_request = 0.0

    def _request(self, method: str, artist_name: str, **params) -> Optional[dict]:
        """
        Return the parsed response, {} for an artist Last.fm doesn't know, or
        None when the request failed.
        """
        wait = self._last_request + REQUEST_DELAY - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self._last_request = time.monotonic()
        try:
            resp = requests.get(
                BASE_URL,
                params={'method': method, 'artist': artist_name, 'api_key': self.api_key,
                        'format': 'json', **params},
                timeout=10,
            )
            resp.raise_for_status()
            data = resp.json()
        except (requests.RequestException, ValueError) as e:
            logger.warning(f'Last.fm {method} error for "{artist_name}": {e}')
            return None
        if 'error' in data:
            if data['error'] == ARTIST_NOT_FOUND:
                return {}
            logger.warning(f'Last.fm {method} error for "{artist_name}": {data.get("message")}')
            return None
        return data

    def _cached(self, prefix: str, artist_name: str, fetch):
        cache_key = f'{prefix}:{artist_name.lower().strip()}'
        cached = self.cache.get(cache_key)
        if cached is not None:
            return cached
        result = fetch(artist_name)
        if result is not None:
            self.cache.set(cache_key, result, LASTFM_TTL)
        return result

    def get_popularity_scores(self, artist_name: str) -> dict[str, float]:
        """
        Return {normalized_track_name: popularity_score} for an artist.

        popularity_score = log(playcount) / log(max_playcount), so the
        most-played track scores 1.0 and others scale relative to it.
        """
        return self._cached('lastfm', artist_name, self._fetch_popularity_scores) or {}

    def get_artist_listeners(self, artist_name: str) -> Optional[int]:
        """
        Return the artist's Last.fm listener count — 0 when Last.fm has no such
        artist — or None when the lookup failed.
        """
        count = self._cached('lastfm_listeners', artist_name, self._fetch_artist_listeners)
        # -1 was once cached for both "no such artist" and failures; nearly all
        # were the former, and they expire within LASTFM_TTL.
        return 0 if count == -1 else count

    def get_similar_artists(self, artist_name: str) -> dict[str, float]:
        """
        Return {similar_artist_name_lower: match} with Last.fm's 0–1 match
        weights, strongest first; {} when there is no data.
        """
        return self._cached('lastfm_similar', artist_name, self._fetch_similar_artists) or {}

    def get_top_tags(self, artist_name: str) -> dict[str, int]:
        """
        Return {tag_lower: count} for an artist; counts are 0–100, relative to
        the artist's most-applied tag. {} when there is no data.
        """
        return self._cached('lastfm_tags', artist_name, self._fetch_top_tags) or {}

    def _fetch_top_tags(self, artist_name: str) -> Optional[dict[str, int]]:
        data = self._request('artist.getTopTags', artist_name, autocorrect=1)
        if data is None:
            return None
        tags: dict[str, int] = {}
        for entry in data.get('toptags', {}).get('tag', []):
            name = entry.get('name', '').strip().lower()
            try:
                count = int(entry.get('count', 0))
            except (ValueError, TypeError):
                count = 0
            if name and count > 0:
                tags[name] = count
        return tags

    def _fetch_similar_artists(self, artist_name: str) -> Optional[dict[str, float]]:
        data = self._request('artist.getSimilar', artist_name, limit=MAX_SIMILAR, autocorrect=1)
        if data is None:
            return None
        result: dict[str, float] = {}
        for entry in data.get('similarartists', {}).get('artist', []):
            name = entry.get('name', '').strip()
            try:
                weight = float(entry.get('match', 0))
            except (ValueError, TypeError):
                weight = 0.0
            if name and weight > 0:
                result[name.lower()] = weight
        return result

    def _fetch_artist_listeners(self, artist_name: str) -> Optional[int]:
        data = self._request('artist.getInfo', artist_name)
        if data is None:
            return None
        try:
            return int(data.get('artist', {}).get('stats', {}).get('listeners', 0))
        except (ValueError, TypeError):
            return None

    def _fetch_popularity_scores(self, artist_name: str) -> Optional[dict[str, float]]:
        data = self._request('artist.getTopTracks', artist_name, limit=MAX_TRACKS)
        if data is None:
            return None

        tracks = data.get('toptracks', {}).get('track', [])
        if not tracks:
            logger.debug(f'Last.fm: no tracks found for "{artist_name}"')
            return {}

        counts: list[tuple[str, int]] = []
        for t in tracks:
            name = t.get('name', '').lower().strip()
            try:
                count = int(t.get('playcount', 0))
            except (ValueError, TypeError):
                count = 0
            if name and count > 0:
                counts.append((name, count))

        if not counts:
            return {}

        max_count = max(c for _, c in counts)
        if max_count <= 1:
            # Every track has a single play — no popularity distribution to rank
            # on (and log(1) == 0 would divide by zero). Treat as no signal so the
            # Last.fm weight drops out of scoring cleanly, like the no-data case.
            return {}
        log_max = math.log(max_count)

        scores = {name: math.log(count) / log_max for name, count in counts}
        logger.debug(f'Last.fm: "{artist_name}": {len(scores)} tracks scored')
        return scores
