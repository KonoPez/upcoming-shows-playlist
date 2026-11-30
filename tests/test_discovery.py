"""
Tests for the discovery playlist pipeline.

Covers:
  - playlist_logic/discovery_weighting.py  — pure scoring and allocation functions
  - cache.get_artist_play_counts           — DB helper used by discovery
  - sources/ticketmaster._concerts_from_event / get_local_events — new TM methods
  - sources/lastfm listeners / similar artists / top tags
  - Regression: every artist selected by select_discovery_artists receives a
    non-zero duration budget from allocate_slots
"""

import math
from datetime import date, timedelta
from typing import Optional
from unittest.mock import MagicMock, patch

import pytest

from cache import Cache
from playlist_logic.discovery_weighting import (
    ENJOYMENT_EXPONENT,
    FAMILIARITY_W,
    SIMILARITY_W,
    SMALL_ACT_BOOST,
    SMALL_ACT_LISTENERS,
    TAG_W,
    compute_artist_similarity_scores,
    compute_discovery_weights,
    compute_tag_similarity_scores,
    score_artist_enjoyment,
    select_discovery_artists,
    small_act_boost,
)
from playlist_logic.scoring import FAMILIAR_AT_N_PLAYS
from playlist_logic.weighting import (
    allocate_slots,
    compute_artist_familiarity_scores,
    concert_weight,
)
from sources.models import Artist, Concert
from sources.ticketmaster import TicketmasterClient, _concert_from_dict, _concerts_from_event


_TODAY = date(2024, 6, 1)


# ── Helpers ───────────────────────────────────────────────────────────────────

def _artist(artist_id: str, days_until: int) -> Artist:
    return Artist(
        spotify_id=artist_id,
        name=artist_id,
        concerts=[Concert(
            event_name='Test Show',
            artist_name=artist_id,
            event_date=_TODAY + timedelta(days=days_until),
            venue='Test Venue',
            source='ticketmaster_discovery',
        )],
    )


def _tm_event(
    artist_names: list[str],
    local_date: str = '2024-07-01',
    venue: str = 'The Sylvee',
    spotify_urls: Optional[dict] = None,
) -> dict:
    """Build a minimal TM event dict for _concerts_from_event tests."""
    spotify_urls = spotify_urls or {}
    attractions = []
    for name in artist_names:
        attr: dict = {'name': name}
        if name in spotify_urls:
            attr['externalLinks'] = {'spotify': [{'url': spotify_urls[name]}]}
        attractions.append(attr)
    return {
        'name': f'{artist_names[0]} at {venue}',
        'dates': {'start': {'localDate': local_date}},
        '_embedded': {
            'attractions': attractions,
            'venues': [{'name': venue}],
        },
    }


# ── score_artist_enjoyment ────────────────────────────────────────────────────

class TestScoreArtistEnjoyment:
    def test_familiarity_alone_is_returned_unchanged(self):
        assert score_artist_enjoyment(0.6) == pytest.approx(0.6)

    def test_signals_blend_by_declared_weights(self):
        expected = (FAMILIARITY_W * 0.2 + SIMILARITY_W * 0.5 + TAG_W * 0.8) / (FAMILIARITY_W + SIMILARITY_W + TAG_W)
        assert score_artist_enjoyment(0.2, 0.5, 0.8) == pytest.approx(expected)

    def test_missing_signal_drops_out_of_the_denominator(self):
        # No tags is "no data", not a zero tag match.
        assert score_artist_enjoyment(0.0, 0.5, None) == pytest.approx(
            SIMILARITY_W * 0.5 / (FAMILIARITY_W + SIMILARITY_W)
        )

    def test_full_signals_score_one_for_a_big_act(self):
        assert score_artist_enjoyment(1.0, 1.0, 1.0, listeners=1_000_000) == pytest.approx(1.0)

    def test_each_taste_signal_raises_the_score(self):
        base = score_artist_enjoyment(0.2, 0.2, 0.2)
        assert score_artist_enjoyment(0.8, 0.2, 0.2) > base
        assert score_artist_enjoyment(0.2, 0.8, 0.2) > base
        assert score_artist_enjoyment(0.2, 0.2, 0.8) > base

    def test_listeners_only_add_the_small_act_boost(self):
        assert score_artist_enjoyment(0.3, 0.3, 0.3, listeners=0) == pytest.approx(
            score_artist_enjoyment(0.3, 0.3, 0.3) + SMALL_ACT_BOOST
        )


class TestSmallActBoost:
    def test_full_boost_with_no_listeners(self):
        assert small_act_boost(0) == SMALL_ACT_BOOST

    def test_tapers_linearly(self):
        assert small_act_boost(SMALL_ACT_LISTENERS // 2) == pytest.approx(SMALL_ACT_BOOST / 2)

    def test_nothing_at_or_beyond_the_cutoff(self):
        assert small_act_boost(SMALL_ACT_LISTENERS) == 0.0
        assert small_act_boost(1_000_000) == 0.0

    def test_failed_lookup_earns_nothing(self):
        # A famous act whose request timed out must not pass for an unknown one.
        assert small_act_boost(None) == 0.0

    def test_boost_is_small_beside_a_real_taste_match(self):
        # It should reorder weak matches, not outrank strong ones.
        assert SMALL_ACT_BOOST < score_artist_enjoyment(0.0, 0.5, 0.5) / 4


# ── compute_artist_familiarity_scores ─────────────────────────────────────────

class TestComputeArtistFamiliarityScores:
    """Discovery's mode: an absolute ceiling of FAMILIAR_AT_N_PLAYS."""

    @staticmethod
    def _scores(candidates, top, plays):
        return compute_artist_familiarity_scores(candidates, top, plays, play_ceiling=FAMILIAR_AT_N_PLAYS)

    def test_all_zeros_when_no_data(self):
        assert self._scores(['a1', 'a2'], {}, {}) == {'a1': 0.0, 'a2': 0.0}

    def test_spotify_top_score_used_directly_when_log_is_empty(self):
        assert abs(self._scores(['a1'], {'a1': 0.8}, {})['a1'] - 0.8) < 1e-9

    def test_one_play_is_not_full_familiarity(self):
        # Regression: scaled against the candidate pool, the only candidate
        # with a play scored 1.0 — a single listen the discovery playlist
        # itself served was enough to dominate the next playlist.
        scores = self._scores(['a1', 'a2'], {}, {'a1': 1})
        assert abs(scores['a1'] - math.log(2) / math.log(FAMILIAR_AT_N_PLAYS + 1)) < 1e-9
        assert scores['a1'] < 0.25
        assert scores['a2'] == 0.0

    def test_score_ignores_how_much_other_candidates_were_played(self):
        few  = self._scores(['a1', 'a2'], {}, {'a1': 4, 'a2': 0})
        many = self._scores(['a1', 'a2'], {}, {'a1': 4, 'a2': 25})
        assert few['a1'] == many['a1']

    def test_more_plays_score_higher_until_the_ceiling(self):
        counts = [1, 5, 15, FAMILIAR_AT_N_PLAYS]
        scores = self._scores([f'a{n}' for n in counts], {}, {f'a{n}': n for n in counts})
        values = [scores[f'a{n}'] for n in counts]
        assert values == sorted(values)
        assert abs(values[-1] - 1.0) < 1e-9

    def test_both_signals_are_blended_not_maxed(self):
        scores = self._scores(['a1'], {'a1': 0.3}, {'a1': FAMILIAR_AT_N_PLAYS})
        assert 0.3 < scores['a1'] < 1.0

    def test_artists_not_in_top_scores_or_plays_score_zero(self):
        scores = self._scores(['a1', 'a2', 'a3'], {'a2': 0.5}, {})
        assert scores['a1'] == 0.0
        assert scores['a3'] == 0.0

    def test_output_keys_match_candidate_ids(self):
        candidates = ['x', 'y', 'z']
        assert set(self._scores(candidates, {}, {})) == set(candidates)


# ── select_discovery_artists ──────────────────────────────────────────────────

class TestSelectDiscoveryArtists:
    def test_cap_respected(self):
        artists = {f'a{i}': _artist(f'a{i}', 10) for i in range(15)}
        scores = {aid: 0.9 - i * 0.05 for i, aid in enumerate(artists)}
        assert len(select_discovery_artists(artists, scores, _TODAY, 10)) == 10

    def test_returns_the_allocation_weights(self):
        artists = {'a1': _artist('a1', 10), 'a2': _artist('a2', 30)}
        scores = {'a1': 0.5, 'a2': 0.8}
        assert select_discovery_artists(artists, scores, _TODAY, 10) == \
            compute_discovery_weights(artists, scores, _TODAY)

    def test_proximity_decides_between_equal_matches(self):
        artists = {'soon': _artist('soon', 3), 'later': _artist('later', 56)}
        selected = select_discovery_artists(artists, {'soon': 0.3, 'later': 0.3}, _TODAY, 1)
        assert list(selected) == ['soon']

    def test_a_good_match_this_week_beats_a_slightly_better_one_in_two_months(self):
        # Regression: selection on enjoyment alone spent slots on shows 56
        # days out that then drew about a minute each.
        artists = {'near': _artist('near', 4), 'far': _artist('far', 56)}
        selected = select_discovery_artists(artists, {'near': 0.12, 'far': 0.15}, _TODAY, 1)
        assert list(selected) == ['near']

    def test_no_floor_keeps_low_scores(self):
        artists = {'a1': _artist('a1', 5)}
        assert 'a1' in select_discovery_artists(artists, {'a1': 0.01}, _TODAY, 10)

    def test_artists_with_no_signal_are_left_out(self):
        artists = {'a1': _artist('a1', 5), 'a2': _artist('a2', 5)}
        assert list(select_discovery_artists(artists, {'a1': 0.2, 'a2': 0.0}, _TODAY, 10)) == ['a1']

    def test_empty_candidates_returns_empty(self):
        assert select_discovery_artists({}, {}, _TODAY, 10) == {}


# ── compute_discovery_weights ─────────────────────────────────────────────────

class TestComputeDiscoveryWeights:
    def test_higher_enjoyment_raises_weight(self):
        artists = {'a1': _artist('a1', 30), 'a2': _artist('a2', 30)}
        scores  = {'a1': 0.9, 'a2': 0.3}
        weights = compute_discovery_weights(artists, scores, _TODAY)
        assert weights['a1'] > weights['a2']

    def test_closer_concert_raises_weight(self):
        artists = {'near': _artist('near', 7), 'far': _artist('far', 60)}
        scores  = {'near': 0.8, 'far': 0.8}
        weights = compute_discovery_weights(artists, scores, _TODAY)
        assert weights['near'] > weights['far']

    def test_zero_enjoyment_produces_zero_weight(self):
        artists = {'a1': _artist('a1', 30)}
        weights = compute_discovery_weights(artists, {'a1': 0.0}, _TODAY)
        assert weights['a1'] == 0.0

    def test_enjoyment_exponent_applied(self):
        # Same proximity, different enjoyment — ratio follows enjoyment^ENJOYMENT_EXPONENT
        artists = {'strong': _artist('strong', 30), 'weak': _artist('weak', 30)}
        scores  = {'strong': 0.9, 'weak': 0.3}
        weights = compute_discovery_weights(artists, scores, _TODAY)
        expected_ratio = (0.9 ** ENJOYMENT_EXPONENT) / (0.3 ** ENJOYMENT_EXPONENT)
        actual_ratio   = weights['strong'] / weights['weak']
        assert abs(actual_ratio - expected_ratio) < 1e-9

    def test_empty_artists_returns_empty(self):
        assert compute_discovery_weights({}, {}, _TODAY) == {}


# ── Regression: every selected artist gets a slot ────────────────────────────

class TestEverySelectedArtistGetsSlot:
    """
    allocate_slots must return a non-zero budget for every artist passed to it,
    even those with very low weights. This ensures that the three artists
    previously excluded from the discovery playlist (because their proportional
    share fell below the old 210_000 ms floor) now always receive at least
    enough budget for select_tracks_for_artist to return at least one track.
    """

    def test_all_artists_receive_nonzero_budget(self):
        # 10 artists with weights spanning two orders of magnitude
        weights = {f'a{i}': 1.0 / (i + 1) for i in range(10)}
        slots = allocate_slots(weights, target_duration_ms=7_200_000)
        assert set(slots.keys()) == set(weights.keys())
        assert all(v > 0 for v in slots.values()), \
            f'Some artists got zero budget: {[(k,v) for k,v in slots.items() if v==0]}'

    def test_total_still_equals_target(self):
        weights = {f'a{i}': 1.0 / (i + 1) for i in range(10)}
        slots = allocate_slots(weights, target_duration_ms=7_200_000)
        assert sum(slots.values()) == 7_200_000

    def test_tiny_weight_artist_gets_at_least_one_track(self):
        """
        An artist with a very small weight gets a small budget, but
        select_tracks_for_artist rounds up to the first whole track.
        """
        from sources.models import Track
        from playlist_logic.scoring import select_tracks_for_artist

        weights = {'dominant': 999.0, 'tiny': 1.0}
        slots = allocate_slots(weights, target_duration_ms=7_200_000)

        tiny_budget = slots['tiny']
        assert tiny_budget > 0   # budget is positive

        tracks = [Track(
            id='t1', name='Song', release_date='2020-01-01',
            release_date_precision='day', duration_ms=210_000,
            album_id='alb', album_name='Album',
        )]
        selected = select_tracks_for_artist(tracks, tiny_budget, {}, {}, _TODAY)
        # Even with a tiny budget, greedy selection returns the first track
        assert len(selected) >= 1


# ── cache.get_artist_play_counts ──────────────────────────────────────────────

class TestGetArtistPlayCounts:
    @pytest.fixture
    def cache(self, tmp_path):
        return Cache(db_path=tmp_path / 'test.db')

    def test_empty_when_no_plays(self, cache):
        assert cache.get_artist_play_counts() == {}

    def test_aggregates_across_tracks_per_artist(self, cache):
        plays = [
            {'track_id': 't1', 'artist_id': 'a1', 'played_at': '2024-01-01T10:00:00Z'},
            {'track_id': 't2', 'artist_id': 'a1', 'played_at': '2024-01-02T10:00:00Z'},
            {'track_id': 't3', 'artist_id': 'a1', 'played_at': '2024-01-03T10:00:00Z'},
        ]
        cache.record_plays(plays)
        counts = cache.get_artist_play_counts()
        assert counts['a1'] == 3

    def test_returns_all_artists(self, cache):
        plays = [
            {'track_id': 't1', 'artist_id': 'a1', 'played_at': '2024-01-01T10:00:00Z'},
            {'track_id': 't2', 'artist_id': 'a2', 'played_at': '2024-01-01T11:00:00Z'},
            {'track_id': 't3', 'artist_id': 'a3', 'played_at': '2024-01-01T12:00:00Z'},
        ]
        cache.record_plays(plays)
        counts = cache.get_artist_play_counts()
        assert set(counts.keys()) == {'a1', 'a2', 'a3'}

    def test_counts_each_play_separately(self, cache):
        plays = [
            {'track_id': 't1', 'artist_id': 'a1', 'played_at': '2024-01-01T10:00:00Z'},
            {'track_id': 't1', 'artist_id': 'a1', 'played_at': '2024-01-02T10:00:00Z'},
            {'track_id': 't2', 'artist_id': 'a1', 'played_at': '2024-01-03T10:00:00Z'},
        ]
        cache.record_plays(plays)
        counts = cache.get_artist_play_counts()
        assert counts['a1'] == 3   # 2 plays of t1 + 1 of t2

    def test_different_artists_counted_independently(self, cache):
        plays = [
            {'track_id': 't1', 'artist_id': 'a1', 'played_at': '2024-01-01T10:00:00Z'},
            {'track_id': 't1', 'artist_id': 'a1', 'played_at': '2024-01-02T10:00:00Z'},
            {'track_id': 't2', 'artist_id': 'a2', 'played_at': '2024-01-01T11:00:00Z'},
        ]
        cache.record_plays(plays)
        counts = cache.get_artist_play_counts()
        assert counts['a1'] == 2
        assert counts['a2'] == 1


    def test_excluded_context_is_not_counted(self, cache):
        discovery = 'spotify:playlist:disc'
        cache.record_plays([
            {'track_id': 't1', 'artist_id': 'a1', 'played_at': '2024-01-01T10:00:00Z', 'context_uri': discovery},
            {'track_id': 't2', 'artist_id': 'a1', 'played_at': '2024-01-02T10:00:00Z', 'context_uri': 'spotify:album:x'},
            {'track_id': 't3', 'artist_id': 'a2', 'played_at': '2024-01-03T10:00:00Z', 'context_uri': discovery},
        ])
        assert cache.get_artist_play_counts(exclude_context=discovery) == {'a1': 1}
        assert cache.get_artist_play_counts() == {'a1': 2, 'a2': 1}

    def test_plays_without_context_are_still_counted_when_excluding(self, cache):
        # Rows from before context was recorded can't be attributed either way.
        cache.record_plays([{'track_id': 't1', 'artist_id': 'a1', 'played_at': '2024-01-01T10:00:00Z'}])
        assert cache.get_artist_play_counts(exclude_context='spotify:playlist:disc') == {'a1': 1}

    def test_delete_artist_plays_removes_only_those_artists(self, cache):
        cache.record_plays([
            {'track_id': 't1', 'artist_id': 'a1', 'played_at': '2024-01-01T10:00:00Z'},
            {'track_id': 't2', 'artist_id': 'a1', 'played_at': '2024-01-02T10:00:00Z'},
            {'track_id': 't3', 'artist_id': 'a2', 'played_at': '2024-01-03T10:00:00Z'},
        ])
        assert cache.delete_artist_plays(['a1']) == 2
        assert cache.get_artist_play_counts() == {'a2': 1}

    def test_migrates_a_play_history_table_without_context(self, tmp_path):
        import sqlite3
        db = tmp_path / 'old.db'
        conn = sqlite3.connect(db)
        conn.execute('CREATE TABLE play_history (track_id TEXT NOT NULL, artist_id TEXT NOT NULL, '
                     'played_at TEXT NOT NULL, PRIMARY KEY (track_id, played_at))')
        conn.execute("INSERT INTO play_history VALUES ('t1', 'a1', '2024-01-01T10:00:00Z')")
        conn.commit()
        conn.close()
        cache = Cache(db_path=db)
        cache.record_plays([{'track_id': 't2', 'artist_id': 'a1', 'played_at': '2024-01-02T10:00:00Z',
                             'context_uri': 'spotify:playlist:disc'}])
        assert cache.get_artist_play_counts(exclude_context='spotify:playlist:disc') == {'a1': 1}


# ── _concerts_from_event ──────────────────────────────────────────────────────

class TestConcertsFromEvent:
    def test_single_artist_event_returns_headliner(self):
        concerts = _concerts_from_event(_tm_event(['Good Kid']))
        assert len(concerts) == 1
        assert concerts[0].artist_name == 'Good Kid'
        assert concerts[0].is_opener is False

    def test_first_attraction_is_headliner(self):
        concerts = _concerts_from_event(_tm_event(['Headliner', 'Opener A', 'Opener B']))
        assert concerts[0].is_opener is False
        assert concerts[0].artist_name == 'Headliner'

    def test_subsequent_attractions_are_openers(self):
        concerts = _concerts_from_event(_tm_event(['Headliner', 'Opener A', 'Opener B']))
        assert concerts[1].is_opener is True
        assert concerts[2].is_opener is True

    def test_source_is_ticketmaster_discovery(self):
        concerts = _concerts_from_event(_tm_event(['Artist']))
        assert concerts[0].source == 'ticketmaster_discovery'

    def test_date_parsed_correctly(self):
        concerts = _concerts_from_event(_tm_event(['Artist'], local_date='2024-09-15'))
        assert concerts[0].event_date == date(2024, 9, 15)

    def test_venue_name_propagated(self):
        concerts = _concerts_from_event(_tm_event(['Artist'], venue='The Orpheum'))
        assert concerts[0].venue == 'The Orpheum'

    def test_missing_date_returns_empty(self):
        event = _tm_event(['Artist'])
        del event['dates']['start']['localDate']
        assert _concerts_from_event(event) == []

    def test_empty_attractions_returns_empty(self):
        event = _tm_event(['Artist'])
        event['_embedded']['attractions'] = []
        assert _concerts_from_event(event) == []

    def test_spotify_id_extracted_from_external_links(self):
        concerts = _concerts_from_event(_tm_event(
            ['Artist'],
            spotify_urls={'Artist': 'https://open.spotify.com/artist/abc123'},
        ))
        assert concerts[0].tm_spotify_id == 'abc123'

    def test_missing_spotify_link_gives_empty(self):
        concerts = _concerts_from_event(_tm_event(['Artist']))
        assert concerts[0].tm_spotify_id == ''

    def test_correct_concert_count_for_multi_artist_event(self):
        concerts = _concerts_from_event(_tm_event(['A', 'B', 'C']))
        assert len(concerts) == 3

    def test_blank_attraction_name_skipped(self):
        event = _tm_event(['Good Kid'])
        event['_embedded']['attractions'].append({'name': ''})
        concerts = _concerts_from_event(event)
        assert all(c.artist_name != '' for c in concerts)

    def test_festival_listed_first_leaves_lineup_as_openers(self):
        # Ticketmaster lists "Minnesota Country Club" ahead of its own lineup.
        # Skipping it must not promote the next act to headliner.
        event = _tm_event(['Minnesota Country Club', 'Megan Moroney', 'Dan + Shay'])
        event['_embedded']['attractions'][0]['classifications'] = [
            {'primary': True, 'type': {'name': 'Event Style'}, 'subType': {'name': 'Festival'}}
        ]
        concerts = _concerts_from_event(event)
        assert [c.artist_name for c in concerts] == ['Megan Moroney', 'Dan + Shay']
        assert all(c.is_opener for c in concerts)


# ── TicketmasterClient.get_local_events ───────────────────────────────────────

class TestGetLocalEvents:
    def _client(self, tmp_path):
        return TicketmasterClient(api_key='fake', cache=Cache(db_path=tmp_path / 'test.db'))

    def _response(self, artist_names=None, total_pages=1):
        artist_names = artist_names or ['Artist One', 'Artist Two']
        return {
            '_embedded': {
                'events': [_tm_event(artist_names, local_date='2024-07-15')]
            },
            'page': {'size': 1, 'totalElements': 1, 'totalPages': total_pages, 'number': 0},
        }

    def test_returns_concert_objects(self, tmp_path):
        client = self._client(tmp_path)
        mock_resp = MagicMock()
        mock_resp.json.return_value = self._response(['Artist One'])
        with patch('sources.ticketmaster.requests.get', return_value=mock_resp):
            concerts = client.get_local_events(window_days=60, city='Madison, WI')
        assert all(isinstance(c, Concert) for c in concerts)

    def test_passes_city_param_to_api(self, tmp_path):
        client = self._client(tmp_path)
        mock_resp = MagicMock()
        mock_resp.json.return_value = self._response()
        with patch('sources.ticketmaster.requests.get', return_value=mock_resp) as mock_get:
            client.get_local_events(window_days=30, city='Chicago, IL')
        call_kwargs = mock_get.call_args[1]['params']
        assert call_kwargs['city'] == 'Chicago, IL'
        assert 'latlong' not in call_kwargs

    def test_passes_latlong_param_to_api(self, tmp_path):
        client = self._client(tmp_path)
        mock_resp = MagicMock()
        mock_resp.json.return_value = self._response()
        with patch('sources.ticketmaster.requests.get', return_value=mock_resp) as mock_get:
            client.get_local_events(window_days=30, latlong='41.85,-87.65')
        call_kwargs = mock_get.call_args[1]['params']
        assert call_kwargs['latlong'] == '41.85,-87.65'
        assert 'city' not in call_kwargs

    def test_cache_hit_skips_http(self, tmp_path):
        client = self._client(tmp_path)
        mock_resp = MagicMock()
        mock_resp.json.return_value = self._response()
        with patch('sources.ticketmaster.requests.get', return_value=mock_resp):
            client.get_local_events(window_days=60, city='Madison, WI')
        # Second call should be served from cache
        with patch('sources.ticketmaster.requests.get') as mock_get2:
            client.get_local_events(window_days=60, city='Madison, WI')
            mock_get2.assert_not_called()

    def test_api_error_returns_empty(self, tmp_path):
        import requests as req
        client = self._client(tmp_path)
        with patch('sources.ticketmaster.requests.get',
                   side_effect=req.RequestException('timeout')):
            concerts = client.get_local_events(window_days=60, city='Madison, WI')
        assert concerts == []

    def test_empty_events_returns_empty(self, tmp_path):
        client = self._client(tmp_path)
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            '_embedded': {'events': []},
            'page': {'totalPages': 1},
        }
        with patch('sources.ticketmaster.requests.get', return_value=mock_resp):
            concerts = client.get_local_events(window_days=60, city='Madison, WI')
        assert concerts == []

    def test_raises_when_neither_latlong_nor_city(self, tmp_path):
        client = self._client(tmp_path)
        with pytest.raises(ValueError, match='latlong or city'):
            client.get_local_events(window_days=60)

    def test_radius_passed_to_api(self, tmp_path):
        client = self._client(tmp_path)
        mock_resp = MagicMock()
        mock_resp.json.return_value = self._response()
        with patch('sources.ticketmaster.requests.get', return_value=mock_resp) as mock_get:
            client.get_local_events(window_days=60, city='Madison', radius_miles=75)
        call_kwargs = mock_get.call_args[1]['params']
        assert call_kwargs['radius'] == '75'


# ── LastFmClient listeners / similar / tags ───────────────────────────────────

def _lastfm_client(stored=None):
    from sources.lastfm import LastFmClient
    cache = MagicMock()
    cache.get.return_value = stored
    return LastFmClient('fake-key', cache), cache


def _lastfm_response(payload):
    resp = MagicMock()
    resp.json.return_value = payload
    resp.raise_for_status.return_value = None
    return resp


_NOT_FOUND = {'error': 6, 'message': 'The artist you supplied could not be found', 'links': []}


class TestGetArtistListeners:
    def _response(self, listeners: int):
        return {'artist': {'stats': {'listeners': str(listeners), 'playcount': '999'}}}

    def test_returns_listener_count(self):
        client, _ = _lastfm_client()
        with patch('sources.lastfm.requests.get', return_value=_lastfm_response(self._response(500_000))):
            assert client.get_artist_listeners('Artist') == 500_000

    def test_returns_cached_result_without_api_call(self):
        client, _ = _lastfm_client(stored=250_000)
        with patch('sources.lastfm.requests.get') as mock_get:
            assert client.get_artist_listeners('Artist') == 250_000
            mock_get.assert_not_called()

    def test_unknown_artist_is_zero_listeners_and_cached(self):
        client, cache = _lastfm_client()
        with patch('sources.lastfm.requests.get', return_value=_lastfm_response(_NOT_FOUND)):
            assert client.get_artist_listeners('Artist') == 0
        assert cache.set.call_args[0][1] == 0

    def test_failure_is_none_and_not_cached(self):
        import requests as req
        client, cache = _lastfm_client()
        with patch('sources.lastfm.requests.get', side_effect=req.RequestException('timeout')):
            assert client.get_artist_listeners('Artist') is None
        cache.set.assert_not_called()

    def test_other_api_errors_are_failures(self):
        client, cache = _lastfm_client()
        with patch('sources.lastfm.requests.get',
                   return_value=_lastfm_response({'error': 29, 'message': 'Rate limit exceeded'})):
            assert client.get_artist_listeners('Artist') is None
        cache.set.assert_not_called()

    def test_legacy_sentinel_reads_as_zero(self):
        client, _ = _lastfm_client(stored=-1)
        with patch('sources.lastfm.requests.get') as mock_get:
            assert client.get_artist_listeners('Artist') == 0
            mock_get.assert_not_called()


class TestGetSimilarArtists:
    def _response(self, pairs):
        return {'similarartists': {'artist': [{'name': n, 'match': str(m)} for n, m in pairs]}}

    def test_returns_lowercased_name_weight_dict(self):
        client, _ = _lastfm_client()
        with patch('sources.lastfm.requests.get',
                   return_value=_lastfm_response(self._response([('Radiohead', 0.9), ('Portishead', 0.7)]))):
            result = client.get_similar_artists('Massive Attack')
        assert result == {'radiohead': pytest.approx(0.9), 'portishead': pytest.approx(0.7)}

    def test_requests_the_full_list(self):
        from sources.lastfm import MAX_SIMILAR
        client, _ = _lastfm_client()
        with patch('sources.lastfm.requests.get', return_value=_lastfm_response(self._response([]))) as mock_get:
            client.get_similar_artists('Artist')
        assert mock_get.call_args[1]['params']['limit'] == MAX_SIMILAR == 250

    def test_returns_cached_without_api_call(self):
        client, _ = _lastfm_client(stored={'bon iver': 0.85})
        with patch('sources.lastfm.requests.get') as mock_get:
            assert client.get_similar_artists('Artist') == {'bon iver': 0.85}
            mock_get.assert_not_called()

    def test_zero_weight_entries_excluded(self):
        client, _ = _lastfm_client()
        with patch('sources.lastfm.requests.get',
                   return_value=_lastfm_response(self._response([('Good', 0.8), ('Zero', 0.0)]))):
            assert 'zero' not in client.get_similar_artists('Artist')

    def test_failure_returns_empty_and_is_not_cached(self):
        import requests as req
        client, cache = _lastfm_client()
        with patch('sources.lastfm.requests.get', side_effect=req.RequestException('timeout')):
            assert client.get_similar_artists('Artist') == {}
        cache.set.assert_not_called()

    def test_unknown_artist_is_cached_as_empty(self):
        client, cache = _lastfm_client()
        with patch('sources.lastfm.requests.get', return_value=_lastfm_response(_NOT_FOUND)):
            assert client.get_similar_artists('Artist') == {}
        assert cache.set.call_args[0][1] == {}


class TestGetTopTags:
    def test_returns_lowercased_tag_counts(self):
        client, cache = _lastfm_client()
        payload = {'toptags': {'tag': [{'name': 'Dream Pop', 'count': 100}, {'name': 'shoegaze', 'count': 92},
                                       {'name': 'unused', 'count': 0}]}}
        with patch('sources.lastfm.requests.get', return_value=_lastfm_response(payload)):
            assert client.get_top_tags('Boyish') == {'dream pop': 100, 'shoegaze': 92}
        assert cache.set.call_args[0][0] == 'lastfm_tags:boyish'

    def test_failure_returns_empty_and_is_not_cached(self):
        import requests as req
        client, cache = _lastfm_client()
        with patch('sources.lastfm.requests.get', side_effect=req.RequestException('timeout')):
            assert client.get_top_tags('Artist') == {}
        cache.set.assert_not_called()


class TestRequestPacing:
    def test_back_to_back_requests_are_spaced(self):
        from sources.lastfm import REQUEST_DELAY
        client, _ = _lastfm_client()
        with patch('sources.lastfm.requests.get', return_value=_lastfm_response({'toptags': {'tag': []}})), \
             patch('sources.lastfm.time.sleep') as sleep:
            client.get_top_tags('A')
            client.get_top_tags('B')
        assert sleep.call_count == 1
        assert 0 < sleep.call_args[0][0] <= REQUEST_DELAY


# ── compute_artist_similarity_scores ─────────────────────────────────────────

def _fake_lastfm(similar=None, tags=None):
    lastfm = MagicMock()
    lastfm.get_similar_artists.side_effect = lambda name: (similar or {}).get(name, {})
    lastfm.get_top_tags.side_effect = lambda name: (tags or {}).get(name, {})
    return lastfm


class TestComputeArtistSimilarityScores:
    def test_naming_one_of_your_artists_counts(self):
        lastfm = _fake_lastfm({'Candidate': {'radiohead': 0.9}})
        raw = 0.9 * 1.0
        result = compute_artist_similarity_scores(['Candidate'], {'radiohead': 1.0}, lastfm)
        assert result['candidate'] == pytest.approx(raw / (raw + 1))

    def test_sharing_a_neighbour_with_your_artist_counts(self):
        # Two steps: Candidate -> Thom Yorke <- Radiohead.
        lastfm = _fake_lastfm({'radiohead': {'thom yorke': 0.8}, 'Candidate': {'thom yorke': 0.5}})
        raw = 0.5 * (0.8 * 1.0)
        result = compute_artist_similarity_scores(['Candidate'], {'radiohead': 1.0}, lastfm)
        assert result['candidate'] == pytest.approx(raw / (raw + 1))

    def test_strongest_route_to_a_neighbour_wins(self):
        lastfm = _fake_lastfm({
            'a': {'shared': 0.9}, 'b': {'shared': 0.2},
            'Candidate': {'shared': 1.0},
        })
        raw = 1.0 * (0.9 * 0.5)
        result = compute_artist_similarity_scores(['Candidate'], {'a': 0.5, 'b': 1.0}, lastfm)
        assert result['candidate'] == pytest.approx(raw / (raw + 1))

    def test_score_does_not_depend_on_other_candidates(self):
        # Regression: normalising across the pool turned the only weak match into 1.0.
        similar = {'Weak': {'radiohead': 0.2}, 'Strong': {'radiohead': 1.0}}
        alone = compute_artist_similarity_scores(['Weak'], {'radiohead': 1.0}, _fake_lastfm(similar))
        together = compute_artist_similarity_scores(['Weak', 'Strong'], {'radiohead': 1.0}, _fake_lastfm(similar))
        assert alone['weak'] == together['weak'] < 0.25

    def test_only_the_strongest_neighbours_count(self):
        from playlist_logic.discovery_weighting import CANDIDATE_NEIGHBOURS
        weak_tail = {f'other{i}': 0.01 for i in range(CANDIDATE_NEIGHBOURS)}
        lastfm = _fake_lastfm({'Candidate': {**weak_tail, 'radiohead': 0.005}})
        result = compute_artist_similarity_scores(['Candidate'], {'radiohead': 1.0}, lastfm)
        assert result['candidate'] == 0.0

    def test_no_similar_artists_is_no_data(self):
        result = compute_artist_similarity_scores(['Unknown'], {'radiohead': 1.0}, _fake_lastfm())
        assert result['unknown'] is None

    def test_unrelated_similar_artists_score_zero(self):
        lastfm = _fake_lastfm({'Candidate': {'someone else': 0.9}})
        assert compute_artist_similarity_scores(['Candidate'], {'radiohead': 1.0}, lastfm)['candidate'] == 0.0

    def test_result_keys_are_lowercased(self):
        lastfm = _fake_lastfm({'Massive Attack': {'radiohead': 0.9}})
        result = compute_artist_similarity_scores(['Massive Attack'], {'radiohead': 1.0}, lastfm)
        assert set(result) == {'massive attack'}

    def test_one_lookup_per_taste_artist_and_candidate(self):
        lastfm = _fake_lastfm()
        compute_artist_similarity_scores(['A', 'B', 'C'], {'x': 1.0, 'y': 0.5}, lastfm)
        assert lastfm.get_similar_artists.call_count == 5


# ── compute_tag_similarity_scores ────────────────────────────────────────────

class TestComputeTagSimilarityScores:
    def test_matching_tags_score_one(self):
        tags = {'yours': {'emo': 100, 'indie': 50}, 'Candidate': {'emo': 100, 'indie': 50}}
        result = compute_tag_similarity_scores(['Candidate'], {'yours': 1.0}, _fake_lastfm(tags=tags))
        assert result['candidate'] == pytest.approx(1.0)

    def test_disjoint_tags_score_zero(self):
        tags = {'yours': {'emo': 100}, 'Candidate': {'smooth jazz': 100}}
        assert compute_tag_similarity_scores(['Candidate'], {'yours': 1.0}, _fake_lastfm(tags=tags))['candidate'] == 0.0

    def test_heavier_taste_artists_shape_the_profile(self):
        tags = {'loved': {'emo': 100}, 'liked': {'country': 100},
                'Emo Band': {'emo': 100}, 'Country Band': {'country': 100}}
        result = compute_tag_similarity_scores(['Emo Band', 'Country Band'], {'loved': 1.0, 'liked': 0.3},
                                               _fake_lastfm(tags=tags))
        assert result['emo band'] > result['country band'] > 0

    def test_rarely_applied_tags_are_ignored(self):
        from playlist_logic.discovery_weighting import MIN_TAG_COUNT
        tags = {'yours': {'emo': 100}, 'Candidate': {'emo': MIN_TAG_COUNT - 1}}
        assert compute_tag_similarity_scores(['Candidate'], {'yours': 1.0}, _fake_lastfm(tags=tags))['candidate'] is None

    def test_no_tags_is_no_data(self):
        tags = {'yours': {'emo': 100}}
        assert compute_tag_similarity_scores(['Unknown'], {'yours': 1.0}, _fake_lastfm(tags=tags))['unknown'] is None


# ── _build_discovery_description ─────────────────────────────────────────────

class TestBuildDiscoveryDescription:
    """Tests for main._build_discovery_description."""

    def _concert(self, artist_name, venue='The Venue', days=10, is_opener=False):
        return Concert(
            event_name=artist_name,
            artist_name=artist_name,
            event_date=_TODAY + timedelta(days=days),
            venue=venue,
            is_opener=is_opener,
            source='ticketmaster_discovery',
        )

    def _artist(self, name, days=10):
        return Artist(
            spotify_id=name,
            name=name,
            concerts=[self._concert(name, days=days, is_opener=False)],
        )

    def _run(self, artists: dict, all_concerts: list) -> str:
        from main import _build_discovery_description
        return _build_discovery_description(artists, all_concerts)

    def test_single_headliner_no_openers(self):
        artists = {'id1': self._artist('Headliner')}
        concerts = [self._concert('Headliner')]
        result = self._run(artists, concerts)
        assert result == f'{(_TODAY + timedelta(days=10)).strftime("%m/%d")} Headliner at The Venue'

    def test_headliner_with_selected_opener(self):
        opener = self._concert('Opener', is_opener=True)
        headliner = self._concert('Headliner', is_opener=False)
        artists = {
            'h': Artist(spotify_id='h', name='Headliner', concerts=[headliner]),
            'o': Artist(spotify_id='o', name='Opener', concerts=[opener]),
        }
        result = self._run(artists, [headliner, opener])
        date_str = (_TODAY + timedelta(days=10)).strftime('%m/%d')
        assert result == f'{date_str} Headliner (Openers: Opener) at The Venue'

    def test_unselected_opener_not_listed(self):
        """An opener not in the artists dict should not appear in the description."""
        headliner = self._concert('Headliner', is_opener=False)
        unselected_opener = self._concert('Unknown Opener', is_opener=True)
        artists = {'h': Artist(spotify_id='h', name='Headliner', concerts=[headliner])}
        result = self._run(artists, [headliner, unselected_opener])
        assert 'Unknown Opener' not in result
        assert 'Openers' not in result

    def test_selected_opener_unselected_headliner(self):
        """If only the opener was selected, headliner still appears for context."""
        headliner = self._concert('Big Act', is_opener=False)
        opener = self._concert('Small Act', is_opener=True)
        artists = {'o': Artist(spotify_id='o', name='Small Act', concerts=[opener])}
        result = self._run(artists, [headliner, opener])
        assert 'Big Act' in result
        assert 'Small Act' in result

    def test_multiple_events_sorted_by_date(self):
        c1 = self._concert('Artist A', days=20)
        c2 = self._concert('Artist B', days=5)
        artists = {
            'a': Artist(spotify_id='a', name='Artist A', concerts=[c1]),
            'b': Artist(spotify_id='b', name='Artist B', concerts=[c2]),
        }
        result = self._run(artists, [c1, c2])
        assert result.index('Artist B') < result.index('Artist A')

    def test_event_with_no_selected_artists_excluded(self):
        selected = self._concert('Selected', venue='Venue A')
        irrelevant = self._concert('Irrelevant', venue='Venue B')
        artists = {'s': Artist(spotify_id='s', name='Selected', concerts=[selected])}
        result = self._run(artists, [selected, irrelevant])
        assert 'Irrelevant' not in result

    def test_truncates_at_300_chars(self):
        # Build enough events to exceed 300 chars
        concerts = []
        artists = {}
        for i in range(10):
            name = f'Artist With A Very Long Name Number {i}'
            c = self._concert(name, venue='A Very Long Venue Name Indeed', days=i + 1)
            concerts.append(c)
            artists[str(i)] = Artist(spotify_id=str(i), name=name, concerts=[c])
        result = self._run(artists, concerts)
        assert len(result) <= 300

    def test_empty_artists_returns_empty_string(self):
        result = self._run({}, [])
        assert result == ''

    def test_multiple_openers_joined_with_comma(self):
        headliner = self._concert('Headliner', is_opener=False)
        op1 = self._concert('Opener 1', is_opener=True)
        op2 = self._concert('Opener 2', is_opener=True)
        artists = {
            'h':  Artist(spotify_id='h',  name='Headliner', concerts=[headliner]),
            'o1': Artist(spotify_id='o1', name='Opener 1',  concerts=[op1]),
            'o2': Artist(spotify_id='o2', name='Opener 2',  concerts=[op2]),
        }
        result = self._run(artists, [headliner, op1, op2])
        assert 'Opener 1, Opener 2' in result or 'Opener 2, Opener 1' in result
