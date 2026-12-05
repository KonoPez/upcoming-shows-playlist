#!/usr/bin/env python3
"""
Concert Playlist — auto-update a Spotify playlist from your upcoming concerts.

Commands:
  --setup    First-time configuration and Spotify authentication.
  --update   Fetch concerts, score tracks, and update the playlist.
             This is what your weekly cron job should call.
  --status   Print upcoming concerts without modifying anything.
  --dry-run  Show the planned playlist (per-artist track lists) without
             actually writing to Spotify.
"""

import argparse
import datetime
import logging
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Callable, Optional

import requests
import spotipy

from config import config, APP_DIR
from cache import Cache
from artist_resolver import resolve_artist
from repair import pins
from sources.models import Artist, Concert, Track
from track_names import normalize_track_name
from sources.apple_calendar import AppleCalendarClient
from sources.google_calendar import GoogleCalendarClient
from spotify_client.client import SpotifyClient, deduplicate_tracks
from spotify_client.auth import get_spotify_client
from playlist_logic.weighting import (
    MIN_ARTIST_BUDGET_MS,
    allocate_slots,
    compute_artist_familiarity_scores,
    compute_artist_weights,
    reallocate_unfillable,
)
from playlist_logic.scoring import FAMILIAR_AT_N_PLAYS, select_tracks_for_artist
from playlist_logic.discovery_weighting import (
    compute_artist_similarity_scores,
    compute_tag_similarity_scores,
    score_artist_enjoyment,
    select_discovery_artists,
)
from sources.setlist import SetlistClient
from sources.lastfm import LastFmClient
from sources.ticketmaster import TicketmasterClient, enrich_with_openers

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)-8s  %(name)s: %(message)s',
    datefmt='%H:%M:%S',
)
logger = logging.getLogger(__name__)

ENV_FILE = Path('.env')


# ── Setup ────────────────────────────────────────────────────────────────────

def cmd_setup() -> None:
    print('\n=== Concert Playlist — Setup ===\n')

    def prompt(label: str, current: str = '', required: bool = True) -> str:
        suffix = '' if required else ' (optional — press Enter to skip)'
        hint = f' [{current}]' if current else ''
        val = input(f'{label}{hint}{suffix}: ').strip()
        return val if val else current

    # ── Spotify ───────────────────────────────────────────────────────────────
    print('Spotify')
    print('  Create an app at https://developer.spotify.com/dashboard')
    print('  Set Redirect URI to http://127.0.0.1:8080  (no client secret needed)\n')
    spotify_id = prompt('Spotify Client ID', config.spotify_client_id)

    # Try silently with cached token first; only open browser if needed
    print()
    sp_raw = None
    try:
        sp_raw = get_spotify_client(
            client_id=spotify_id,
            redirect_uri='http://127.0.0.1:8080',
            token_path=config.spotify_token_path,
            open_browser=False,
        )
        print('Spotify: already authenticated ✓')
    except RuntimeError:
        print('Spotify: opening browser for authentication...')
        print('After authorising, paste the full redirect URL back here.\n')
        try:
            sp_raw = get_spotify_client(
                client_id=spotify_id,
                redirect_uri='http://127.0.0.1:8080',
                token_path=config.spotify_token_path,
                open_browser=True,
            )
            print('Spotify: authenticated ✓')
        except Exception as e:
            print(f'Spotify authentication failed: {e}')
            print('Re-run --setup to try again.')
            return

    # ── Playlist ──────────────────────────────────────────────────────────────
    sp = SpotifyClient(sp_raw)
    playlist_id = config.playlist_id
    if playlist_id:
        try:
            pl = sp_raw.playlist(playlist_id, fields='id,name')
            print(f'Playlist: using existing "{pl["name"]}" ✓')
        except Exception:
            print('Playlist: existing playlist not accessible, creating a new one...')
            playlist_id = sp.get_or_create_playlist(config.playlist_name or 'Concert Prep')
    else:
        playlist_name = prompt('Playlist name', 'Concert Prep', required=False) or 'Concert Prep'
        playlist_id = sp.get_or_create_playlist(playlist_name)
        print(f'Playlist: created "{playlist_name}" ✓')

    # ── Apple Calendar ────────────────────────────────────────────────────────
    print('\nApple Calendar (optional)')
    print('  Requires an app-specific password — NOT your Apple ID password.')
    print('  Generate one: https://appleid.apple.com → App-Specific Passwords\n')
    apple_user = prompt('iCloud email', config.apple_username, required=False)
    apple_pass = config.apple_app_password
    if apple_user and not apple_pass:
        apple_pass = prompt('App-specific password', '', required=False)

    # ── Google Calendar ───────────────────────────────────────────────────────
    print('\nGoogle Calendar (optional)')
    print('  Google Calendar → Settings (gear) → [your calendar] → Integrate calendar')
    print('  → copy "Secret address in iCal format"\n')
    google_ics = prompt('Google Calendar ICS URL', config.google_calendar_ics_url, required=False)

    # ── Ticketmaster ──────────────────────────────────────────────────────────
    print('\nTicketmaster (optional)')
    print('  Finds opening acts not listed in your calendar events.')
    print('  Get a free key at https://developer.ticketmaster.com/\n')
    tm_key = prompt('Ticketmaster API key', config.ticketmaster_api_key, required=False)

    # ── Setlist.fm ────────────────────────────────────────────────────────────
    print('\nSetlist.fm (optional)')
    print('  Boosts tracks that artists regularly play live.')
    print('  Get a free key at https://www.setlist.fm/settings/apps\n')
    setlist_key = prompt('Setlist.fm API key', config.setlist_fm_api_key, required=False)

    # ── Last.fm ───────────────────────────────────────────────────────────────
    print('\nLast.fm (optional)')
    print('  Scores tracks by global play count popularity (dominant signal when set).')
    print('  Get a free key at https://www.last.fm/api/account/create\n')
    lastfm_key = prompt('Last.fm API key', config.lastfm_api_key, required=False)

    # ── Write .env ────────────────────────────────────────────────────────────
    env_lines = [
        '# Concert Playlist Configuration',
        '# Generated by: python main.py --setup',
        '',
        '# Spotify',
        f'SPOTIFY_CLIENT_ID={spotify_id}',
        'SPOTIFY_REDIRECT_URI=http://127.0.0.1:8080',
        '',
        '# Apple Calendar (optional)',
        f'APPLE_CALENDAR_USERNAME={apple_user}',
        f'APPLE_CALENDAR_APP_PASSWORD={apple_pass}',
        '',
        '# Google Calendar (optional)',
        f'GOOGLE_CALENDAR_ICS_URL={google_ics}',
        '',
        '# Ticketmaster (optional)',
        f'TICKETMASTER_API_KEY={tm_key}',
        '',
        '# Setlist.fm (optional)',
        f'SETLIST_FM_API_KEY={setlist_key}',
        '',
        '# Last.fm (optional)',
        f'LASTFM_API_KEY={lastfm_key}',
        '',
        '# Playlist',
        f'PLAYLIST_ID={playlist_id}',
        f'PLAYLIST_NAME={config.playlist_name or "Concert Prep"}',
    ]
    ENV_FILE.write_text('\n'.join(env_lines) + '\n')

    print(f'\nSetup complete. Configuration saved to {ENV_FILE}\n')
    print('Run the playlist update:')
    print('  python main.py --update\n')
    print('To install the daily cron job (runs at 9 AM):')
    print(f'  python {Path.cwd()}/setup_cron.py')


# ── Cache status ─────────────────────────────────────────────────────────────

# Categories accepted by `--clear-cache CATEGORY`, mapped to the kv_cache key
# prefixes they cover. Prefixes stop short of version tags (`artist_tracks:`,
# `artist_top_scores`) so superseded versions are swept along with the live one.
CACHE_CATEGORIES: dict[str, tuple[str, ...]] = {
    'setlist':      ('setlist:', 'setlist_history:'),
    'lastfm':       ('lastfm:', 'lastfm_listeners:', 'lastfm_similar:', 'lastfm_tags:'),
    'ticketmaster': ('tm_openers:', 'tm_local_events:'),
    'resolution':   ('artist_resolve:',),
    'names':        ('artist_name:',),
    'discography':  ('artist_tracks:',),
    'listening':    ('recently_played_raw', 'user_familiarity', 'artist_top_scores'),
    'geo-consent':  ('ip_geo_consent',),
}


def cmd_clear_cache(categories: list[str]) -> None:
    cache = Cache()
    if not categories:
        counts = cache.clear_all()
        print(f"Cache cleared ({counts['kv_cache']} entries removed). Play history preserved.")
        return
    for category in dict.fromkeys(categories):
        n = cache.clear_prefixes(list(CACHE_CATEGORIES[category]))
        print(f'Cleared {category} cache ({n} entries removed).')


def cmd_cache_status() -> None:
    s = Cache().get_summary()

    print('\n=== Cache Summary ===\n')

    last = s['last_run']
    if last:
        run_at = datetime.datetime.fromisoformat(last['run_at'])
        age = datetime.datetime.now(datetime.timezone.utc) - run_at
        hours, rem = divmod(int(age.total_seconds()), 3600)
        minutes = rem // 60
        age_str = f'{hours}h {minutes}m ago' if hours else f'{minutes}m ago'
        print(f'  Last run:     {run_at.strftime("%Y-%m-%d %H:%M UTC")}  ({age_str}, {last["trigger"]})')
    else:
        print('  Last run:     never')
    print(f'  Total runs:   {s["run_total"]}')

    print()
    print(f'  KV cache:     {s["kv_live"]} live entries, {s["kv_expired"]} expired')
    print(f'  Play history: {s["ph_plays"]} plays · {s["ph_tracks"]} tracks · {s["ph_artists"]} artists')
    print()


# ── Concert fetching ─────────────────────────────────────────────────────────

def fetch_all_concerts(
    window_days: int,
    cache: 'Optional[Cache]' = None,
) -> list[Concert]:
    today = date.today()
    end_date = today + timedelta(days=window_days)
    concerts: list[Concert] = []

    # Apple Calendar
    if config.apple_username and config.apple_app_password:
        logger.info('Fetching concerts from Apple Calendar…')
        apple = AppleCalendarClient(config.apple_username, config.apple_app_password)
        concerts.extend(apple.get_concerts(today, end_date))

    # Google Calendar
    if config.google_calendar_ics_url:
        logger.info('Fetching concerts from Google Calendar…')
        gcal = GoogleCalendarClient(config.google_calendar_ics_url)
        concerts.extend(gcal.get_concerts(today, end_date))

    # Manual concerts — clean up past entries on load
    if cache is not None:
        entries = cache.get_manual_concerts()
        expired_ids = []
        for entry in entries:
            event_date = date.fromisoformat(entry['event_date'])
            if event_date < today:
                expired_ids.append(entry['id'])
                continue
            if event_date <= end_date:
                concerts.append(Concert(
                    event_name=entry['event_name'] or entry['artist_name'],
                    artist_name=entry['artist_name'],
                    event_date=event_date,
                    venue=entry['venue'] or 'Manual entry',
                    source='manual',
                    is_opener=entry['is_opener'],
                ))
        if expired_ids:
            removed = cache.remove_manual_concerts(expired_ids)
            logger.info(f'Removed {removed} past manual concert(s)')

    return concerts


# ── Status ───────────────────────────────────────────────────────────────────

def cmd_status() -> None:
    try:
        config.validate_required()
    except ValueError as e:
        print(f'Configuration incomplete:\n{e}')
        return

    cache = Cache()
    today = date.today()
    concerts = fetch_all_concerts(config.concert_window_days, cache)

    if config.ticketmaster_api_key:
        tm = TicketmasterClient(config.ticketmaster_api_key, cache)
        concerts = enrich_with_openers(concerts, tm)

    if not concerts:
        print('No upcoming concerts found.')
        return

    by_date: dict[date, list[Concert]] = {}
    for c in concerts:
        by_date.setdefault(c.event_date, []).append(c)

    print(f'\nUpcoming concerts — next {config.concert_window_days} days\n')
    for concert_date in sorted(by_date):
        days = (concert_date - today).days
        print(f'  {concert_date}  ({days:>2}d away)')
        for c in by_date[concert_date]:
            print(f'    · {c.artist_name} @ {c.venue}  [{c.source}]')

    unique_artists = {c.artist_name for c in concerts}
    print(f'\n{len(concerts)} concerts · {len(unique_artists)} unique artists')


def _apply_canonical_names(artists: dict, sp: 'SpotifyClient', cache: 'Cache') -> None:
    """
    Replace each resolved artist's calendar-derived name with Spotify's own.

    setlist.fm and Last.fm index by canonical name, so a venue spelling like
    "Prince Daddy and the Hyena" (Spotify and setlist.fm both say "&") silently
    loses those signals.  Falls back to the calendar name if the lookup fails.
    """
    canonical = sp.get_artist_names(list(artists), cache)
    for artist_id, artist in artists.items():
        name = canonical.get(artist_id)
        if name and name != artist.name:
            logger.debug(f'Canonical name: "{artist.name}" → "{name}"')
            artist.name = name


def _fetch_track_pools(
    artists: dict,
    slots: dict[str, int],
    sp: 'SpotifyClient',
    cache: 'Cache',
    setlist_client: Optional[SetlistClient],
    lastfm_client: Optional[LastFmClient],
) -> dict[str, list[Track]]:
    """
    Fetch every slotted artist's deduplicated discography, storing their
    setlist.fm and Last.fm scores on the artist. An artist with nothing on
    Spotify gets an empty pool.
    """
    pools: dict[str, list[Track]] = {}
    for artist_id in sorted(slots, key=lambda aid: -slots[aid]):
        artist = artists[artist_id]
        logger.info(f'  {artist.name}: fetching discography…')

        tracks = sp.get_artist_tracks(artist_id, cache)
        if not tracks:
            logger.warning(f'  {artist.name}: no tracks found on Spotify')
            pools[artist_id] = []
            continue

        artist.setlist_scores = (
            setlist_client.get_setlist_scores(artist.name, pins.lookup_setlist_mbid(cache, artist_id))
            if setlist_client else {}
        )
        artist.lastfm_scores = lastfm_client.get_popularity_scores(artist.name) if lastfm_client else {}
        pools[artist_id] = deduplicate_tracks(tracks, artist.lastfm_scores)
    return pools


def _share_out_unfillable(
    artists: dict,
    weights: dict[str, float],
    slots: dict[str, int],
    pools: dict[str, list[Track]],
) -> dict[str, int]:
    """Give budget no discography can fill to the other artists, and log who gave it up."""
    capacity = {aid: sum(t.duration_ms for t in pools[aid]) for aid in slots}
    reallocated = reallocate_unfillable(weights, slots, capacity)
    for artist_id in sorted(slots, key=lambda aid: artists[aid].name):
        if reallocated[artist_id] < slots[artist_id]:
            logger.info(
                f'  {artists[artist_id].name}: discography fills '
                f'{reallocated[artist_id] // 60_000}m of {slots[artist_id] // 60_000}m budget, '
                f'rest shared out'
            )
    return reallocated


# ── Core playlist build ───────────────────────────────────────────────────────

def cmd_build(dry_run: bool = False, trigger: str = 'manual') -> None:
    config.validate_required()

    cache = Cache()
    cache.clear_expired()

    today = date.today()

    # 1. Fetch concerts from all configured calendar sources
    concerts = fetch_all_concerts(config.concert_window_days, cache)
    if not concerts:
        logger.warning('No concerts found. Make sure your calendar is configured and contains concert events.')
        return

    # 1b. Enrich single-artist events with Ticketmaster opener data
    if config.ticketmaster_api_key:
        logger.info('Checking Ticketmaster for opening acts…')
        tm = TicketmasterClient(config.ticketmaster_api_key, cache)
        concerts = enrich_with_openers(concerts, tm)

    # 2. Authenticate with Spotify
    sp_raw = get_spotify_client(
        client_id=config.spotify_client_id,
        redirect_uri=config.spotify_redirect_uri,
        token_path=config.spotify_token_path,
        open_browser=False,
    )
    sp = SpotifyClient(sp_raw)

    # 3. Accumulate play history (run every time so familiarity improves weekly)
    logger.info('Syncing play history…')
    plays = sp.get_recently_played_with_artists(cache)
    new_plays = cache.record_plays(plays)
    logger.info(f'Recorded {new_plays} new play events')

    # 4. Resolve each artist name → Spotify artist ID; deduplicate concerts
    logger.info('Resolving artists to Spotify profiles…')
    artists: dict[str, Artist] = {}
    seen: set[tuple[str, date]] = set()

    for concert in concerts:
        spotify_id = resolve_artist(
            concert.artist_name,
            sp_raw,
            cache,
            tm_spotify_id=concert.tm_spotify_id,
        )
        if not spotify_id:
            continue

        dedup = (spotify_id, concert.event_date)
        if dedup in seen:
            continue
        seen.add(dedup)

        if spotify_id not in artists:
            artists[spotify_id] = Artist(spotify_id=spotify_id, name=concert.artist_name)
        artists[spotify_id].concerts.append(concert)

    logger.info(f'Resolved {len(artists)} unique artists')
    if not artists:
        logger.warning('No artists could be resolved to Spotify profiles.')
        return

    _apply_canonical_names(artists, sp, cache)

    # 5. Artist-level familiarity — a weak downweight (see novelty_multiplier) so
    # prep time skews toward artists the user does not already know.
    top_scores  = sp.get_artist_top_scores(cache)
    play_counts = cache.get_artist_play_counts()
    artist_familiarity = compute_artist_familiarity_scores(
        list(artists),
        {aid: v.score for aid, v in top_scores.items()},
        play_counts,
        play_ceiling=max(play_counts.values(), default=0),
    )

    # 6. Compute weights and allocate duration budgets
    weights = compute_artist_weights(
        {a_id: a.concerts for a_id, a in artists.items()}, today, artist_familiarity
    )
    slots = allocate_slots(
        weights,
        target_duration_ms=config.playlist_target_duration_minutes * 60_000,
        min_budget_ms=MIN_ARTIST_BUDGET_MS,
    )

    # Artists whose share was too small to be worth a track are dropped here,
    # before any discography is fetched, so the selection stage only ever sees
    # budgets it can honour. Say so out loud — an artist silently missing from
    # the playlist looks like a resolution bug.
    for artist_id in sorted(weights.keys() - slots.keys(), key=lambda aid: artists[aid].name):
        logger.info(f'  {artists[artist_id].name}: dropped, share below the minimum budget')

    # 7. Get user familiarity from Spotify API
    logger.info('Fetching Spotify listening history…')
    spotify_familiarity = sp.get_user_familiarity(cache)

    # 8. Select tracks per artist
    setlist_client = SetlistClient(config.setlist_fm_api_key, cache) \
        if config.setlist_fm_api_key else None
    lastfm_client = LastFmClient(config.lastfm_api_key, cache) \
        if config.lastfm_api_key else None

    pools = _fetch_track_pools(artists, slots, sp, cache, setlist_client, lastfm_client)
    slots = _share_out_unfillable(artists, weights, slots, pools)

    for artist_id, duration_budget_ms in sorted(slots.items(), key=lambda x: -x[1]):
        artist = artists[artist_id]
        tracks = pools[artist_id]
        if not tracks:
            continue

        play_counts = cache.get_play_counts(artist_id)
        artist.selected_tracks = select_tracks_for_artist(
            tracks=tracks,
            duration_budget_ms=duration_budget_ms,
            spotify_familiarity=spotify_familiarity,
            play_counts=play_counts,
            today=today,
            setlist_scores=artist.setlist_scores,
            lastfm_scores=artist.lastfm_scores,
        )
        chosen_ms = sum(t.duration_ms for t in artist.selected_tracks)
        logger.info(
            f'  {artist.name}: {len(artist.selected_tracks)} tracks (~{chosen_ms // 60_000}m of {duration_budget_ms // 60_000}m budget, '
            f'{len(tracks)} in discography, '
            f'concert in {min(c.days_until(today) for c in artist.concerts)}d)'
        )

    # 9. Flatten to ordered track list (nearest concert first)
    def nearest(artist_id: str) -> int:
        return min(c.days_until(today) for c in artists[artist_id].concerts)

    all_tracks: list[Track] = []
    for artist_id in sorted(slots, key=nearest):
        all_tracks.extend(artists[artist_id].selected_tracks)

    track_uris = [f'spotify:track:{t.id}' for t in all_tracks]
    total = len(track_uris)
    total_ms = sum(t.duration_ms for t in all_tracks)
    total_min = total_ms // 60_000

    # 10. Dry run: print summary and exit
    if dry_run:
        artists_with_tracks = sum(1 for a in artists.values() if a.selected_tracks)
        print(f'\n=== DRY RUN — {total} tracks (~{total_min}m) from {artists_with_tracks} artists ===\n')
        for artist_id in sorted(slots, key=nearest):
            artist = artists[artist_id]
            if not artist.selected_tracks:
                continue
            days = nearest(artist_id)
            chosen_min = sum(t.duration_ms for t in artist.selected_tracks) // 60_000
            fam = artist_familiarity.get(artist_id, 0.0)
            print(f'{artist.name}  (fam={fam:.2f}, {len(artist.selected_tracks)} tracks, ~{chosen_min}m, concert in {days}d):')
            sl_scores = artist.setlist_scores
            lf_scores = artist.lastfm_scores
            for t in artist.selected_tracks:
                release = (t.release_date or '?')[:4]
                dur = t.duration_ms // 1000
                name_key = normalize_track_name(t.name)
                freq = sl_scores.get(name_key)
                pop  = lf_scores.get(name_key)
                sl_str = f'{freq:.0%}' if freq is not None else '—'
                lf_str = f'{pop:.0%}'  if pop  is not None else '—'
                print(f'  [sl:{sl_str:>4} lf:{lf_str:>4}] {t.name}  ({t.album_name}, {release}) [{dur//60}:{dur%60:02d}]')
            print()
        return

    # 11. Update Spotify playlist
    playlist_id = sp.get_or_create_playlist(config.playlist_name, config.playlist_id)
    sp.update_playlist_tracks(playlist_id, track_uris)

    cache.record_run(trigger, 'update')

    print(f'\nPlaylist updated: {total} tracks (~{total_min}m) from {sum(1 for a in artists.values() if a.selected_tracks)} artists')
    print(f'Open: https://open.spotify.com/playlist/{playlist_id}')


# ── Discovery — location resolution ──────────────────────────────────────────

def _try_ip_geolocation() -> 'tuple[str, str] | None':
    """
    Attempt to resolve the current location via IP geolocation.
    Returns (latlong, city_label) on success, None on any failure.
    """
    try:
        resp = requests.get('http://ip-api.com/json', timeout=5)
        resp.raise_for_status()
        data = resp.json()
        if data.get('status') == 'success':
            lat  = data['lat']
            lon  = data['lon']
            city = data.get('city', '')
            return f'{lat},{lon}', city
    except Exception as e:
        logger.warning(f'IP geolocation failed: {e}')
    return None


def resolve_discovery_location(cache: 'Cache') -> 'tuple[str | None, str | None]':
    """
    Determine the location to use for concert discovery.
    Returns (latlong, city) with exactly one non-None.

    Resolution order:
      0. Explicit config (DISCOVERY_LAT_LNG or DISCOVERY_LOCATION) always wins and
         is returned immediately with no prompting.
      1. Otherwise, on the first run, prompt for IP-geolocation consent and cache
         the answer permanently (reused on later runs; cleared by --clear-cache).
      2. If consented, IP lookup is attempted every run (location may change) → latlong.
      3. If IP is declined or fails, prompt for a city name;
      4. if the city prompt is skipped, prompt for lat,lng.

    Raises ValueError if none of the above yields a location.
    """
    IP_CONSENT_KEY = 'ip_geo_consent'
    # ~10 years — effectively permanent; cleared by --clear-cache
    IP_CONSENT_TTL = 10 * 365 * 24 * 3600

    # Explicit config always takes priority — no prompting needed
    if config.discovery_lat_lng:
        return config.discovery_lat_lng, None
    if config.discovery_location:
        return None, config.discovery_location

    # No config: try IP geolocation (with one-time consent prompt)
    consent = cache.get(IP_CONSENT_KEY)
    if consent is None:
        answer = input(
            '\nMay we use your IP address to automatically detect your location? [y/N]: '
        ).strip().lower()
        consent = 'yes' if answer in ('y', 'yes') else 'no'
        cache.set(IP_CONSENT_KEY, consent, IP_CONSENT_TTL)

    if consent == 'yes':
        result = _try_ip_geolocation()
        if result:
            latlong, city_label = result
            logger.info(f'Location detected via IP: {city_label} ({latlong})')
            return latlong, None
        print('IP geolocation failed — please enter your location manually.')

    # Interactive fallback: prompt for city, then lat/lng
    city = input(
        'Enter your city for concert discovery (e.g. "Chicago, IL"), '
        'or press Enter to enter coordinates: '
    ).strip()
    if city:
        print(f'Tip: add DISCOVERY_LOCATION={city!r} to your .env to skip this prompt.')
        return None, city

    latlong = input('Enter coordinates as "lat,lng" (e.g. "41.85,-87.65"): ').strip()
    if latlong:
        print(f'Tip: add DISCOVERY_LAT_LNG={latlong!r} to your .env to skip this prompt.')
        return latlong, None

    raise ValueError(
        'Could not determine location for concert discovery. '
        'Set DISCOVERY_LOCATION or DISCOVERY_LAT_LNG in .env.'
    )


# ── Discovery playlist build ──────────────────────────────────────────────────

_DESCRIPTION_MAX = 300


def _build_discovery_description(artists: dict, all_concerts: list) -> str:
    """
    Build a playlist description listing each event that contributed at least
    one artist to the playlist.

    Format per event:
        MM/DD Headliner (Openers: Opener1, Opener2) at Venue
        MM/DD Headliner at Venue   (when no selected openers)

    Headliner is taken from the full concert list regardless of selection so
    the event context is always clear.  Openers are only listed when they
    appear in the selected artists set.  Events are sorted by date.
    Events are joined with ' • ' and truncated to _DESCRIPTION_MAX chars.
    """
    from collections import defaultdict

    selected_names: set = {a.name for a in artists.values()}

    # Group the full TM list by (date, venue) to reconstruct bills.
    # headliners: one name per key; openers: set to naturally deduplicate.
    headliners: dict = {}
    openers: dict = defaultdict(set)
    for concert in all_concerts:
        key = (concert.event_date, concert.venue)
        if not concert.is_opener:
            headliners[key] = concert.artist_name
        elif concert.artist_name in selected_names:
            openers[key].add(concert.artist_name)

    lines = []
    for key in sorted(headliners):
        event_date, venue = key
        headliner = headliners[key]
        selected_openers = sorted(openers[key])

        if headliner not in selected_names and not selected_openers:
            continue  # no selected artist from this event

        date_str = event_date.strftime('%m/%d')
        if selected_openers:
            opener_str = ', '.join(selected_openers)
            lines.append(f'{date_str} {headliner} (Openers: {opener_str}) at {venue}')
        else:
            lines.append(f'{date_str} {headliner} at {venue}')

    description = ' • '.join(lines)
    if len(description) > _DESCRIPTION_MAX:
        description = description[:_DESCRIPTION_MAX - 1] + '…'
    return description


def cmd_list_concerts() -> None:
    entries = Cache().get_manual_concerts()
    if not entries:
        print('No manual concerts saved.')
        return
    today = date.today()
    print(f'\nManual concerts ({len(entries)}):')
    for e in entries:
        days = (date.fromisoformat(e['event_date']) - today).days
        venue_str = f' @ {e["venue"]}' if e['venue'] else ''
        role_str = ' (opener)' if e['is_opener'] else ''
        print(f'  [{e["id"]}] {e["artist_name"]}{role_str}{venue_str}  —  {e["event_date"]}  ({days}d away)')
    print()


def cmd_add_concert() -> None:
    print('\nAdd a manual concert\n')

    artist_name = input('Artist name: ').strip()
    if not artist_name:
        print('Artist name is required.')
        return

    while True:
        date_str = input('Date (YYYY-MM-DD): ').strip()
        try:
            event_date = date.fromisoformat(date_str)
        except ValueError:
            print('Invalid date — use YYYY-MM-DD format.')
            continue
        if event_date < date.today():
            print('That date has already passed.')
            continue
        break

    venue      = input('Venue (optional, press Enter to skip): ').strip()
    event_name = input('Event name (optional, press Enter to use artist name): ').strip()
    is_opener  = input('Opening act? [y/N]: ').strip().lower() in ('y', 'yes')
    if is_opener and not event_name:
        print('Tip: set the Event name to the headliner\'s so this act is grouped '
              'on the same bill (they\'ll share the show\'s weight).')

    concert_id = Cache().add_manual_concert(
        artist_name, date_str, venue, event_name, is_opener
    )
    venue_str  = f' @ {venue}' if venue else ''
    role_str   = ' (opener)' if is_opener else ''
    print(f'\nAdded: {artist_name}{venue_str} on {date_str}{role_str}  (ID: {concert_id})')


def cmd_remove_concert() -> None:
    cache   = Cache()
    entries = cache.get_manual_concerts()
    if not entries:
        print('No manual concerts saved.')
        return

    today = date.today()
    print('\nManual concerts:')
    for e in entries:
        days = (date.fromisoformat(e['event_date']) - today).days
        venue_str = f' @ {e["venue"]}' if e['venue'] else ''
        role_str = ' (opener)' if e['is_opener'] else ''
        print(f'  [{e["id"]}] {e["artist_name"]}{role_str}{venue_str}  —  {e["event_date"]}  ({days}d away)')

    choice = input('\nEnter ID to remove (or q to cancel): ').strip().lower()
    if not choice or choice == 'q':
        print('Cancelled.')
        return

    try:
        concert_id = int(choice)
    except ValueError:
        print('Invalid ID.')
        return

    entry = next((e for e in entries if e['id'] == concert_id), None)
    if not entry:
        print(f'No concert with ID {concert_id}.')
        return

    cache.remove_manual_concert(concert_id)
    venue_str = f' @ {entry["venue"]}' if entry['venue'] else ''
    print(f'Removed: {entry["artist_name"]}{venue_str} on {entry["event_date"]}')


def cmd_list_blocked() -> None:
    blocked = Cache().get_blocked_artists()
    if not blocked:
        print('No artists are currently blocked from discovery.')
        return
    print(f'\nBlocked from discovery ({len(blocked)}):')
    for name in sorted(blocked.values(), key=str.lower):
        print(f'  {name}')
    print()


def cmd_block_artist(name: str) -> None:
    cache = Cache()
    if not config.discovery_playlist_id:
        print('No discovery playlist configured yet. Run --discover first.')
        return

    sp_raw = get_spotify_client(
        client_id=config.spotify_client_id,
        redirect_uri=config.spotify_redirect_uri,
        token_path=config.spotify_token_path,
        open_browser=False,
    )
    sp = SpotifyClient(sp_raw)

    playlist_artists = sp.get_playlist_artists(config.discovery_playlist_id)
    if not playlist_artists:
        print('Discovery playlist is empty or could not be fetched.')
        return

    name_lower = name.lower()
    matches = [(aid, aname) for aid, aname in playlist_artists if name_lower in aname.lower()]

    if not matches:
        print(f'No artist matching "{name}" found in the current discovery playlist.')
        print('Artists in playlist:')
        for _, aname in playlist_artists:
            print(f'  {aname}')
        return

    if len(matches) > 1:
        print(f'Multiple artists match "{name}" — be more specific:')
        for _, aname in matches:
            print(f'  {aname}')
        return

    artist_id, artist_name = matches[0]
    confirm = input(f'Block "{artist_name}" from future discovery playlists? [y/N]: ').strip().lower()
    if confirm in ('y', 'yes'):
        cache.add_blocked_artist(artist_id, artist_name)
        print(f'"{artist_name}" will be excluded from future discovery runs.')
    else:
        print('Cancelled.')


def cmd_unblock_artist(name: str) -> None:
    cache = Cache()
    blocked = cache.get_blocked_artists()
    if not blocked:
        print('No artists are currently blocked.')
        return

    name_lower = name.lower()
    match = next(
        ((aid, aname) for aid, aname in blocked.items() if aname.lower() == name_lower),
        None,
    )

    if not match:
        print(f'"{name}" is not in the blocklist.')
        print('Blocked artists:')
        for aname in sorted(blocked.values(), key=str.lower):
            print(f'  {aname}')
        return

    artist_id, artist_name = match
    cache.remove_blocked_artist(artist_id)
    print(f'"{artist_name}" removed from blocklist.')


def cmd_discover(dry_run: bool = False, trigger: str = 'manual') -> None:
    config.validate_discovery()

    cache = Cache()
    cache.clear_expired()

    today = date.today()

    # 1. Resolve location
    latlong, city = resolve_discovery_location(cache)

    # 2. Fetch upcoming local concerts from Ticketmaster
    tm = TicketmasterClient(config.ticketmaster_api_key, cache)
    logger.info('Fetching local concerts from Ticketmaster…')
    concerts = tm.get_local_events(
        window_days=config.discovery_window_days,
        latlong=latlong,
        city=city,
        radius_miles=config.discovery_radius_miles,
    )

    if not concerts:
        print('No upcoming concerts found in your area. Try increasing discovery_radius_miles in config.py.')
        return

    logger.info(f'Found {len(concerts)} artist slots across local events')

    # 3. Collect calendar artist names to exclude (already have tickets)
    #     fetch_all_concerts returns empty if no calendar is configured.
    #     enrich_with_openers adds opening acts so they're excluded too —
    #     if you already have a ticket, you'll see the whole bill.
    logger.info('Fetching calendar events to identify already-booked artists…')
    cal_concerts = fetch_all_concerts(config.discovery_window_days, cache)
    if cal_concerts:
        cal_concerts = enrich_with_openers(cal_concerts, tm)
    seen_cal: set[str] = set()
    calendar_artist_names: list[str] = []
    for c in cal_concerts:
        if c.artist_name not in seen_cal:
            calendar_artist_names.append(c.artist_name)
            seen_cal.add(c.artist_name)
    if calendar_artist_names:
        logger.info(f'Found {len(calendar_artist_names)} calendar artist(s) to exclude')

    # 4. Authenticate with Spotify
    sp_raw = get_spotify_client(
        client_id=config.spotify_client_id,
        redirect_uri=config.spotify_redirect_uri,
        token_path=config.spotify_token_path,
        open_browser=False,
    )
    sp = SpotifyClient(sp_raw)

    # 5. Accumulate play history so familiarity scores improve over time
    logger.info('Syncing play history…')
    plays = sp.get_recently_played_with_artists(cache)
    new_plays = cache.record_plays(plays)
    logger.info(f'Recorded {new_plays} new play events')

    # 6. Resolve each artist name → Spotify artist ID; deduplicate
    logger.info('Resolving artists to Spotify profiles…')
    artists: dict[str, Artist] = {}
    seen: set[tuple[str, date]] = set()

    for concert in concerts:
        spotify_id = resolve_artist(
            concert.artist_name,
            sp_raw,
            cache,
            tm_spotify_id=concert.tm_spotify_id,
        )
        if not spotify_id:
            continue

        dedup = (spotify_id, concert.event_date)
        if dedup in seen:
            continue
        seen.add(dedup)

        if spotify_id not in artists:
            artists[spotify_id] = Artist(spotify_id=spotify_id, name=concert.artist_name)
        artists[spotify_id].concerts.append(concert)

    logger.info(f'Resolved {len(artists)} unique artists')
    if not artists:
        logger.warning('No artists could be resolved to Spotify profiles.')
        return

    # 7. Remove artists the user already has tickets to (calendar sources)
    if calendar_artist_names:
        calendar_ids = {
            cid for name in calendar_artist_names
            if (cid := resolve_artist(name, sp_raw, cache))
        }
        before = len(artists)
        artists = {aid: a for aid, a in artists.items() if aid not in calendar_ids}
        removed = before - len(artists)
        if removed:
            logger.info(f'Excluded {removed} already-booked artist(s) from discovery candidates')
        if not artists:
            print('All nearby artists are already in your concert calendar — nothing new to discover!')
            return

    # 8. Filter blocked artists
    blocked_ids = cache.get_blocked_artists()
    if blocked_ids:
        before = len(artists)
        artists = {aid: a for aid, a in artists.items() if aid not in blocked_ids}
        removed = before - len(artists)
        if removed:
            logger.info(f'Filtered {removed} blocked artist(s) from discovery candidates')
        if not artists:
            print('All nearby artists are either booked or blocked — nothing to discover!')
            return

    candidate_ids = list(artists.keys())

    # 9. Compute artist familiarity
    logger.info('Computing artist familiarity…')
    top_scores  = sp.get_artist_top_scores(cache)
    # Plays the discovery playlist served are exposure, not evidence of taste;
    # counting them let each playlist vote its own artists into the next one.
    play_counts = cache.get_artist_play_counts(
        exclude_context=f'spotify:playlist:{config.discovery_playlist_id}'
        if config.discovery_playlist_id else None
    )
    # extract {id: score} for familiarity; {name_lower: score} for similarity taste profile
    top_score_values = {aid: v.score for aid, v in top_scores.items()}
    familiarity = compute_artist_familiarity_scores(
        candidate_ids, top_score_values, play_counts, play_ceiling=FAMILIAR_AT_N_PLAYS
    )

    # 10. Last.fm taste signals and listener counts (skipped without LASTFM_API_KEY)
    similarity: dict[str, Optional[float]] = {}
    tag_similarity: dict[str, Optional[float]] = {}
    listeners: dict[str, Optional[int]] = {}
    if config.lastfm_api_key:
        lastfm_client = LastFmClient(config.lastfm_api_key, cache)
        taste_profile = {v.name.lower(): v.score for v in top_scores.values()}
        candidate_names = [artists[aid].name for aid in candidate_ids]

        logger.info('Fetching Last.fm similarity…')
        sim_by_name = compute_artist_similarity_scores(candidate_names, taste_profile, lastfm_client)
        logger.info('Fetching Last.fm tags…')
        tags_by_name = compute_tag_similarity_scores(candidate_names, taste_profile, lastfm_client)
        logger.info('Fetching Last.fm listener counts…')
        for aid in candidate_ids:
            name = artists[aid].name
            similarity[aid] = sim_by_name.get(name.lower())
            tag_similarity[aid] = tags_by_name.get(name.lower())
            listeners[aid] = lastfm_client.get_artist_listeners(name)

    # 11. Score, then select by enjoyment × proximity
    enjoyment_scores = {
        aid: score_artist_enjoyment(
            familiarity.get(aid, 0.0), similarity.get(aid), tag_similarity.get(aid), listeners.get(aid)
        )
        for aid in candidate_ids
    }
    weights = select_discovery_artists(
        artists, enjoyment_scores, today, config.discovery_max_artists
    )

    if not weights:
        print('No nearby artists had any signal to score them by.')
        return

    artists = {aid: artists[aid] for aid in weights}

    # Canonicalise only the survivors — one API call each, and the candidate
    # pool upstream can run to several hundred artists.
    _apply_canonical_names(artists, sp, cache)

    # 12. Allocate duration budgets by the same weights
    slots   = allocate_slots(
        weights,
        target_duration_ms=config.discovery_target_duration_minutes * 60_000,
    )

    # 13. Get track-level familiarity for scoring
    logger.info('Fetching Spotify listening history…')
    spotify_familiarity = sp.get_user_familiarity(cache)

    # 14. Select tracks per artist (identical pipeline to prep playlist)
    setlist_client = SetlistClient(config.setlist_fm_api_key, cache) \
        if config.setlist_fm_api_key else None
    lastfm_track_client = LastFmClient(config.lastfm_api_key, cache) \
        if config.lastfm_api_key else None

    pools = _fetch_track_pools(artists, slots, sp, cache, setlist_client, lastfm_track_client)
    slots = _share_out_unfillable(artists, weights, slots, pools)

    for artist_id, duration_budget_ms in sorted(slots.items(), key=lambda x: -x[1]):
        artist = artists[artist_id]
        tracks = pools[artist_id]
        if not tracks:
            continue

        play_counts_artist = cache.get_play_counts(artist_id)
        artist.selected_tracks = select_tracks_for_artist(
            tracks=tracks,
            duration_budget_ms=duration_budget_ms,
            spotify_familiarity=spotify_familiarity,
            play_counts=play_counts_artist,
            today=today,
            setlist_scores=artist.setlist_scores,
            lastfm_scores=artist.lastfm_scores,
        )
        chosen_ms = sum(t.duration_ms for t in artist.selected_tracks)
        nearest   = min(c.days_until(today) for c in artist.concerts)
        logger.info(
            f'  {artist.name}: {len(artist.selected_tracks)} tracks '
            f'(~{chosen_ms // 60_000}m, enjoyment={enjoyment_scores[artist_id]:.2f}, '
            f'concert in {nearest}d)'
        )

    # 15. Flatten to ordered track list (highest-enjoyment artist first)
    all_tracks: list[Track] = []
    for artist_id in sorted(slots, key=lambda aid: -enjoyment_scores.get(aid, 0.0)):
        all_tracks.extend(artists[artist_id].selected_tracks)

    track_uris = [f'spotify:track:{t.id}' for t in all_tracks]
    total      = len(track_uris)
    total_min  = sum(t.duration_ms for t in all_tracks) // 60_000

    # 16. Dry run: print summary and exit
    if dry_run:
        artists_with_tracks = sum(1 for a in artists.values() if a.selected_tracks)
        print(f'\n=== DISCOVERY DRY RUN — {total} tracks (~{total_min}m) from {artists_with_tracks} artists ===\n')
        for artist_id in sorted(slots, key=lambda aid: -enjoyment_scores.get(aid, 0.0)):
            artist = artists[artist_id]
            if not artist.selected_tracks:
                continue
            nearest   = min(c.days_until(today) for c in artist.concerts)
            score     = enjoyment_scores[artist_id]
            chosen_min = sum(t.duration_ms for t in artist.selected_tracks) // 60_000
            venues    = ', '.join({c.venue for c in artist.concerts})
            signals = '  '.join(
                f'{label}={value:.2f}' if value is not None else f'{label}=—'
                for label, value in (('fam', familiarity.get(artist_id)), ('sim', similarity.get(artist_id)),
                                     ('tags', tag_similarity.get(artist_id)))
            )
            heard_by = listeners.get(artist_id)
            heard_by = f'{heard_by:,} listeners' if heard_by is not None else 'listeners —'
            print(f'{artist.name}  (enjoyment={score:.3f}: {signals}  {heard_by}; '
                  f'{len(artist.selected_tracks)} tracks, ~{chosen_min}m, concert in {nearest}d @ {venues}):')
            sl_scores = artist.setlist_scores
            lf_scores = artist.lastfm_scores
            for t in artist.selected_tracks:
                release = (t.release_date or '?')[:4]
                dur     = t.duration_ms // 1000
                name_key = normalize_track_name(t.name)
                freq = sl_scores.get(name_key)
                pop  = lf_scores.get(name_key)
                sl_str = f'{freq:.0%}' if freq is not None else '—'
                lf_str = f'{pop:.0%}'  if pop  is not None else '—'
                print(f'  [sl:{sl_str:>4} lf:{lf_str:>4}] {t.name}  ({t.album_name}, {release}) [{dur//60}:{dur%60:02d}]')
            print()
        return

    # 17. Update Spotify discovery playlist
    playlist_id = sp.get_or_create_playlist(
        config.discovery_playlist_name,
        config.discovery_playlist_id,
    )

    # Persist playlist ID to .env if newly created
    if not config.discovery_playlist_id:
        _write_env_value('DISCOVERY_PLAYLIST_ID', playlist_id)
        config.discovery_playlist_id = playlist_id

    description = _build_discovery_description(artists, concerts)
    sp.update_playlist_description(playlist_id, description)
    sp.update_playlist_tracks(playlist_id, track_uris)
    cache.record_run(trigger, 'discover')

    print(f'\nDiscovery playlist updated: {total} tracks (~{total_min}m) from {sum(1 for a in artists.values() if a.selected_tracks)} artists')
    print(f'Open: https://open.spotify.com/playlist/{playlist_id}')


def _write_env_value(key: str, value: str) -> None:
    """Append or update a key in the .env file."""
    env_path = ENV_FILE
    if not env_path.exists():
        env_path.write_text(f'{key}={value}\n')
        return
    lines = env_path.read_text().splitlines()
    updated = False
    for i, line in enumerate(lines):
        if line.startswith(f'{key}=') or line.startswith(f'{key} ='):
            lines[i] = f'{key}={value}'
            updated = True
            break
    if not updated:
        lines.append(f'{key}={value}')
    env_path.write_text('\n'.join(lines) + '\n')


# ── CLI entrypoint ────────────────────────────────────────────────────────────

# ── Scheduled runs ───────────────────────────────────────────────────────────

# A scheduled run often starts the moment the Mac wakes, before the network is
# really back, or in a dark wake where it drops out mid-run. Waiting it out
# costs nothing — nobody is watching — so transient failures are retried on
# this schedule before the run is given up for the day.
SCHEDULED_RETRY_DELAYS_S = (5 * 60, 15 * 60, 30 * 60)

# launchd fires on the hour, and a run is logged a minute or two after it
# starts, so a job meant to run every N hours sees "N hours less a minute"
# at the matching tick. Without some slack it would wait a whole extra tick.
SKIP_WINDOW_GRACE = timedelta(minutes=15)


def _is_transient(e: BaseException) -> bool:
    """
    True for failures that a later attempt could plausibly avoid.

    Every transport error the run can hit derives from OSError — requests',
    niquests' (caldav's HTTP client), and the socket-level ones underneath —
    including the QUIC "Idle timeout" urllib3-future raises as a ProtocolError,
    which requests rewraps as its ConnectionError. Spotify's own errors are
    transient only when it is rate limiting or failing. Anything else is a bug
    or bad data, and retrying would just repeat it.
    """
    if isinstance(e, spotipy.SpotifyException):
        return e.http_status == 429 or (e.http_status or 0) >= 500
    return isinstance(e, OSError)


def _run_with_retries(run: Callable[[], None], delays: tuple[int, ...]) -> None:
    """Call `run`, retrying transient failures after each delay in turn."""
    for delay in (*delays, None):
        try:
            run()
            return
        except Exception as e:
            if delay is None or not _is_transient(e):
                raise
            logger.warning(f'Run failed ({type(e).__name__}: {e}) — retrying in {delay // 60}m')
            time.sleep(delay)


def _ran_within(cache: Cache, command: str, hours: float) -> bool:
    """True if `command` last completed less than `hours` ago (less SKIP_WINDOW_GRACE)."""
    last = cache.get_last_run(command)
    if last is None:
        return False
    age = datetime.datetime.now(datetime.timezone.utc) - datetime.datetime.fromisoformat(last['run_at'])
    return age < timedelta(hours=hours) - SKIP_WINDOW_GRACE


def _run_playlist_update(command: str, run: Callable[[], None], args: argparse.Namespace) -> None:
    """Shared entry for --update and --discover: interval gate, retries, error exit."""
    if args.skip_if_ran_within is not None and _ran_within(Cache(), command, args.skip_if_ran_within):
        logger.info(f'Skipping --{command}: last run finished under {args.skip_if_ran_within:g}h ago')
        return
    try:
        _run_with_retries(run, SCHEDULED_RETRY_DELAYS_S if args.cron else ())
    except (ValueError, RuntimeError) as e:
        print(f'Error: {e}', file=sys.stderr)
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Concert Playlist — auto-update a Spotify playlist from upcoming concerts'
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--setup',       action='store_true', help='First-time setup wizard')
    group.add_argument('--update',      action='store_true', help='Update the playlist (cron)')
    group.add_argument('--status',      action='store_true', help='Show upcoming concerts')
    group.add_argument('--dry-run',     action='store_true', help='Preview without modifying')
    group.add_argument('--clear-cache', nargs='*', choices=list(CACHE_CATEGORIES), metavar='CATEGORY',
                       help='Clear cached data — all of it, or only the named categories: '
                            + ', '.join(CACHE_CATEGORIES))
    group.add_argument('--cache-status',       action='store_true', help='Show cache stats and last run info')
    group.add_argument('--discover',           action='store_true', help='Build discovery playlist from local concerts')
    group.add_argument('--discover-dry-run',   action='store_true', help='Preview discovery playlist without writing to Spotify')
    group.add_argument('--block-artist',   metavar='NAME', help='Block an artist from future discovery runs')
    group.add_argument('--unblock-artist', metavar='NAME', help='Remove an artist from the discovery blocklist')
    group.add_argument('--list-blocked',   action='store_true', help='List artists blocked from discovery')
    group.add_argument('--add-concert',    action='store_true', help='Add a manual concert')
    group.add_argument('--remove-concert', action='store_true', help='Remove a manual concert')
    group.add_argument('--list-concerts',  action='store_true', help='List manually added concerts')
    parser.add_argument('--verbose', '-v', action='store_true', help='Debug logging')
    parser.add_argument('--cron', action='store_true',
                        help='Scheduled run: tagged as cron in the run log, transient failures retried')
    parser.add_argument('--skip-if-ran-within', type=float, metavar='HOURS',
                        help='With --update/--discover: do nothing if that playlist was last updated '
                             'less than HOURS ago (lets a frequent scheduler tick run a job less often)')

    args = parser.parse_args()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    if args.setup:
        cmd_setup()
    elif args.cache_status:
        cmd_cache_status()
    elif args.clear_cache is not None:
        cmd_clear_cache(args.clear_cache)
    elif args.update:
        trigger = 'cron' if args.cron else 'manual'
        _run_playlist_update('update', lambda: cmd_build(dry_run=False, trigger=trigger), args)
    elif args.dry_run:
        try:
            cmd_build(dry_run=True)
        except (ValueError, RuntimeError) as e:
            print(f'Error: {e}', file=sys.stderr)
            sys.exit(1)
    elif args.status:
        cmd_status()
    elif args.discover:
        trigger = 'cron' if args.cron else 'manual'
        _run_playlist_update('discover', lambda: cmd_discover(dry_run=False, trigger=trigger), args)
    elif args.discover_dry_run:
        try:
            cmd_discover(dry_run=True)
        except (ValueError, RuntimeError) as e:
            print(f'Error: {e}', file=sys.stderr)
            sys.exit(1)
    elif args.block_artist:
        cmd_block_artist(args.block_artist)
    elif args.unblock_artist:
        cmd_unblock_artist(args.unblock_artist)
    elif args.list_blocked:
        cmd_list_blocked()
    elif args.add_concert:
        cmd_add_concert()
    elif args.remove_concert:
        cmd_remove_concert()
    elif args.list_concerts:
        cmd_list_concerts()


if __name__ == '__main__':
    main()
