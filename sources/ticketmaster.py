"""
Ticketmaster Discovery API integration for concert lineup enrichment.

When a calendar event contains only one artist, this module queries
Ticketmaster to find supporting acts on the same bill.

Requires a free API key from https://developer.ticketmaster.com/
Set TICKETMASTER_API_KEY in .env to enable.
"""

import logging
import re
from collections import defaultdict
from datetime import date, timedelta
from typing import NamedTuple, Optional

import requests

from cache import Cache
from sources.models import Concert

logger = logging.getLogger(__name__)

BASE_URL = 'https://app.ticketmaster.com/discovery/v2'
LINEUP_TTL = 7 * 24 * 3600        # 7 days — lineups rarely change once announced
LOCAL_EVENTS_TTL = 6 * 3600       # 6 hours — new shows get announced frequently
LOCAL_EVENTS_PAGE_SIZE = 100
LOCAL_EVENTS_MAX_PAGES = 5
CALENDAR_SOURCES = {'apple_calendar', 'google_calendar'}

# Event match scoring. A candidate must reach MIN_MATCH_SCORE to be accepted.
ATTRACTION_MATCH_SCORE = 10   # the headliner is billed on the event — decisive on its own
EVENT_NAME_MATCH_SCORE = 7    # festival-style: the title names the bill, not an artist
VENUE_MATCH_BONUS = 5
MIN_MATCH_SCORE = 10

# Attraction subTypes Ticketmaster gives to things billed alongside the acts —
# a festival series, a party night, a charity — rather than to performers.
# Across ~900 events near Madison, Chicago and Minneapolis (2026-11-29) every
# attraction carrying one was a non-performer. Coarser labels can't be used:
# `type` "Event Style" also covers Harry Styles, and "Undefined" is the most
# common label on real artists.
NON_PERFORMER_SUBTYPES = {'Festival', 'Party/Gala', 'Charity/Benefit', 'Competition'}


class Lineup(NamedTuple):
    openers: list[Concert]
    # The event was matched by its name, not by billing the headliner: the
    # calendar title names the event, and is not itself an act.
    names_event: bool = False


# ── Pure helpers ──────────────────────────────────────────────────────────────

def _normalize_venue(venue: str) -> str:
    """Lowercase, alphanumeric only, for fuzzy venue comparison."""
    return re.sub(r'[^a-z0-9]', '', venue.lower())


def _venue_matches(cal_venue: str, tm_venue: str) -> bool:
    """True when the two venue strings likely refer to the same place."""
    a = _normalize_venue(cal_venue)
    b = _normalize_venue(tm_venue)
    # Empty or the calendar fallback sentinel both mean "no location data"
    if not a or not b or a == 'unknownvenue':
        return True   # can't disprove — give benefit of the doubt
    return a in b or b in a


def _names_overlap(a: str, b: str) -> bool:
    """True when either name contains the other, ignoring case and padding."""
    a, b = a.lower().strip(), b.lower().strip()
    if not a or not b:
        return False   # an unnamed attraction matches nothing, not everything
    return a in b or b in a


def _is_performer(attraction: dict) -> bool:
    """False for attractions Ticketmaster classifies as an event rather than an act."""
    classification = (attraction.get('classifications') or [{}])[0]
    return classification.get('subType', {}).get('name') not in NON_PERFORMER_SUBTYPES


def _bills_headliner(event: dict, headliner: str) -> bool:
    """True when the headliner is among the event's attractions."""
    attractions = event.get('_embedded', {}).get('attractions', [])
    return any(_names_overlap(headliner, a.get('name', '')) for a in attractions)


def _extract_spotify_id(url: str) -> str:
    """Extract a Spotify artist ID from a URL or URI string."""
    m = re.search(r'spotify(?:\.com/artist/|:artist:)([A-Za-z0-9]+)', url)
    return m.group(1) if m else ""


# ── Concert serialization (for KV cache) ─────────────────────────────────────

def _concert_to_dict(c: Concert) -> dict:
    return {
        'event_name':    c.event_name,
        'artist_name':   c.artist_name,
        'event_date':    c.event_date.isoformat(),
        'venue':         c.venue,
        'source':        c.source,
        'tm_spotify_id': c.tm_spotify_id,
        'is_opener':     c.is_opener,
    }


def _concert_from_dict(d: dict) -> Concert:
    return Concert(
        event_name=d['event_name'],
        artist_name=d['artist_name'],
        event_date=date.fromisoformat(d['event_date']),
        venue=d['venue'],
        source=d['source'],
        # `or ''` rather than a .get default: entries cached before the field
        # became a bare str hold an explicit null, which .get would pass through.
        tm_spotify_id=d.get('tm_spotify_id') or '',
        is_opener=d.get('is_opener', False),
    )


def _concerts_from_event(event: dict) -> list[Concert]:
    """
    Convert a raw Ticketmaster event object into one Concert per attraction.
    The first attraction is treated as the headliner (is_opener=False). A
    non-performer is skipped but keeps its position, so a festival listed first
    leaves its whole lineup as openers.
    An event with no usable date is dropped: `localDate` missing entirely gives
    None (a TypeError), a malformed one a ValueError, and neither can be placed
    on the calendar.
    """
    local_date = event.get('dates', {}).get('start', {}).get('localDate')
    try:
        event_date = date.fromisoformat(local_date)
    except (TypeError, ValueError):
        return []

    event_name   = event.get('name', '')
    embedded     = event.get('_embedded', {})
    attractions  = embedded.get('attractions', [])
    venues       = embedded.get('venues', [])
    venue_name   = venues[0].get('name', 'Unknown Venue') if venues else 'Unknown Venue'

    concerts: list[Concert] = []
    for i, attr in enumerate(attractions):
        name = attr.get('name', '').strip()
        if not name or not _is_performer(attr):
            continue

        spotify_id: str = ''
        for link in attr.get('externalLinks', {}).get('spotify', []):
            spotify_id = _extract_spotify_id(link.get('url', ''))
            if spotify_id:
                break

        concerts.append(Concert(
            event_name=event_name,
            artist_name=name,
            event_date=event_date,
            venue=venue_name,
            source='ticketmaster_discovery',
            tm_spotify_id=spotify_id,
            is_opener=(i > 0),
        ))

    return concerts


# ── Client ────────────────────────────────────────────────────────────────────

class TicketmasterClient:
    def __init__(self, api_key: str, cache: Cache):
        self.api_key = api_key
        self.cache = cache

    # ── Local event discovery ─────────────────────────────────────────────────

    def get_local_events(
        self,
        window_days: int,
        latlong: Optional[str] = None,
        city: Optional[str] = None,
        radius_miles: int = 50,
    ) -> list[Concert]:
        """
        Return Concert objects for all music events within radius_miles of the
        given location over the next window_days.

        Either latlong ("lat,lng") or city (city name string) must be
        provided. Results are cached for LOCAL_EVENTS_TTL.
        """
        if not latlong and not city:
            raise ValueError('Either latlong or city must be provided.')

        today = date.today()
        end_date = today + timedelta(days=window_days)
        location_key = latlong or city
        cache_key = (
            f'tm_local_events:{location_key}:{radius_miles}'
            f':{today.isoformat()}:{end_date.isoformat()}'
        )

        cached = self.cache.get(cache_key)
        if cached is not None:
            return [_concert_from_dict(d) for d in cached]

        concerts = self._fetch_local_events(
            today, end_date, latlong=latlong, city=city, radius_miles=radius_miles
        )
        self.cache.set(cache_key, [_concert_to_dict(c) for c in concerts], LOCAL_EVENTS_TTL)
        return concerts

    def _fetch_local_events(
        self,
        start_date: date,
        end_date: date,
        latlong: Optional[str],
        city: Optional[str],
        radius_miles: int,
    ) -> list[Concert]:
        concerts: list[Concert] = []
        start_dt = f'{start_date.isoformat()}T00:00:00Z'
        end_dt   = f'{end_date.isoformat()}T23:59:59Z'

        for page in range(LOCAL_EVENTS_MAX_PAGES):
            params: dict = {
                'apikey':               self.api_key,
                'classificationName':   'music',
                'startDateTime':        start_dt,
                'endDateTime':          end_dt,
                'radius':               str(radius_miles),
                'unit':                 'miles',
                'size':                 LOCAL_EVENTS_PAGE_SIZE,
                'page':                 page,
            }
            if latlong:
                params['latlong'] = latlong
            else:
                params['city'] = city

            try:
                resp = requests.get(
                    f'{BASE_URL}/events.json', params=params, timeout=15
                )
                resp.raise_for_status()
            except requests.RequestException as e:
                logger.warning(f'Ticketmaster local events error (page {page}): {e}')
                break

            data  = resp.json()
            events = data.get('_embedded', {}).get('events', [])
            if not events:
                break

            for event in events:
                concerts.extend(_concerts_from_event(event))

            page_info   = data.get('page', {})
            total_pages = page_info.get('totalPages', 1)
            if page + 1 >= total_pages:
                break

        logger.info(f'Ticketmaster: {len(concerts)} artist slots from local events near {latlong or city}')
        return concerts

    def lookup_openers(
        self,
        headliner: str,
        event_date: date,
        venue: str,
    ) -> Lineup:
        """
        Return the supporting acts on the same bill as headliner.
        Results are cached for LINEUP_TTL seconds.
        Returns an empty lineup when no openers are found or the API is unavailable.
        """
        cache_key = f'tm_openers:{headliner.lower().strip()}:{event_date}'
        cached = self.cache.get(cache_key)
        if isinstance(cached, list):   # stored before names_event existed
            cached = {'openers': cached, 'names_event': False}
        if cached is not None:
            return Lineup(
                openers=[
                    Concert(
                        event_name=item['event_name'],
                        artist_name=item['name'],
                        event_date=event_date,
                        venue=venue,
                        source='ticketmaster',
                        tm_spotify_id=item.get('spotify_id') or '',
                        is_opener=True,
                    )
                    for item in cached['openers']
                ],
                names_event=cached['names_event'],
            )

        lineup = self._fetch_openers(headliner, event_date, venue)
        if lineup is None:
            return Lineup(openers=[])
        self.cache.set(
            cache_key,
            {
                'openers': [
                    {
                        'event_name': c.event_name,
                        'name': c.artist_name,
                        'spotify_id': c.tm_spotify_id,
                    }
                    for c in lineup.openers
                ],
                'names_event': lineup.names_event,
            },
            LINEUP_TTL,
        )
        return lineup

    def _fetch_openers(
        self,
        headliner: str,
        event_date: date,
        venue: str,
    ) -> Optional[Lineup]:
        """
        Hit the Ticketmaster API and return the lineup, or None on network error.
        Returns an empty lineup when the API responds but no matching event is found.
        """
        date_str = event_date.strftime('%Y-%m-%d')
        # The API filters on UTC start times, but event_date is the venue's
        # local date: an 8pm show in Chicago starts the next day in UTC. Search
        # a day either side and keep only events whose localDate matches.
        try:
            resp = requests.get(
                f'{BASE_URL}/events.json',
                params={
                    'apikey': self.api_key,
                    'keyword': headliner,
                    'startDateTime': f'{event_date - timedelta(days=1)}T00:00:00Z',
                    'endDateTime': f'{event_date + timedelta(days=1)}T23:59:59Z',
                    'classificationName': 'music',
                    'size': 20,
                },
                timeout=10,
            )
            resp.raise_for_status()
        except requests.RequestException as e:
            logger.warning(f'Ticketmaster API error for "{headliner}": {e}')
            return None

        events = [
            ev for ev in resp.json().get('_embedded', {}).get('events', [])
            if ev.get('dates', {}).get('start', {}).get('localDate') == date_str
        ]
        if not events:
            logger.debug(f'Ticketmaster: no events found for "{headliner}" on {date_str}')
            return Lineup(openers=[])

        event = self._best_event(events, headliner, venue)
        if not event:
            logger.debug(
                f'Ticketmaster: could not confidently match an event for '
                f'"{headliner}" on {date_str} at "{venue}"'
            )
            return Lineup(openers=[])

        return Lineup(
            openers=self._extract_openers(event, headliner, event_date, venue),
            names_event=not _bills_headliner(event, headliner),
        )

    def _best_event(
        self,
        events: list[dict],
        headliner: str,
        venue: str,
    ) -> Optional[dict]:
        """
        Score each TM event and return the one most likely matching the
        calendar entry.
        """
        best, best_score = None, MIN_MATCH_SCORE - 1

        for ev in events:
            if _bills_headliner(ev, headliner):
                score = ATTRACTION_MATCH_SCORE
            elif _names_overlap(headliner, ev.get('name', '')):
                score = EVENT_NAME_MATCH_SCORE
            else:
                continue   # nothing ties this event to the calendar entry

            tm_venues = ev.get('_embedded', {}).get('venues', [])
            if tm_venues and _venue_matches(venue, tm_venues[0].get('name', '')):
                score += VENUE_MATCH_BONUS

            if score > best_score:
                best_score = score
                best = ev

        return best

    def _extract_openers(
        self,
        event: dict,
        headliner: str,
        event_date: date,
        venue: str,
    ) -> list[Concert]:
        """
        Build Concert objects for every attraction that is not the headliner.
        On a show matched by event name, no attraction is the headliner, so
        the whole bill comes back as openers. Non-performer attractions are left out.
        """
        event_name = event.get('name', '')
        attractions = event.get('_embedded', {}).get('attractions', [])
        openers: list[Concert] = []

        for attr in attractions:
            name = attr.get('name', '').strip()
            if not name or name.lower() == headliner.lower() or not _is_performer(attr):
                continue

            spotify_id: str = ''
            for link in attr.get('externalLinks', {}).get('spotify', []):
                spotify_id = _extract_spotify_id(link.get('url', ''))
                if spotify_id:
                    break

            openers.append(Concert(
                event_name=event_name,
                artist_name=name,
                event_date=event_date,
                venue=venue,
                source='ticketmaster',
                tm_spotify_id=spotify_id,
                is_opener=True,
            ))
            logger.debug(f'Ticketmaster: found opener "{name}" for "{headliner}"')

        if openers:
            logger.info(
                f'Ticketmaster: {len(openers)} opener(s) for '
                f'"{headliner}" on {event_date}: '
                + ', '.join(c.artist_name for c in openers)
            )

        return openers


# ── Enrichment helper ─────────────────────────────────────────────────────────

def enrich_with_openers(
    concerts: list[Concert],
    client: TicketmasterClient,
) -> list[Concert]:
    """
    For each calendar event, query Ticketmaster for the rest of the bill and
    append it to the list. Multi-artist titles are queried too, since a title
    can name some acts and still miss others. When Ticketmaster matched the
    event by name, the lineup replaces the calendar title it was looked up by:
    "WI POP FEST 2027" names the festival, not an act on it.
    """
    groups: dict[tuple, list[Concert]] = defaultdict(list)
    for c in concerts:
        if c.source in CALENDAR_SOURCES:
            groups[(c.event_name, c.event_date)].append(c)

    titles: set[int] = set()
    additional: list[Concert] = []
    for (_, event_date), group in groups.items():
        headliner = group[0]
        lineup = client.lookup_openers(
            headliner.artist_name, event_date, headliner.venue
        )
        for opener in lineup.openers:
            opener.event_name = headliner.event_name  # same concert, not a separate event
        if lineup.names_event and lineup.openers:
            titles.add(id(headliner))
        additional.extend(lineup.openers)

    return [c for c in concerts if id(c) not in titles] + additional
