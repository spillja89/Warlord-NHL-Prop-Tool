"""Bring NHL player prop prices from The Odds API into the tracker odds schema.

The existing app reads BDL_* columns.  Keep those columns as the compatibility
surface, while recording the actual sportsbook and provider for every quote.
Only observed Over/Yes prices are used; no line or price is fabricated.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import date, datetime
from zoneinfo import ZoneInfo
import json
import time
import unicodedata
import re
from typing import Any

import pandas as pd
import requests

from odds_ev_bdl import _norm_name, _safe_float
from points_primary import select_primary, VERSION as POINTS_PRIMARY_VERSION
from sportsbook_preferences import preferred_book, prepare_quote_frame


BASE = "https://api.the-odds-api.com/v4/sports/icehockey_nhl"
MARKETS = (
    "player_points", "player_assists", "player_shots_on_goal", "player_goals",
    "player_power_play_points", "player_power_play_points_alternate",
    "player_goal_scorer_anytime", "player_points_alternate",
    "player_assists_alternate", "player_shots_on_goal_alternate",
)
MARKET_NAMES = {
    "player_points": "Points", "player_points_alternate": "Points",
    "player_assists": "Assists", "player_assists_alternate": "Assists",
    "player_power_play_points": "PPP", "player_power_play_points_alternate": "PPP",
    "player_shots_on_goal": "SOG", "player_shots_on_goal_alternate": "SOG",
    "player_goals": "Goal", "player_goal_scorer_anytime": "ATG",
}
# Supported US keys for the owner's approved books. bet365 is deliberately
# absent: a foreign bet365 key must not stand in for a US sportsbook quote.
PPP_BOOKMAKERS = ('hardrockbet', 'betmgm', 'betrivers', 'fanduel',
                  'draftkings', 'espnbet', 'fanatics')
PPP_MARKETS = frozenset({'player_power_play_points', 'player_power_play_points_alternate'})



def _book_name(book):
    # An unsupported foreign key must not be rescued by a generic US title.
    key = str(book.get("key") or "").strip()
    return preferred_book(key) if key else preferred_book(book.get("title"))


def _recover_ppp_books(books, targeted):
    """Use the explicit-book PPP response while preserving all other markets.

    A bookmaker can have a PPP market in the regional response yet omit one
    player's quote. Check every supported preferred book, not only absent books.
    For returned book/market pairs replace the earlier regional market so a
    changed, worse price cannot lose to that book's older, better quote.
    """
    replacements = []
    returned = {}
    for book in targeted.get('bookmakers', []):
        name = _book_name(book)
        markets = [m for m in book.get('markets', []) if m.get('key') in PPP_MARKETS]
        if name and markets:
            returned.setdefault(name, set()).update(m['key'] for m in markets)
            replacements.append({**book, 'markets': markets})
    kept = []
    for book in books:
        name = _book_name(book)
        markets = [m for m in book.get('markets', []) if m.get('key') not in returned.get(name, set())]
        if markets:
            kept.append({**book, 'markets': markets})
    return kept + replacements
TEAM_NAMES = {
    "anaheim ducks": "ANA", "boston bruins": "BOS", "buffalo sabres": "BUF",
    "calgary flames": "CGY", "carolina hurricanes": "CAR", "chicago blackhawks": "CHI",
    "colorado avalanche": "COL", "columbus blue jackets": "CBJ", "dallas stars": "DAL",
    "detroit red wings": "DET", "edmonton oilers": "EDM", "florida panthers": "FLA",
    "los angeles kings": "LAK", "minnesota wild": "MIN", "montreal canadiens": "MTL",
    "nashville predators": "NSH", "new jersey devils": "NJD", "new york islanders": "NYI",
    "new york rangers": "NYR", "ottawa senators": "OTT", "philadelphia flyers": "PHI",
    "pittsburgh penguins": "PIT", "san jose sharks": "SJS", "seattle kraken": "SEA",
    "st louis blues": "STL", "st. louis blues": "STL", "tampa bay lightning": "TBL",
    "toronto maple leafs": "TOR", "utah mammoth": "UTA", "utah hockey club": "UTA",
    "vancouver canucks": "VAN", "vegas golden knights": "VGK",
    "washington capitals": "WSH", "winnipeg jets": "WPG",
}

def _team_code(name):
    # Providers can use Montreal/Montréal and St./St. without changing teams.
    # Exact accent/punctuation-normalized aliases only; no fuzzy team matching.
    def normalized(value):
        ascii_name = unicodedata.normalize("NFKD", str(value or "")).encode("ascii", "ignore").decode()
        return " ".join(re.sub(r"[^a-z0-9 ]", " ", ascii_name.casefold()).split())
    key = normalized(name)
    return next((code for alias, code in TEAM_NAMES.items() if normalized(alias) == key), None)


def _ppp_payload_count(payload):
    return sum(1 for book in payload.get("bookmakers", [])
               if _book_name(book)
               for market in book.get("markets", []) if market.get("key") in PPP_MARKETS
               for outcome in market.get("outcomes", [])
               if (quote := _market_quote(market.get("key"), outcome)) is not None and quote[2] == 0.5)


def _request_error(error, key):
    # Only our sanitized provider errors reach the saved tracker/logs.
    value = str(error).replace(key, "[redacted]") if key else str(error)
    return value[:240]



def _get(path: str, key: str, **params: Any) -> Any:
    """Retry only this GET on temporary feed/transport failures, at most three times."""
    attempts = max(1, min(3, int(params.pop("_attempts", 3))))
    request_timeout = max(1, min(35, int(params.pop("_timeout", 35))))
    retryable_http = {408, 500, 502, 503, 504}
    for attempt in range(attempts):
        response = None
        retryable = True
        try:
            try:
                response = requests.get(
                    f"{BASE}/{path}",
                    params={"apiKey": key, **params},
                    headers={"Accept": "application/json"},
                    timeout=request_timeout,
                )
            except requests.RequestException:
                # Request exceptions can contain a credential-bearing URL.
                error = "The Odds API could not be reached"
            else:
                if response.status_code != 200:
                    try:
                        message = str(response.json().get("message") or "")
                    except (ValueError, AttributeError):
                        message = ""
                    if key:
                        message = message.replace(key, "[redacted]")
                    error = f"The Odds API HTTP {response.status_code}"
                    if message:
                        error += f": {message[:180]}"
                    retryable = response.status_code in retryable_http
                else:
                    try:
                        return response.json()
                    except ValueError:
                        error = "The Odds API returned invalid data"
        finally:
            if response is not None:
                response.close()
        if not retryable or attempt == attempts - 1:
            suffix = f" after {attempt + 1} attempts" if attempt else ""
            hint = "; retry the slate refresh shortly." if retryable else "."
            raise RuntimeError(error + suffix + hint) from None
        time.sleep(attempt + 1)


def _event_on_date(event: dict, day: date) -> bool:
    try:
        instant = datetime.fromisoformat(str(event["commence_time"]).replace("Z", "+00:00"))
        return instant.astimezone(ZoneInfo("America/Chicago")).date() == day
    except (ValueError, KeyError, TypeError):
        return False


def _market_quote(market_key: str, outcome: dict) -> tuple[str, str, float, float] | None:
    market = MARKET_NAMES.get(market_key)
    if not market:
        return None
    name = str(outcome.get("name") or "").strip()
    if market == "ATG":
        if name.casefold() == "no":
            return None
        player = str(outcome.get("description") or name).strip()
        line = 0.5
    else:
        if name.casefold() != "over":
            return None
        player = str(outcome.get("description") or "").strip()
        line = _safe_float(outcome.get("point"))
    price = _safe_float(outcome.get("price"))
    if not player or line is None or price is None or price == 0:
        return None
    if abs(line * 2 - round(line * 2)) > 0.001 or round(line * 2) % 2 != 1:
        return None
    if market in {"Goal", "ATG"} and line != 0.5:
        return None
    if market == "SOG" and line < 1.5:
        return None
    return market, _norm_name(player), float(line), float(price)


def merge_odds_api_props(
    tracker: pd.DataFrame, game_date: date, api_key: str, debug: bool = False,
) -> pd.DataFrame:
    """Select the best observed Over price per player/market/line across books.

    Provider requests are limited to games on the Chicago slate date.  Prices
    merge with any BallDontLie prices already present; the better price wins.
    """
    if tracker.empty:
        return tracker
    tracker = prepare_quote_frame(tracker)
    if not api_key.strip():
        return tracker
    events = _get("events", api_key)
    if not isinstance(events, list):
        raise RuntimeError("The Odds API returned an invalid events list")
    slate_events = [e for e in events if _event_on_date(e, game_date)]
    if debug:
        print(f"[odds-api] {len(slate_events)} events on {game_date}")

    quotes: dict[tuple[str, str, float], list[tuple[float, str, frozenset[str]]]] = defaultdict(list)
    points_main_quotes = defaultdict(list)
    ppp_health = {}
    for event in slate_events:
        teams = frozenset(filter(None, (
            _team_code(event.get("home_team")),
            _team_code(event.get("away_team")),
        )))
        if len(teams) != 2:
            if debug:
                print("[odds-api] skipped event with unknown team mapping")
            continue
        health = {"provider": "The Odds API", "event_id": str(event["id"]), "teams": sorted(teams),
                  "home_name": str(event.get("home_team") or ""),
                  "away_name": str(event.get("away_team") or ""),
                  "checked_utc": datetime.now(ZoneInfo("UTC")).isoformat(),
                  "regional_status": "not_checked", "targeted_status": "not_checked",
                  "recovery_status": "not_needed", "errors": []}
        try:
            payload = _get(
                f"events/{event['id']}/odds", api_key, regions="us,us2",
                markets=",".join(MARKETS), oddsFormat="american",
            )
            health["regional_status"] = "ok"
        except RuntimeError as error:
            payload = {"bookmakers": []}
            health["regional_status"] = "failed"
            health["errors"].append(_request_error(error, api_key))
        books = list(payload.get("bookmakers", []))
        try:
            targeted = _get(
                f"events/{event['id']}/odds", api_key, bookmakers=",".join(PPP_BOOKMAKERS),
                markets="player_power_play_points,player_power_play_points_alternate",
                oddsFormat="american", _timeout=12, _attempts=1,
            )
            health["targeted_status"] = "ok"
            books = _recover_ppp_books(books, targeted)
        except RuntimeError as error:
            health["targeted_status"] = "failed"
            health["errors"].append(_request_error(error, api_key))
        # Isolate the PPP markets if a multi-market or explicit-book request
        # omitted them. One bounded recovery request per FUTURE game only.
        try:
            starts = datetime.fromisoformat(str(event["commence_time"]).replace("Z", "+00:00"))
            future = starts > datetime.now(ZoneInfo("UTC"))
        except (KeyError, ValueError, TypeError):
            future = False
        if future and not _ppp_payload_count({"bookmakers": books}):
            try:
                recovery = _get(
                    f"events/{event['id']}/odds", api_key, regions="us,us2",
                    markets="player_power_play_points,player_power_play_points_alternate",
                    oddsFormat="american", _timeout=12, _attempts=1,
                )
                health["recovery_status"] = "ok"
                books = _recover_ppp_books(books, recovery)
            except RuntimeError as error:
                health["recovery_status"] = "failed"
                health["errors"].append(_request_error(error, api_key))
        health["PPP_over05_outcomes"] = _ppp_payload_count({"bookmakers": books})
        health["PPP_raw_outcomes"] = sum(len(market.get("outcomes", []))
            for book in books for market in book.get("markets", []) if market.get("key") in PPP_MARKETS)
        health["PPP_market_keys"] = sorted({market.get("key") for book in books
            for market in book.get("markets", []) if market.get("key") in PPP_MARKETS})
        health["PPP_returned_books"] = sorted({
            _book_name(book)
            for book in books for market in book.get("markets", [])
            if market.get("key") in PPP_MARKETS and any(
                (q := _market_quote(market.get("key"), outcome)) is not None and q[2] == .5
                for outcome in market.get("outcomes", []))
        } - {""})
        ppp_health[teams] = health
        for book in books:
            book_name = _book_name(book)
            if not book_name:
                continue
            for market in book.get("markets", []):
                market_key = str(market.get("key") or "")
                for outcome in market.get("outcomes", []):
                    parsed = _market_quote(market_key, outcome)
                    if parsed:
                        mkt, player, line, price = parsed
                        quotes[(player, mkt, line)].append((price, book_name, teams))
                        if market_key == "player_points":
                            points_main_quotes[player].append({
                                "line": line, "odds": price, "book": book_name, "teams": teams})
                        if mkt == "ATG":
                            # Most books call the ordinary 0.5 Goals line "anytime scorer".
                            quotes[(player, "Goal", line)].append((price, book_name, teams))
    df = tracker.copy()
    for idx, row in df.iterrows():
        player = _norm_name(row.get("Player"))
        team = str(row.get("Team") or "").strip().upper()
        opp = str(row.get("Opp") or "").strip().upper()
        if not player or not team or not opp:
            continue
        for market in {"Points", "Assists", "SOG", "Goal", "ATG", "PPP"}:
            if market == "PPP":
                # Keep same-line quotes, not just the winning book. This lets
                # the PP card show the actual spread across returned books.
                by_book: dict[str, tuple[float, str]] = {}
                for price, book, teams in quotes.get((player, "PPP", 0.5), []):
                    if {team, opp} != teams:
                        continue
                    key = book.casefold()
                    if key not in by_book or price > by_book[key][0]:
                        by_book[key] = (price, book)
                for suffix in ("", "_1", "_2", "_3", "_4"):
                    if _safe_float(row.get(f"BDL_PPP_Line{suffix}")) != 0.5:
                        continue
                    price = _safe_float(row.get(f"BDL_PPP_Odds{suffix}"))
                    book = str(row.get(f"BDL_PPP_Book{suffix}") or "").strip()
                    if price is None or not book:
                        continue
                    key = book.casefold()
                    if key not in by_book or price > by_book[key][0]:
                        by_book[key] = (price, book)
                df.at[idx, "PPP_Book_Prices_05"] = json.dumps([
                    {"book": book, "odds": int(price)}
                    for price, book in sorted(by_book.values(), reverse=True)
                ])
            by_line: dict[float, tuple[float, str]] = {}
            source_by_line: dict[float, str] = {}
            for (p, m, line), available in quotes.items():
                if p != player or m != market:
                    continue
                matching = [(price, book) for price, book, teams in available if {team, opp} == teams]
                if matching:
                    by_line[line] = max(matching)
                    source_by_line[line] = "The Odds API"
            # Retain existing BallDontLie prices when they are better.
            for n in range(1, 5):
                line = _safe_float(row.get(f"BDL_{market}_Line_{n}"))
                price = _safe_float(row.get(f"BDL_{market}_Odds_{n}"))
                if line is None or price is None:
                    continue
                book = str(row.get(f"BDL_{market}_Book_{n}") or "").strip()
                if line not in by_line or price > by_line[line][0]:
                    by_line[line] = (price, book)
                    source_by_line[line] = "BallDontLie"
            if not by_line:
                continue
            lines = sorted(by_line)
            for n, line in enumerate(lines[:4], 1):
                price, book = by_line[line]
                df.at[idx, f"BDL_{market}_Line_{n}"] = line
                df.at[idx, f"BDL_{market}_Odds_{n}"] = price
                df.at[idx, f"BDL_{market}_Book_{n}"] = book
            # Clear stale extra rungs when an alternate list has changed.
            for n in range(len(lines[:4]) + 1, 5):
                df.at[idx, f"BDL_{market}_Line_{n}"] = None
                df.at[idx, f"BDL_{market}_Odds_{n}"] = None
                df.at[idx, f"BDL_{market}_Book_{n}"] = ""
            old_main = _safe_float(row.get(f"BDL_{market}_Line"))
            if market == "Points":
                mains = [{key: value for key, value in q.items() if key != "teams"}
                         for q in points_main_quotes.get(player, []) if {team, opp} == q["teams"]]
                chosen, primary_source, primary_books = select_primary(by_line, mains)
                df.at[idx, "Points_Main_Market_Quotes"] = json.dumps(mains)
                df.at[idx, "Points_Primary_Line"] = chosen
                df.at[idx, "Points_Primary_Source"] = primary_source
                df.at[idx, "Points_Primary_Books"] = json.dumps(primary_books)
                df.at[idx, "Points_Primary_Version"] = POINTS_PRIMARY_VERSION
            else:
                chosen = old_main if old_main in by_line else min(lines)
            price, book = by_line[chosen]
            df.at[idx, f"BDL_{market}_Line"] = chosen
            df.at[idx, f"BDL_{market}_Odds"] = price
            df.at[idx, f"BDL_{market}_Book"] = book
            df.at[idx, f"{market}_Odds_Source"] = source_by_line[chosen]
            known_books = {
                book for line in lines for _, book, teams in quotes.get((player, market, line), [])
                if {team, opp} == teams
            }
            known_books.update(str(row.get(f"BDL_{market}_Book_{n}") or "").strip() for n in range(1, 5))
            df.at[idx, f"{market}_Available_Books"] = json.dumps(sorted(known_books - {"", "nan", "None"}))
    # Report what actually happened, rather than describing every absence as
    # a book not posting. These diagnostics contain public sports data only.
    expected_teams = {frozenset((str(row.get("Team") or "").upper(), str(row.get("Opp") or "").upper()))
                      for row in df.to_dict("records")}
    for teams in expected_teams:
        health = ppp_health.get(teams, {"provider": "The Odds API", "teams": sorted(teams), "event_id": "",
            "status": "event_not_matched", "errors": [], "PPP_over05_outcomes": 0,
            "PPP_returned_books": [], "matched_players": 0})
        if teams in ppp_health:
            matched = 0
            for row in df.to_dict("records"):
                if frozenset((str(row.get("Team") or "").upper(), str(row.get("Opp") or "").upper())) != teams:
                    continue
                entries = quotes.get((_norm_name(row.get("Player")), "PPP", .5), [])
                matched += bool(any(t == teams for price, book, t in entries))
            health["matched_players"] = matched
            if matched:
                health["status"] = "quotes_matched"
            elif health["PPP_over05_outcomes"]:
                health["status"] = "player_quotes_unmatched"
            elif health["recovery_status"] == "failed" or health["targeted_status"] == "failed":
                health["status"] = "request_incomplete"
            else:
                health["status"] = "no_over05_quotes_returned"
        mask = df["Team"].astype(str).str.upper().isin(teams) & df["Opp"].astype(str).str.upper().isin(teams)
        df.loc[mask, "PPP_Feed_Status"] = health["status"]
        df.loc[mask, "PPP_Feed_Diagnostics"] = json.dumps(health, ensure_ascii=False)
        print("[PPP coverage] " + json.dumps(health, ensure_ascii=True))
    return df


