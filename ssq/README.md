# SSQ 2.0 Picks

SSQ is a separate paper record of hand-selected NHL picks. The page reads only this folder. No bet placement or account is involved. A date without a lock has no exposure.

## Pregame publication

1. Verify the current quote and game on the same Central date. Assemble a private draft with a tickets array. See the first lock for the shape of each ticket. Omit the id, date and locked_utc fields. Record the book, signed integer American odds, the public price source, rationale and all legs. Use the UTC quote observation time in odds_utc. Use the actual full-ticket price from one book for a Parlay.
2. On the preview branch, run `python ssq_store.py /path/to/draft.json`. This verifies each game with NHL Gamecenter and creates a single dated lock using the current time. The draft stays outside the repository. A date can be skipped. There is no backfill option.
3. Publish the new lock file once, before the earliest start. Use a new file commit on the preview branch. Never edit a previous lock. The grader checks the commit time and history as well as the saved time. Do not publish a late file even if the draft predates the game.

## Settlement

The separate Grade SSQ 2.0 Picks job on main checks the preview branch at 7:35, 9:35 and 12:35 Central. It reads prior locks, official NHL box scores and scoring summaries. It verifies the identities, start time, team, player and recorded ice time, and writes only `ssq/results.json`. It retries missing results, rechecks recent corrections for three days and preserves previously verified results during outages. A scratch or missing official stat remains pending until resolved. A partially void parlay needs an actual sportsbook adjustment.

Each Single, Longshot or Parlay risks one unit. A winning +A returns A/100 in profit and a winning −A returns 100/A. A loss costs one unit. Break-even is 100/(1 + profit) percent for each ticket. The results table gives the arithmetic mean of those break-even percentages. Hit rate is wins divided by decisions. ROI is net profit divided by the one-unit stakes on decided tickets. Pending, invalid and void tickets do not enter either denominator. Legs of a parlay are never graded as extra bets.

Run `python -m unittest discover -p 'test_ssq_*.py'` for the isolated tests. No other NHL board data, secrets or running Streamlit process are required for morning grading.
