# SSQ 2.0 Picks

SSQ is a separate paper record of hand-selected NHL picks. The page reads only this folder. No bet placement or account is involved. A date without a lock has no exposure.

## Pregame publication

1. Verify the current quote and game on the same Central date. Assemble a private draft with a tickets array. See the first lock for the shape of each ticket. Omit the id, date and locked_utc fields. Record the book, signed integer American odds, the public price source, rationale and all legs. Use the UTC quote observation time in odds_utc. Use the actual full-ticket price from one book for a Parlay.
2. On the preview branch, run `python ssq_store.py /path/to/draft.json`. This verifies each game with NHL Gamecenter and creates a single dated lock using the current time. The draft stays outside the repository. A date can be skipped. There is no backfill option.
3. Publish the new lock file once, before the earliest start. Use a new file commit on the preview branch. Never edit a previous lock. The grader checks the commit time and history as well as the saved time. Do not publish a late file even if the draft predates the game.

## Settlement

SSQ grades prior days at 8:15 AM America/Chicago. The morning card pass can publish verified grades independently of today's card. The existing hosted Grade SSQ 2.0 Picks job uses the same date check and can run when the PC is off. An already verified date with complete ticket and report coverage is skipped. There are no follow-up runs.

Only ssq/results.json changes during settlement. The grader checks the original pregame publication, official game and player IDs, team, playing time, box scores and scoring credits. The next morning it revisits unresolved games and recent corrections. A missing skater stays pending. A partially void parlay needs an actual sportsbook adjustment. Unpriced combos are tracked separately.

Each Single, Longshot or Parlay risks one unit. A winning +A returns A/100 in profit and a winning −A returns 100/A. A loss costs one unit. Break-even is 100/(1 + profit) percent for each ticket. The results table gives the arithmetic mean of those break-even percentages. Hit rate is wins divided by decisions. ROI is net profit divided by the one-unit stakes on decided tickets. Pending, invalid and void tickets do not enter either denominator. Legs of a parlay are never graded as extra bets.

Run `python -m unittest discover -p 'test_ssq_*.py'` for the isolated tests. No other NHL board data, secrets or running Streamlit process are required for morning grading.
