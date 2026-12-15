Synthetic LANL-format fixtures (not real data). `conftest.py` gzips them into a temp dir.

auth.txt, line by line (red-team rows are at day 3 and day 4; the slice ends at day 4):

| line | what it tests |
|---|---|
| 1 | machine account source user: dropped |
| 2 | normal red-team-user event, day 0: kept, label false |
| 3 | `?` values become null, `Fail` becomes `failure` |
| 4 | non-red-team user U99: kept only if sampled |
| 5 | `?` source user: dropped |
| 6 | person source user with a machine destination user: kept |
| 7, 8 | exact red-team match (and its duplicate): label true |
| 9, 10, 11 | near misses (destination, time, source differ): label false |
| 12 | red-team match on day 4: label true |
| 13, 14 | day 6, after the last red-team day: not kept |

redteam.txt row 3 has no auth match, so 2 of 3 red-team rows match.
