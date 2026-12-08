"""
Who was head coach for a team in a game, from say-youll-remember-me.

The season's coach is the infobox's: the one who opened the season. An
interim who took over -- fired in October, or left for another job before
the bowl -- is in `head_coach_changes` with a date, and coaches every game
after it. Only interim arrivals are applied by date: a permanent hire is
announced weeks before he coaches (Troy's 2014 row names Neal Brown in
October; Larry Blakeney coached the season out), and the hire that replaces
an interim belongs to the next season.
"""

from collections import defaultdict
from datetime import date

from say_youll_remember_me import coaching_staffs, head_coach_changes


class Coaches:
    def __init__(self) -> None:
        self._opener: dict[tuple[str, int], str] = {}
        for staff in coaching_staffs():
            if staff.head_coach:
                opener = staff.head_coach.split(" / ")[0].strip()
                self._opener[(staff.espn_id, staff.season)] = opener
        self._interims: dict[str, list[tuple[date, str]]] = defaultdict(list)
        for change in head_coach_changes():
            if change.incoming_interim and change.incoming and change.date:
                self._interims[change.espn_id].append(
                    (date.fromisoformat(change.date), change.incoming)
                )
        for arrivals in self._interims.values():
            arrivals.sort()

    def head_coach(self, team_id: str, season: int, on: date | None) -> str | None:
        """
        `team_id`'s head coach for a game of `season` played `on`, or None
        for a team say-youll-remember-me doesn't cover (it covers FBS).
        """
        coach = self._opener.get((team_id, season))
        if coach is None or on is None:
            return coach
        season_start = date(season, 7, 1)
        for arrived, interim in self._interims.get(team_id, ()):
            if season_start <= arrived < on:
                coach = interim
        return coach
