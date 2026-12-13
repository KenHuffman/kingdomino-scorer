"""Calculate Kingdomino territory scores from detect_squares JSON output."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from detect_squares import SquareResult, Position


TERRAINS = {"Water", "Field", "Meadow", "Forest", "Swamp", "Mountain"}
START_LABELS = {"starting square", "start", "castle"}
EMPTY_LABELS = {"empty", "gap"}
NEIGHBORS = ((-1, 0), (1, 0), (0, -1), (0, 1))

@dataclass
class Territory:
    id: int
    terrain: str
    size: int
    crowns: int
    score: int
    squares: list[Position]

@dataclass
class ScoreResult:
    territory_score: int
    bonuses: dict[str, BonusScore]
    total_score: int
    largest_territory_size: int
    start_detected: bool
    starting_square: Position | None
    territories: list[Territory]

@dataclass
class BonusScore:
    enabled: bool
    eligible: bool
    points: int

class ScoreInputError(ValueError):
    """Raised when detection data cannot be scored reliably."""

def json_to_SquareResult(board: dict[str, Any], grid_size: int) -> list[SquareResult]:
    results: list[SquareResult] = []
    image_name = board.get("image", "(unnamed board)")
    squares = board.get("squares", [])
    if not isinstance(squares, list):
        raise ScoreInputError(f"{image_name}: 'squares' must be a list")

    for square in squares:
        if not isinstance(square, dict):
            continue

        position = square.get("position")
        row = position.get("row")
        column = position.get("column")
        if type(row) is not int or type(column) is not int:
            raise ScoreInputError(f"{image_name}: square row and column must be integers")
        if not (1 <= row <= grid_size and 1 <= column <= grid_size):
            raise ScoreInputError(
                f"{image_name}: square ({position.row}, {position.column}) is outside the {grid_size}x{grid_size} grid"
            )

        terrain = square.get("terrain")
        if not isinstance(terrain, str):
            raise ScoreInputError(f"{image_name}: square ({row}, {column}) has no terrain label")

        crowns = square.get("crowns", 0)
        if type(crowns) is not int or not 0 <= crowns <= 3:
            raise ScoreInputError(
                f"{image_name}: square ({position.row}, {position.column}) crown count must be an integer from 0 to 3"
            )

        is_start = bool(square.get("is_start", False))
        is_empty = bool(square.get("is_empty", False))
        if not is_start and not is_empty and terrain not in TERRAINS:
            raise ScoreInputError(
                f"{image_name}: square ({row}, {column}) has unscorable terrain '{terrain}'"
            )

        if is_empty and crowns != 0:
            raise ScoreInputError(f"{image_name}: empty square ({position.row}, {position.column}) cannot have crowns")

        results.append(SquareResult(position=Position(row=row, column=column), terrain=terrain,
                                    crowns=crowns, is_start=is_start, is_empty=is_empty))

    return results

class SquareScorer:
    def __init__(self, grid_size: int, harmony_scoring: bool = False, middle_scoring: bool = False):
        self.grid_size = grid_size
        self.harmony_scoring = harmony_scoring
        self.middle_scoring = middle_scoring

    # TODO: split up this large function
    def score_board(self, image_name: str, squares: list[SquareResult]) -> ScoreResult:
        """Return connected terrain territories and bonuses for one board."""

        by_position: dict[int, SquareResult] = {}
        start_positions: list[Position] = []
        for square in squares:
            position = square.position
            if position in by_position:
                raise ScoreInputError(f"{image_name}: duplicate square at ({position.row}, {position.column})")

            terrain = square.terrain
            terrain_label = terrain.strip().lower()
            is_start = square.is_start or terrain_label in START_LABELS

            by_position[position] = square
            if is_start:
                start_positions.append(position)

        if not by_position:
            raise ScoreInputError(f"{image_name}: board contains no squares")
        if len(start_positions) > 1:
            raise ScoreInputError(f"{image_name}: found more than one starting square")
        if len(start_positions) == 0:
            raise ScoreInputError(f"{image_name}: no starting square found")

        unvisited = {
            position_index for position_index, square in by_position.items()
            if not square.is_start and not square.is_empty
        }
        territories: list[dict[str, Any]] = []
        while unvisited:
            seed = min(unvisited)
            terrain = by_position[seed].terrain
            component = []
            stack = [seed]
            unvisited.remove(seed)

            while stack:
                position = stack.pop()
                component.append(position)
                for dr, dc in NEIGHBORS:
                    neighbor = Position(position.row + dr, position.column + dc)
                    if (neighbor in unvisited
                            and by_position[neighbor].terrain == terrain):
                        unvisited.remove(neighbor)
                        stack.append(neighbor)

            component.sort()
            crown_count = sum(by_position[position].crowns for position in component)
            size = len(component)
            territory = Territory(
                id=len(territories) + 1,
                terrain=terrain,
                size=size,
                crowns=crown_count,
                score=size * crown_count,
                squares=component,
            )

            places = ", ".join(f"r{s.row}c{s.column}" for s in territory.squares)
            square_word = "square" if territory.size == 1 else "squares"
            crown_word = "crown" if territory.crowns == 1 else "crowns"
            print(f"  {territory.id:>2}. {territory.terrain:<8} "
                f"{territory.size} {square_word} x {territory.crowns} {crown_word} = "
                f"{territory.score} points [{places}]")

            territories.append(territory)

        total_score = sum(territory.score for territory in territories)
        print(f"  Territory score: {total_score} points")

        largest_territory = max((territory.size for territory in territories), default=0)
        print(f"  Largest territory (tie-break): {largest_territory} squares")

        expected_positions = {
            Position(row, column)
            for row in range(1, self.grid_size + 1)
            for column in range(1, self.grid_size + 1)
        }
        harmony_eligible = (
            self.grid_size in (5, 7)
            and {square.position for _, square in by_position.items()} == expected_positions
            and all(not square.is_empty for square in by_position.values())
        )
        harmony_points = 5 if self.harmony_scoring and harmony_eligible else 0

        if self.harmony_scoring:
            reason = ("eligible: gap-free full grid" if harmony_eligible
                        else "not eligible: requires a gap-free 5x5 or 7x7 grid")
            print(f"  Harmony bonus: +{harmony_points} points ({reason})")

        center = (self.grid_size + 1) // 2
        middle_eligible = (
            self.grid_size in (5, 7)
            and bool(start_positions)
            and start_positions[0] == Position(center, center)
        )
        middle_points = 10 if self.middle_scoring and middle_eligible else 0
        if self.middle_scoring:
            reason = ("eligible: castle is centered" if middle_eligible
                        else "not eligible: castle is not at the grid center")
            print(f"  Middle Kingdom bonus: +{middle_points} points ({reason})")

        bonuses = {
            "harmony_scoring": BonusScore(
                enabled=self.harmony_scoring,
                eligible=harmony_eligible,
                points=harmony_points,
            ),
            "middle_scoring": BonusScore(
                enabled=self.middle_scoring,
                eligible=middle_eligible,
                points=middle_points,
            ),
        }

        bonus_total = sum(bonus.points for bonus in bonuses.values())
        total_score_with_bonuses = total_score + bonus_total
        print(f"{image_name}  Total score: {total_score_with_bonuses} points")

        return ScoreResult(
            territory_score=total_score,
            bonuses=bonuses,
            total_score=total_score_with_bonuses,
            largest_territory_size=largest_territory,
            start_detected=bool(start_positions),
            starting_square=(
                start_positions[0]
                if start_positions else None
            ),
            territories=territories,
        )


def score_board_from_file(input: Path, harmony_scoring: bool = False, middle_scoring: bool = False) -> bool:
    with input.open("r", encoding="utf-8") as input_file:
        document = json.load(input_file)
    if not isinstance(document, dict) or document.get("schema_version") != 1:
        raise ScoreInputError("Expected a detection JSON document with schema_version 1")
    grid_size = document.get("grid_size")
    if type(grid_size) is not int or grid_size < 2:
        raise ScoreInputError("Detection JSON must contain a valid grid_size")
    boards = document.get("boards")
    if not isinstance(boards, list) or not boards:
        raise ScoreInputError("Detection JSON must contain at least one board")

    failed = False
    for board in boards:
        scorer = SquareScorer(grid_size, harmony_scoring, middle_scoring)
        try:
            square_results = json_to_SquareResult(board, grid_size)
            image_name = board.get("image", "(unnamed board)")
            scorer.score_board(image_name, square_results)

        except ScoreInputError as exc:
            print(f"\nFAILED: {exc}")
            failed = True

    for error in document.get("errors", []):
        print(f"\nDETECTION FAILED {error.get('image', '(unnamed image)')}: "
                f"{error.get('error', 'unknown error')}")
        failed = True

    return failed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?", default=Path("outputs/detections.json"),
                        help="Detection JSON file (default: outputs/detections.json)")
    parser.add_argument("--harmony-scoring", action="store_true",
                        help="Add 5 points for a gap-free full 5x5 or 7x7 kingdom")
    parser.add_argument("--middle-scoring", action="store_true",
                        help="Add 10 points when the castle is at the grid center")
    args = parser.parse_args()

    try:
        failed = score_board_from_file(args.input, args.harmony_scoring, args.middle_scoring)
        return 1 if failed else 0
    except (OSError, json.JSONDecodeError, ScoreInputError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
