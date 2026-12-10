"""Calculate Kingdomino territory scores from detect_squares JSON output."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


TERRAINS = {"Water", "Field", "Meadow", "Forest", "Swamp", "Mountain"}
START_LABELS = {"starting square", "start", "castle"}
EMPTY_LABELS = {"empty", "gap"}
NEIGHBORS = ((-1, 0), (1, 0), (0, -1), (0, 1))


class ScoreInputError(ValueError):
    """Raised when detection data cannot be scored reliably."""


# TODO: This should take the return class of the analyze_image function
def score_board(board: dict[str, Any], grid_size: int,
                harmony_scoring: bool = False,
                middle_scoring: bool = False) -> dict[str, Any]:
    """Return connected terrain territories and bonuses for one board."""
    image_name = board.get("image", "(unnamed board)")
    squares = board.get("squares")
    if not isinstance(squares, list):
        raise ScoreInputError(f"{image_name}: 'squares' must be a list")

    by_position: dict[tuple[int, int], dict[str, Any]] = {}
    start_positions: list[tuple[int, int]] = []
    for square in squares:
        if not isinstance(square, dict):
            raise ScoreInputError(f"{image_name}: each square must be an object")
        row = square.get("row")
        column = square.get("column")
        if type(row) is not int or type(column) is not int:
            raise ScoreInputError(f"{image_name}: square row and column must be integers")
        if not (1 <= row <= grid_size and 1 <= column <= grid_size):
            raise ScoreInputError(
                f"{image_name}: square ({row}, {column}) is outside the {grid_size}x{grid_size} grid"
            )
        position = (row, column)
        if position in by_position:
            raise ScoreInputError(f"{image_name}: duplicate square at ({row}, {column})")

        terrain = square.get("terrain")
        if not isinstance(terrain, str):
            raise ScoreInputError(f"{image_name}: square ({row}, {column}) has no terrain label")
        terrain_label = terrain.strip().lower()
        is_start = bool(square.get("is_start", False)) or terrain_label in START_LABELS
        is_empty = terrain_label in EMPTY_LABELS
        crowns = square.get("crowns")
        if type(crowns) is not int or not 0 <= crowns <= 3:
            raise ScoreInputError(
                f"{image_name}: square ({row}, {column}) crown count must be an integer from 0 to 3"
            )
        if not is_start and not is_empty and terrain not in TERRAINS:
            raise ScoreInputError(
                f"{image_name}: square ({row}, {column}) has unscorable terrain '{terrain}'"
            )
        if is_empty and crowns != 0:
            raise ScoreInputError(f"{image_name}: empty square ({row}, {column}) cannot have crowns")

        normalized = dict(square)
        normalized["terrain"] = terrain
        normalized["crowns"] = crowns
        normalized["is_start"] = is_start
        normalized["is_empty"] = is_empty
        by_position[position] = normalized
        if is_start:
            start_positions.append(position)

    if not by_position:
        raise ScoreInputError(f"{image_name}: board contains no squares")
    if len(start_positions) > 1:
        raise ScoreInputError(f"{image_name}: found more than one starting square")

    unvisited = {
        position for position, square in by_position.items()
        if not square["is_start"] and not square["is_empty"]
    }
    territories: list[dict[str, Any]] = []
    while unvisited:
        seed = min(unvisited)
        terrain = by_position[seed]["terrain"]
        component = []
        stack = [seed]
        unvisited.remove(seed)

        while stack:
            position = stack.pop()
            component.append(position)
            row, column = position
            for dr, dc in NEIGHBORS:
                neighbor = (row + dr, column + dc)
                if (neighbor in unvisited
                        and by_position[neighbor]["terrain"] == terrain):
                    unvisited.remove(neighbor)
                    stack.append(neighbor)

        component.sort()
        crown_count = sum(by_position[position]["crowns"] for position in component)
        size = len(component)
        territories.append({
            "id": len(territories) + 1,
            "terrain": terrain,
            "size": size,
            "crowns": crown_count,
            "score": size * crown_count,
            "squares": [{"row": row, "column": column} for row, column in component],
        })

    total_score = sum(territory["score"] for territory in territories)
    largest_territory = max((territory["size"] for territory in territories), default=0)
    expected_positions = {
        (row, column)
        for row in range(1, grid_size + 1)
        for column in range(1, grid_size + 1)
    }
    harmony_eligible = (
        grid_size in (5, 7)
        and set(by_position) == expected_positions
        and all(not square["is_empty"] for square in by_position.values())
    )
    center = (grid_size + 1) // 2
    middle_eligible = (
        grid_size in (5, 7)
        and bool(start_positions)
        and start_positions[0] == (center, center)
    )
    bonuses = {
        "harmony_scoring": {
            "enabled": harmony_scoring,
            "eligible": harmony_eligible,
            "points": 5 if harmony_scoring and harmony_eligible else 0,
        },
        "middle_scoring": {
            "enabled": middle_scoring,
            "eligible": middle_eligible,
            "points": 10 if middle_scoring and middle_eligible else 0,
        },
    }
    bonus_total = sum(bonus["points"] for bonus in bonuses.values())
    return {
        "image": image_name,
        "grid_size": grid_size,
        "territory_score": total_score,
        "bonuses": bonuses,
        "total_score": total_score + bonus_total,
        "largest_territory_size": largest_territory,
        "start_detected": bool(start_positions),
        "starting_square": (
            {"row": start_positions[0][0], "column": start_positions[0][1]}
            if start_positions else None
        ),
        "territories": territories,
    }


def print_score(result: dict[str, Any]) -> None:
    print(f"\n{result['image']} ({result['grid_size']}x{result['grid_size']})")
    print(f"  Territory score: {result['territory_score']} points")
    if not result["start_detected"]:
        print("  WARNING: no starting square was identified")
    for territory in result["territories"]:
        places = ", ".join(f"r{s['row']}c{s['column']}" for s in territory["squares"])
        square_word = "square" if territory["size"] == 1 else "squares"
        crown_word = "crown" if territory["crowns"] == 1 else "crowns"
        print(f"  {territory['id']:>2}. {territory['terrain']:<8} "
              f"{territory['size']} {square_word} x {territory['crowns']} {crown_word} = "
              f"{territory['score']} points [{places}]")
    print(f"  Largest territory (tie-break): {result['largest_territory_size']} squares")
    for label, bonus in result["bonuses"].items():
        if bonus["enabled"]:
            points = bonus["points"]
            if label == "harmony_scoring":
                reason = ("eligible: gap-free full grid" if bonus["eligible"]
                          else "not eligible: requires a gap-free 5x5 or 7x7 grid")
                name = "Harmony"
            else:
                reason = ("eligible: castle is centered" if bonus["eligible"]
                          else "not eligible: castle is not at the grid center")
                name = "Middle Kingdom"
            print(f"  {name} bonus: +{points} points ({reason})")
    print(f"  Total score: {result['total_score']} points")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?", default=Path("outputs/detections.json"),
                        help="Detection JSON file (default: outputs/detections.json)")
    parser.add_argument("--harmony-scoring", action="store_true",
                        help="Add 5 points for a gap-free full 5x5 or 7x7 kingdom")
    parser.add_argument("--middle-scoring", action="store_true",
                        help="Add 10 points when the castle is at the grid center")
    args = parser.parse_args()

    # TODO: move this logic to inside a "Scorer" class
    try:
        with args.input.open("r", encoding="utf-8") as input_file:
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
            try:
                print_score(score_board(board, grid_size,
                                        harmony_scoring=args.harmony_scoring,
                                        middle_scoring=args.middle_scoring))
            except ScoreInputError as exc:
                print(f"\nFAILED: {exc}")
                failed = True
        for error in document.get("errors", []):
            print(f"\nDETECTION FAILED {error.get('image', '(unnamed image)')}: "
                  f"{error.get('error', 'unknown error')}")
            failed = True
        return 1 if failed else 0
    except (OSError, json.JSONDecodeError, ScoreInputError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
