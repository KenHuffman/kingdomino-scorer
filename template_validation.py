import re
from collections.abc import Mapping

from detect_squares import Position, SquareResult, TerrainType
from terrain_templatelibrary import TemplateMatch


_TEMPLATE_FILENAME = re.compile(
    r"^square(?P<number>\d+)(?P<side>[ab])-.+\.png$",
    re.IGNORECASE,
)


def parse_domino_template(template_filename: str) -> tuple[int, str] | None:
    match = _TEMPLATE_FILENAME.match(template_filename)
    if match is None:
        return None
    return int(match.group("number")), match.group("side").lower()


def get_invalid_domino_positions(
    template_matches: Mapping[Position, TemplateMatch],
    grid_size: int,
) -> dict[Position, str]:
    dominos: dict[int, dict[str, list[tuple[Position, TemplateMatch]]]] = {}
    for position, template_match in template_matches.items():
        parsed = parse_domino_template(template_match.template_filename)
        if parsed is None:
            continue
        domino_number, side = parsed
        dominos.setdefault(domino_number, {"a": [], "b": []})
        dominos[domino_number][side].append((position, template_match))

    invalid: dict[Position, str] = {}
    for domino_number, halves in dominos.items():
        a_halves = halves["a"]
        b_halves = halves["b"]
        if len(a_halves) + len(b_halves) == 0:
            continue
        if len(a_halves) != 1 or len(b_halves) != 1:
            reason = (
                f"Domino {domino_number} must have exactly one a square "
                f"and one b square; found {len(a_halves)} a and "
                f"{len(b_halves)} b"
            )
            for position, _ in a_halves:
                invalid[position] = reason
            for position, _ in b_halves:
                invalid[position] = reason
            continue

        a_position, a_match = a_halves[0]
        b_position, b_match = b_halves[0]
        if a_match.rotation_degrees != b_match.rotation_degrees:
            reason = (
                f"Domino {domino_number} halves have different rotations: "
                f"a={a_match.rotation_degrees}, b={b_match.rotation_degrees}"
            )
            invalid[a_position] = reason
            invalid[b_position] = reason
            continue
        if not 1 <= a_position.row <= grid_size:
            invalid[a_position] = (
                f"Domino {domino_number} a square is outside the grid"
            )
            continue
        if not 1 <= b_position.row <= grid_size:
            invalid[b_position] = (
                f"Domino {domino_number} b square is outside the grid"
            )
            continue
        if not 1 <= a_position.column <= grid_size:
            invalid[a_position] = (
                f"Domino {domino_number} a square is outside the grid"
            )
            continue
        if not 1 <= b_position.column <= grid_size:
            invalid[b_position] = (
                f"Domino {domino_number} b square is outside the grid"
            )
            continue

        expected = {
            0: (a_position.row, a_position.column + 1),
            90: (a_position.row - 1, a_position.column),
            180: (a_position.row, a_position.column - 1),
            270: (a_position.row + 1, a_position.column),
        }
        expected_position = expected.get(a_match.rotation_degrees)
        if expected_position is None:
            reason = (
                f"Domino {domino_number} has unsupported rotation "
                f"{a_match.rotation_degrees}"
            )
            invalid[a_position] = reason
            invalid[b_position] = reason
        elif expected_position != (b_position.row, b_position.column):
            reason = (
                f"Domino {domino_number} halves are not adjacent for "
                f"rotation {a_match.rotation_degrees}; expected "
                f"b at ({expected_position[0]},{expected_position[1]}), "
                f"found ({b_position.row},{b_position.column})"
            )
            invalid[a_position] = reason
            invalid[b_position] = reason

    return invalid


def validate_template_matches(
    template_matches: Mapping[Position, TemplateMatch],
    grid_size: int,
) -> bool:
    return not get_invalid_domino_positions(template_matches, grid_size)


def apply_template_validation(
    template_matches: dict[Position, TemplateMatch],
    results: list[SquareResult],
    grid_size: int,
) -> dict[Position, str]:
    invalid = get_invalid_domino_positions(template_matches, grid_size)
    for position in invalid:
        template_matches.pop(position, None)
        for result in results:
            if result.position == position:
                result.terrain = TerrainType.EMPTY
                result.crowns = 0
                result.is_empty = True
                break
    return invalid
