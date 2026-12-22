import unittest

from detect_squares import Position, SquareResult
from score_squares import ScoreInputError, SquareScorer, json_to_SquareResult


class ScoreBoardTests(unittest.TestCase):
    def test_json_input_rejects_non_scoring_terrain_names(self):
        board = {
            "grid_size": 2,
            "squares": [
                {
                    "position": {"row": 1, "column": 1},
                    "terrain": "Unknown",
                    "crowns": 0,
                }
            ],
        }

        with self.assertRaisesRegex(ScoreInputError, "unscorable terrain 'Unknown'"):
            json_to_SquareResult(board)

    def test_scores_only_connected_territories(self):
        squares = [
            SquareResult(Position(1, 1), "Castle", 0, is_start=True),
            SquareResult(Position(1, 2), "Forest", 1),
            SquareResult(Position(1, 3), "Forest", 2),
            SquareResult(Position(2, 3), "Forest", 3),
            SquareResult(Position(2, 1), "Water", 1),
        ]

        result = SquareScorer().score_board("test", 3, squares)

        self.assertEqual(result.territory_score, 19)
        self.assertEqual(result.total_score, 19)
        self.assertEqual(result.largest_territory_size, 3)
        self.assertEqual(result.starting_square, Position(1, 1))
        self.assertTrue(result.start_detected)
        self.assertEqual(
            [(territory.terrain, territory.size, territory.crowns, territory.score)
             for territory in result.territories],
            [
                ("Forest", 3, 6, 18),
                ("Water", 1, 1, 1),
            ],
        )

    def test_diagonal_squares_are_separate_territories(self):
        squares = [
            SquareResult(Position(1, 1), "Castle", 0, is_start=True),
            SquareResult(Position(1, 2), "Forest", 1),
            SquareResult(Position(2, 1), "Forest", 2),
        ]

        result = SquareScorer().score_board("diagonal", 2, squares)

        self.assertEqual(len(result.territories), 2)
        self.assertEqual(
            [(territory.size, territory.crowns, territory.score)
             for territory in result.territories],
            [(1, 1, 1), (1, 2, 2)],
        )

    def test_empty_squares_are_excluded_from_territories(self):
        squares = [
            SquareResult(Position(1, 1), "Castle", 0, is_start=True),
            SquareResult(Position(1, 2), "Empty", 0, is_empty=True),
            SquareResult(Position(2, 1), "Meadow", 2),
        ]

        result = SquareScorer().score_board("empty", 2, squares)

        self.assertEqual(result.territory_score, 2)
        self.assertEqual(len(result.territories), 1)
        self.assertEqual(result.territories[0].terrain, "Meadow")

    def test_harmony_bonus_requires_gap_free_full_grid(self):
        squares = [
            SquareResult(Position(row, column), "Meadow", 0,
                         is_start=(row == 3 and column == 3))
            for row in range(1, 6)
            for column in range(1, 6)
        ]

        result = SquareScorer(harmony_scoring=True, middle_scoring=True).score_board(
            "full-grid", 5, squares
        )

        self.assertTrue(result.bonuses["harmony_scoring"].eligible)
        self.assertTrue(result.bonuses["harmony_scoring"].enabled)
        self.assertEqual(result.bonuses["harmony_scoring"].points, 5)
        self.assertTrue(result.bonuses["middle_scoring"].eligible)
        self.assertEqual(result.bonuses["middle_scoring"].points, 10)
        self.assertEqual(result.total_score, 15)

    def test_harmony_bonus_is_disabled_for_grid_with_gap(self):
        squares = [
            SquareResult(Position(row, column), "Meadow", 0,
                         is_start=(row == 3 and column == 3),
                         is_empty=(row == 1 and column == 1))
            for row in range(1, 6)
            for column in range(1, 6)
        ]

        result = SquareScorer(harmony_scoring=True).score_board("gap-grid", 5, squares)

        harmony = result.bonuses["harmony_scoring"]
        self.assertTrue(harmony.enabled)
        self.assertFalse(harmony.eligible)
        self.assertEqual(harmony.points, 0)

    def test_middle_bonus_requires_centered_start(self):
        squares = [
            SquareResult(Position(1, 1), "Castle", 0, is_start=True),
            SquareResult(Position(1, 2), "Meadow", 0),
        ]

        result = SquareScorer(middle_scoring=True).score_board("off-center", 5, squares)

        middle = result.bonuses["middle_scoring"]
        self.assertTrue(middle.enabled)
        self.assertFalse(middle.eligible)
        self.assertEqual(middle.points, 0)

    def test_duplicate_square_position_is_rejected(self):
        squares = [
            SquareResult(Position(1, 1), "Castle", 0, is_start=True),
            SquareResult(Position(1, 1), "Forest", 1),
        ]

        with self.assertRaisesRegex(ScoreInputError, "duplicate square"):
            SquareScorer().score_board("duplicate", 2, squares)

    def test_board_without_start_is_rejected(self):
        squares = [SquareResult(Position(1, 1), "Forest", 1)]

        with self.assertRaisesRegex(ScoreInputError, "no Castle"):
            SquareScorer().score_board("no-start", 2, squares)

    def test_multiple_starts_are_rejected(self):
        squares = [
            SquareResult(Position(1, 1), "Castle", 0, is_start=True),
            SquareResult(Position(2, 2), "Castle", 0, is_start=True),
        ]

        with self.assertRaisesRegex(ScoreInputError, "more than one Castle"):
            SquareScorer().score_board("two-starts", 2, squares)


if __name__ == "__main__":
    unittest.main()
