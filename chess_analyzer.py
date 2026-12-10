
import chess
import chess.engine

STOCKFISH_PATH = "engines/stockfish.exe"

def analyze_position(fen, depth=15):
    board = chess.Board(fen)

    engine = chess.engine.SimpleEngine.popen_uci(
        STOCKFISH_PATH
    )

    try:
        result = engine.analyse(
            board,
            chess.engine.Limit(depth=depth)
        )

        best_move = result["pv"][0]
        score = result["score"].white()

        return {
            "best_move": board.san(best_move),
            "best_move_uci": best_move.uci(),
            "evaluation": str(score),
            "depth": result["depth"],
            "position": fen
        }

    finally:
        engine.quit()


if __name__ == "__main__":
    starting_position = chess.STARTING_FEN

    result = analyze_position(starting_position)

    print("Best move:", result["best_move"])
    print("Evaluation:", result["evaluation"])
    print("Depth:", result["depth"])
