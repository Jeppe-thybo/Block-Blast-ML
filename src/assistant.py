"""Live Block Blast assistant: watches the mirrored game and suggests where to put the pieces.

Run from the project root while the game is mirrored on screen:
    python -m src.assistant --model models/cnn_run3.pt --beam 16

It never touches the game. A window shows three boards side by side: the
board before each move, with the piece to place there highlighted and numbered.
"""
import argparse
import time

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from src.game import blockblast
from src.search import best_move_sequence, simple_evaluate
import os
import cv2
from src.vision import grab_screen, find_board, read_board, read_hand, piece_name, UNKNOWN

MOVE_COLORS = ["#f39c12", "#27ae60", "#8e44ad"]   # 1st, 2nd, 3rd placement


def load_evaluator(model_path):
    if model_path is None:
        return simple_evaluate
    import torch
    from src.network import BoardCNN
    from src.train import cnn_evaluator
    model = BoardCNN()
    model.load_state_dict(torch.load(model_path))
    return cnn_evaluator(model)


def draw_step(ax, bits, move, step):
    """One panel: the board just before this move, with the piece to place highlighted."""
    ax.clear()
    ax.set_xlim(0, 8)
    ax.set_ylim(8, 0)                      # row 0 at the top, like the game
    ax.set_aspect("equal")
    ax.axis("off")
    for r in range(8):
        for c in range(8):
            filled = (bits >> (r * 8 + c)) & 1
            ax.add_patch(Rectangle((c, r), 1, 1, facecolor="#4a7fb5" if filled else "white",
                                   edgecolor="black", linewidth=1))
    if move is None:
        return
    piece, (row, col) = move
    mask = piece << (row * 8 + col)
    for i in range(64):
        if (mask >> i) & 1:
            r, c = divmod(i, 8)
            ax.add_patch(Rectangle((c, r), 1, 1, facecolor=MOVE_COLORS[step], edgecolor="black", linewidth=2))
            ax.text(c + 0.5, r + 0.55, str(step + 1), ha="center", va="center",
                    fontsize=14, fontweight="bold", color="white")
    ax.set_title(f"Step {step + 1}", fontsize=12)


def draw_suggestion(axes, game, moves, note):
    """Three panels, one per move: each shows the board as it will look right
    before that move (earlier pieces placed and their lines cleared)."""
    g = game.copy_game()
    for step, ax in enumerate(axes):
        move = moves[step] if step < len(moves) else None
        draw_step(ax, g.board, move, step)
        if move is not None:
            g.play_move(*move)
    axes[0].figure.suptitle(note, fontsize=12)


def save_unknown(image, hand):
    """A piece was seen that isn't in Pieces: save the screenshot so we can add it."""
    os.makedirs("debug", exist_ok=True)
    path = f"debug/unknown_piece_{int(time.time() * 1000)}.png"
    cv2.imwrite(path, image)
    print("unrecognized piece in hand", [piece_name(p) for p in hand], "- saved", path)


def run(model_path, beam_width, poll=0.1):
    evaluate = load_evaluator(model_path)
    plt.ion()
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
    fig.canvas.manager.set_window_title("Block Blast assistant")
    draw_suggestion(axes, blockblast(), [], "Waiting for a new hand...")
    plt.pause(0.1)

    board_pos = None
    frame = 0
    logged_unknown = None
    last_reading = None        # the previous screenshot's (board, hand)
    handled = None             # the (board, hand) we already gave advice for
    expected = None            # board, combo, misses we predict after our advice is played

    while plt.fignum_exists(fig.number):
        frame += 1
        image = grab_screen()
        # Look for the board at the start and every 2 seconds after, so a wrong first
        # guess or a moved window corrects itself. If the board is hidden by an
        # animation, keep the last good position.
        if board_pos is None or frame % 20 == 0:
            try:
                found = find_board(image)
                if board_pos is None or max(abs(a - b) for a, b in zip(found, board_pos)) > 8:
                    board_pos = found
                    print("board found at", board_pos)
            except ValueError:
                pass
        if board_pos is None:
            plt.pause(poll)
            continue
        bits, unsure = read_board(image, board_pos)
        hand = read_hand(image, board_pos)

        reading = (bits, tuple(hand))
        stable = reading == last_reading           # the same in two screenshots in a row
        last_reading = reading
        if unsure == 0 and stable and UNKNOWN in hand and reading != logged_unknown:
            logged_unknown = reading               # a steady, unrecognized shape: save it once
            save_unknown(image, hand)
        new_hand = unsure == 0 and all(p is not None and p != UNKNOWN for p in hand)

        if new_hand and stable and reading != handled:
            # The game doesn't show combo and misses, so carry over our own prediction
            # if the board is what we expected after the last advice, else assume 0.
            if expected and expected[0] == bits:
                combo, misses = expected[1], expected[2]
            else:
                combo, misses = 0, 0
            game = blockblast(board=bits, combo=combo, misses=misses)

            t = time.time()
            moves = best_move_sequence(game, list(hand), evaluate, beam_width)
            think = time.time() - t

            after = game.copy_game()
            for piece, pos in moves:
                after.play_move(piece, pos)
            gained = after.global_score - game.global_score
            expected = (after.board, after.combo, after.misses)
            handled = reading

            names = ", ".join(piece_name(p) for p, _ in moves)
            if len(moves) < len(hand):
                note = "No way to place all three pieces - game over"
            else:
                note = f"Play in order 1, 2, 3   (+{gained} points, combo {after.combo})"
            print(f"{names}  ->  +{gained} points   ({think:.1f}s)")
            draw_suggestion(axes, game, moves, note)

        plt.pause(poll)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", help="trained network; leave out to use the simple bot")
    parser.add_argument("--beam", type=int, default=16)
    args = parser.parse_args()
    run(args.model, args.beam)