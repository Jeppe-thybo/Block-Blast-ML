"""Live Block Blast overlay (Windows): draws the suggested moves directly on top of the game.

Run from the project root while the game is mirrored on your main monitor:
    python -m src.overlay --model models/cnn_run3.pt --beam 16

A see-through, click-through window covers the screen. When a new hand appears it
outlines where to put the next piece, numbered 1, 2 or 3, right on the mirrored board.
After you place it, the next one appears. Press Ctrl+C in the terminal to stop.
"""
import argparse
import ctypes
import time
import tkinter as tk

from src.game import blockblast
from src.assistant import load_evaluator, save_unknown
from src.search import best_move_sequence
from src.vision import grab_screen, find_board, read_board, read_hand, piece_name, UNKNOWN

MOVE_COLORS = ["#ff9f1a", "#2ecc71", "#c56cf0"]   # 1st, 2nd, 3rd placement
SEE_THROUGH = "#ff00fe"                             # this exact color becomes invisible


def make_dpi_aware():
    """Make Windows report real pixels, so the overlay lines up with the screenshots
    even when display scaling (125%, 150% ...) is on. Must run before Tk starts."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def make_click_through(root):
    """Let mouse clicks pass through the overlay to whatever is under it, and keep
    the overlay out of screenshots so it never disturbs the board reading."""
    hwnd = ctypes.windll.user32.GetParent(root.winfo_id())
    GWL_EXSTYLE, WS_EX_LAYERED, WS_EX_TRANSPARENT = -20, 0x80000, 0x20
    style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
    ctypes.windll.user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style | WS_EX_LAYERED | WS_EX_TRANSPARENT)
    WDA_EXCLUDEFROMCAPTURE = 0x11                   # Windows 10 (2004) and newer
    ctypes.windll.user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)


class Overlay:
    def __init__(self, evaluate, beam_width, poll_ms=100):
        self.evaluate, self.beam_width, self.poll_ms = evaluate, beam_width, poll_ms

        import mss
        with mss.MSS() as sct:
            mon = sct.monitors[1]                   # the screen grab_screen() captures
        self.root = tk.Tk()
        self.root.overrideredirect(True)            # no title bar or border
        self.root.geometry(f"{mon['width']}x{mon['height']}+{mon['left']}+{mon['top']}")
        self.root.attributes("-topmost", True)
        self.root.attributes("-transparentcolor", SEE_THROUGH)
        self.canvas = tk.Canvas(self.root, bg=SEE_THROUGH, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.root.update_idletasks()
        make_click_through(self.root)

        self.board_pos = None
        self.frame = 0
        self.logged_unknown = None
        self.last_reading = None
        self.handled = None        # the (board, hand) we already planned for
        self.plan = None           # list of (move, board before it) for the current hand
        self.expected = None       # board, combo, misses predicted after the whole plan
        self.note = ""

    # ------------------------------------------------------------ drawing

    def draw_move(self, step, move, note=""):
        """Outline one placement on the real board. Only cell edges and a corner number
        are drawn, so the middle of every cell (what read_board looks at) stays clear."""
        self.canvas.delete("move")
        x, y, size = self.board_pos
        cell = size / 8
        if note:
            self.canvas.create_text(x + size / 2, y - 0.35 * cell, text=note, fill="white", tags="move",
                                    font=("Segoe UI", max(10, int(cell * 0.28)), "bold"))
        if move is None:
            return
        piece, (row, col) = move
        mask = piece << (row * 8 + col)
        color, edge = MOVE_COLORS[step], max(3, int(cell * 0.1))
        for i in range(64):
            if (mask >> i) & 1:
                r, c = divmod(i, 8)
                x0, y0 = x + c * cell, y + r * cell
                self.canvas.create_rectangle(x0 + edge / 2, y0 + edge / 2, x0 + cell - edge / 2,
                                             y0 + cell - edge / 2, outline=color, width=edge, tags="move")
                self.canvas.create_text(x0 + cell * 0.22, y0 + cell * 0.24, text=str(step + 1), tags="move",
                                        fill=color, font=("Segoe UI", max(8, int(cell * 0.22)), "bold"))

    # ------------------------------------------------------------ main loop

    def tick(self):
        try:
            self.update()
        finally:
            self.root.after(self.poll_ms, self.tick)

    def locate_board(self, image):
        """Look for the board at the start and then every 2 seconds, so a wrong first
        guess or a moved window corrects itself. A frame where the board can't be
        found (a big animation on top of it) just keeps the last good position."""
        if self.board_pos is not None and self.frame % 20:
            return
        try:
            found = find_board(image)
        except ValueError:
            return
        if self.board_pos is None or max(abs(a - b) for a, b in zip(found, self.board_pos)) > 8:
            self.board_pos = found
            print("board found at", found)
            self.draw_status()

    def draw_status(self):
        """A small label above the board, so you can see the overlay is running."""
        self.canvas.delete("status")
        if self.board_pos:
            x, y, size = self.board_pos
            self.canvas.create_text(x, y - 0.12 * size, text="assistant on", anchor="w", tags="status",
                                    fill="#2ecc71", font=("Segoe UI", max(9, int(size * 0.03)), "bold"))

    def update(self):
        self.frame += 1
        image = grab_screen()
        self.locate_board(image)
        if self.board_pos is None:
            return
        bits, unsure = read_board(image, self.board_pos)
        hand = read_hand(image, self.board_pos)

        reading = (bits, tuple(hand))
        stable = reading == self.last_reading
        self.last_reading = reading
        if unsure or not stable:
            return
        if UNKNOWN in hand and reading != self.logged_unknown:
            self.logged_unknown = reading            # a steady, unrecognized shape: save it once
            save_unknown(image, hand)

        # A new full hand: plan the three moves.
        if all(p is not None and p != UNKNOWN for p in hand) and reading != self.handled:
            self.handled = reading
            self.make_plan(bits, hand)

        # Show the first planned move that is not on the board yet.
        if self.plan:
            for step, (move, before) in enumerate(self.plan):
                if bits == before:
                    self.draw_move(step, move, self.note)
                    return
            if bits == self.expected[0]:
                self.canvas.delete("move")          # all three placed as planned
                self.plan = None
            # Otherwise the board differs from the plan (a piece went elsewhere):
            # keep showing the last advice until the next hand arrives.

    def make_plan(self, bits, hand):
        if self.expected and self.expected[0] == bits:
            combo, misses = self.expected[1], self.expected[2]
        else:
            combo, misses = 0, 0
        game = blockblast(board=bits, combo=combo, misses=misses)

        t = time.time()
        moves = best_move_sequence(game, list(hand), self.evaluate, self.beam_width)
        think = time.time() - t

        plan, g = [], game.copy_game()
        for move in moves:
            plan.append((move, g.board))
            g.play_move(*move)
        gained = g.global_score - game.global_score
        self.plan = plan
        self.expected = (g.board, g.combo, g.misses)
        if len(moves) < len(hand):
            self.note = "No way to place all three - game over"
        else:
            self.note = f"+{gained} points   combo {g.combo}"
        print(", ".join(piece_name(p) for p, _ in moves), f"-> +{gained} points ({think:.1f}s)")

    def run(self):
        self.tick()
        self.root.mainloop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", help="trained network; leave out to use the simple bot")
    parser.add_argument("--beam", type=int, default=16)
    args = parser.parse_args()
    make_dpi_aware()
    Overlay(load_evaluator(args.model), args.beam).run()