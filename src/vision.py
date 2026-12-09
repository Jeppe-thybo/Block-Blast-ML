"""Reading the Block Blast screen.

Step 1: grab the screen and find where the 8x8 board is.
Step 2: read which of the 64 cells are filled.
Step 3: read the three pieces in the hand below the board.

Run from the project root while the game is mirrored on screen:
    python -m src.vision                 # live screen
    python -m src.vision screenshot.png  # or a saved screenshot
It saves board_found.png with the detected board and grid drawn in red.
"""
import cv2
import numpy as np


def grab_screen(monitor=1):
    """Take a screenshot of one monitor and return it as an OpenCV image (BGR)."""
    import mss
    with mss.MSS() as sct:
        shot = np.array(sct.grab(sct.monitors[monitor]))   # BGRA
    return cv2.cvtColor(shot, cv2.COLOR_BGRA2BGR)


def find_board(image):
    """Find the 8x8 board in a screenshot.

    Returns (x, y, size): the board's top-left corner and its side length in pixels.
    One cell is size / 8 pixels. Raises ValueError if no believable board is visible.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    s, v = hsv[:, :, 1], hsv[:, :, 2]

    # 1. Empty cells are dark: darker than the background around the board, but not
    #    black like the bars on each side of the mirrored phone screen.
    mask = ((v > 40) & (v < 110) & (s > 100)).astype(np.uint8)

    # 2. Remove thin specks (text outlines, shadows) so they can't touch the board.
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    # 3. Empty cells and the grid lines between them form dark regions. A full row
    #    (or a glowing line being cleared) can cut the board into several pieces,
    #    so start from the largest region and add every sizeable region stacked
    #    directly above or below it, or beside it, until nothing more joins.
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        raise ValueError("no dark board region found - is the game visible?")
    order = sorted(range(1, n), key=lambda i: -stats[i, cv2.CC_STAT_AREA])
    x0, y0, w, h = stats[order[0], :4]
    x1, y1 = x0 + w, y0 + h
    min_area = 0.03 * stats[order[0], cv2.CC_STAT_AREA]
    changed = True
    while changed:
        changed = False
        side = max(x1 - x0, y1 - y0)
        for i in order[1:]:
            cx, cy, cw, ch, area = stats[i]
            if area < min_area or (x0 <= cx and cx + cw <= x1 and y0 <= cy and cy + ch <= y1):
                continue
            overlap_x = min(x1, cx + cw) - max(x0, cx)
            overlap_y = min(y1, cy + ch) - max(y0, cy)
            gap_y = max(cy - y1, y0 - (cy + ch))
            gap_x = max(cx - x1, x0 - (cx + cw))
            stacked = overlap_x > 0.5 * cw and gap_y < 0.3 * side
            beside = overlap_y > 0.5 * ch and gap_x < 0.3 * side
            if stacked or beside:
                nx0, ny0 = min(x0, cx), min(y0, cy)
                nx1, ny1 = max(x1, cx + cw), max(y1, cy + ch)
                if max(nx1 - nx0, ny1 - ny0) <= 1.1 * max(side, 1) or (nx1 - nx0) <= 1.1 * (ny1 - ny0) + 1 and (ny1 - ny0) <= 1.1 * (nx1 - nx0) + 1:
                    x0, y0, x1, y1 = nx0, ny0, nx1, ny1
                    changed = True
    w, h = x1 - x0, y1 - y0

    # 4. Sanity checks: the board is square and takes up a good part of the screen.
    if abs(w - h) > 0.05 * max(w, h):
        raise ValueError(f"no square board found (found {w}x{h} at {x0},{y0})")
    if max(w, h) < 0.15 * image.shape[0]:
        raise ValueError(f"board candidate too small ({w}x{h} at {x0},{y0})")
    return int(x0), int(y0), int((w + h) / 2)


# A cell's brightness (HSV value, 0-255) at its center: empty cells are dark brown
# (around 85), filled blocks are bright (around 160-210 in every color).
EMPTY_MAX = 110      # darker than this: empty
FILLED_MIN = 135     # brighter than this: filled
# Anything in between is "unsure": a piece being dragged over the board, a line
# being cleared, a popup on top. Such a screenshot shouldn't be trusted.


def read_board(image, board):
    """Read the 64 cells.

    Returns (bits, unsure):
      bits   - the board as a 64-bit number, bit r*8 + c set if cell (r, c) is filled,
               the same format as blockblast(board=...)
      unsure - how many cells were neither clearly empty nor clearly filled
    """
    x, y, size = board
    cell = size / 8
    half = int(cell * 0.2)            # look at the middle 40% of each cell, away from its edges
    # Only convert the board area to HSV, not the whole screen: much faster.
    v = cv2.cvtColor(image[y:y + size, x:x + size], cv2.COLOR_BGR2HSV)[:, :, 2]

    bits, unsure = 0, 0
    for r in range(8):
        for c in range(8):
            cx = int((c + 0.5) * cell)
            cy = int((r + 0.5) * cell)
            brightness = v[cy - half:cy + half, cx - half:cx + half].mean()
            if brightness >= FILLED_MIN:
                bits |= 1 << (r * 8 + c)
            elif brightness > EMPTY_MAX:
                unsure += 1
    return bits, unsure


# The pieces in the hand are drawn smaller than the board: one hand cell is
# about 0.44 of a board cell (measured on screenshots of the game).
HAND_CELL_RATIO = 0.44
UNKNOWN = -1          # read_hand: a piece is there, but its shape isn't in Pieces


def read_hand(image, board):
    """Read the pieces waiting below the board.

    Returns a list of three entries, one per slot from left to right:
      the piece as a bitmask (same format as the Pieces dict),
      None for an empty slot (already played, or being dragged right now),
      UNKNOWN for something that is there but doesn't match any piece in Pieces.
    """
    from src.game import Pieces
    known = set(Pieces.values())

    x, y, size = board
    hand_cell = size / 8 * HAND_CELL_RATIO

    # The hand sits in a band just below the board; each piece gets a third of its width.
    top = y + size + int(0.04 * size)
    bottom = y + size + int(0.5 * size)
    band = image[top:bottom, x:x + size].astype(int)

    # Pieces stand out from the brown background in any color: mark every pixel
    # whose color is far from the band's most common color.
    background = np.median(band.reshape(-1, 3), axis=0)
    differs = (np.abs(band - background).sum(axis=2) > 60).astype(np.uint8)
    differs = cv2.morphologyEx(differs, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    hand = []
    for slot in range(3):
        left, right = int(slot * size / 3), int((slot + 1) * size / 3)
        ys, xs = np.nonzero(differs[:, left:right])
        if len(xs) < (hand_cell ** 2) / 2:            # nothing there
            hand.append(None)
            continue
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        cols = max(1, round((x1 - x0) / hand_cell))
        rows = max(1, round((y1 - y0) / hand_cell))
        if rows > 5 or cols > 5:                     # too big to be a piece
            hand.append(UNKNOWN)
            continue

        # Check the middle of every cell in the piece's bounding box.
        piece = 0
        cw, ch = (x1 - x0) / cols, (y1 - y0) / rows
        for r in range(rows):
            for c in range(cols):
                cx = left + int(x0 + (c + 0.5) * cw)
                cy = int(y0 + (r + 0.5) * ch)
                patch = differs[max(cy - 2, 0):cy + 3, max(cx - 2, 0):cx + 3]
                if patch.size and patch.mean() > 0.5:
                    piece |= 1 << (r * 8 + c)
        hand.append(piece if piece in known else UNKNOWN)
    return hand


def piece_name(piece):
    """The Pieces dict name of a piece bitmask, for printing."""
    from src.game import Pieces
    if piece is None:
        return "empty"
    for name, value in Pieces.items():
        if value == piece:
            return name
    return "unknown"


def board_to_text(bits):
    """The board as 8 lines of # (filled) and . (empty), for printing."""
    return "\n".join("".join("#" if (bits >> (r * 8 + c)) & 1 else "." for c in range(8))
                     for r in range(8))


def draw_board_grid(image, board):
    """Return a copy of the image with the detected board and its 8x8 grid drawn in red."""
    x, y, size = board
    out = image.copy()
    cell = size / 8
    cv2.rectangle(out, (x, y), (x + size, y + size), (0, 0, 255), 3)
    for i in range(1, 8):
        cv2.line(out, (int(x + i * cell), y), (int(x + i * cell), y + size), (0, 0, 255), 1)
        cv2.line(out, (x, int(y + i * cell)), (x + size, int(y + i * cell)), (0, 0, 255), 1)
    return out


if __name__ == "__main__":
    import sys
    image = cv2.imread(sys.argv[1]) if len(sys.argv) > 1 else grab_screen()
    board = find_board(image)
    x, y, size = board
    print(f"board at x={x}, y={y}, size={size}px, one cell = {size / 8:.1f}px")
    cv2.imwrite("board_found.png", draw_board_grid(image, board))
    print("saved board_found.png")

    bits, unsure = read_board(image, board)
    print(board_to_text(bits))
    print(f"board number: {bits}   unsure cells: {unsure}")

    hand = read_hand(image, board)
    print("hand:", [piece_name(p) if p is not None else None for p in hand])