"""AI Chess Coach for Pydroid 3. Analyses FINISHED games only."""
import io, os, math, glob, shutil, threading
import numpy as np
from PIL import Image
import chess, chess.engine, chess.pgn
from kivy.app import App
from kivy.clock import Clock
from kivy.core.clipboard import Clipboard
from kivy.core.text import Label as CoreLabel
from kivy.core.window import Window
from kivy.graphics import Color, Rectangle, RoundedRectangle, Line, Triangle
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.label import Label
from kivy.uix.scrollview import ScrollView
from kivy.uix.textinput import TextInput
from kivy.uix.widget import Widget

FOLDER = "/storage/emulated/0/Download/ChessCoach"
TEMPLATES = os.path.join(os.path.expanduser("~"), "templates.npz")
VALUE = {1: 100, 2: 320, 3: 330, 4: 500, 5: 900, 6: 0}

# ---------------- 1. SCREEN RECOGNITION ----------------
def load_image(path):
    """Return the picture as an RGB array, or None if it cannot be opened."""
    try:
        return np.array(Image.open(path).convert("RGB"))
    except OSError:
        return None

def resize(img, w, h):
    return np.array(Image.fromarray(img).resize((w, h), Image.BILINEAR))

def find_board(img):
    """Find the square area that looks most like a checkerboard."""
    scale = 320 / img.shape[1]
    small = resize(img, 320, int(img.shape[0] * scale))
    lab = small.astype(np.float32)
    H, W = lab.shape[:2]
    light = np.indices((8, 8)).sum(0) % 2 == 0
    best = (-1e9, 0, 0, 0)
    for size in range(min(W, H), int(min(W, H) * 0.88), -4):
        s = size / 8
        offs = (np.arange(8)[:, None] * s + np.array([.1, .9]) * s).ravel().astype(int)
        for x in sorted({0, (W - size) // 2, W - size}):
            for y in range(0, H - size + 1, 2):
                p = lab[np.ix_(y + offs, x + offs)].reshape(8, 2, 8, 2, 3)
                c = np.median(p.transpose(0, 2, 1, 3, 4).reshape(8, 8, 4, 3), axis=2)
                a, b = c[light], c[~light]
                score = np.linalg.norm(a.mean(0) - b.mean(0)) - a.std(0).mean() - b.std(0).mean()
                if score > best[0]:
                    best = (score, x, y, size)
    score, x, y, size = best
    if score < 8:
        raise ValueError("No chessboard found. Use a clear, full screenshot.")
    x, y, size = [int(v / scale) for v in (x, y, size)]
    return img[y:y + size, x:x + size]

def squares(img):
    """64 squares, top-left first, with the background colour removed."""
    board = resize(find_board(img), 512, 512)
    out = []
    for r in range(8):
        for c in range(8):
            sq = board[r*64:r*64+64, c*64:c*64+64].astype(np.float32)
            sq = sq[5:59, 5:59]
            corners = np.concatenate([sq[:5, :5], sq[:5, -5:], sq[-5:, :5], sq[-5:, -5:]])
            bg = np.median(corners.reshape(-1, 3), axis=0)
            mask = np.linalg.norm(sq - bg, axis=2) > 35
            mask[:12, :12] = mask[-12:, -12:] = False  # coordinate letters
            gray = sq @ np.array([.299, .587, .114], dtype=np.float32)
            out.append((np.where(mask, gray, 128.0), mask.mean()))
    return out

def is_flipped(sq):
    """True when Black is at the bottom (start position only)."""
    def bright(part):
        v = [f[f != 128].mean() for f, m in part if m > .08]
        return np.mean(v) if v else 0
    return bright(sq[48:]) < bright(sq[:16])

def calibrate(path):
    """Learn your theme from a screenshot of the STARTING position."""
    img = load_image(path)
    if img is None:
        raise ValueError("Cannot open image: " + path)
    sq = squares(img)
    flip = is_flipped(sq)
    start = chess.Board()
    names, feats = [], []
    for i, (f, fill) in enumerate(sq):
        piece = start.piece_at(index_to_square(i, flip))
        if piece:
            names.append(piece.symbol())
            feats.append(f)
    np.savez(TEMPLATES, names=np.array(names), feats=np.array(feats))

def index_to_square(i, flip):
    r, c = divmod(i, 8)
    return chess.square(7 - c, r) if flip else chess.square(c, 7 - r)

def read_board(img, flip):
    if not os.path.exists(TEMPLATES):
        raise ValueError("Calibrate first with a start-position screenshot.")
    data = np.load(TEMPLATES)
    board = chess.Board(None)
    for i, (f, fill) in enumerate(squares(img)):
        if fill < .06:
            continue
        errors = np.abs(data["feats"] - f).mean(axis=(1, 2))
        k = int(errors.argmin())
        if errors[k] > 40:
            raise ValueError("Unclear piece. Recalibrate with this theme.")
        board.set_piece_at(index_to_square(i, flip),
                           chess.Piece.from_symbol(str(data["names"][k])))
    return board

def frames(folder):
    """Screenshots from a folder, oldest first."""
    files = [f for f in glob.glob(folder + "/*")
             if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    for f in sorted(files, key=os.path.getmtime):
        img = load_image(f)
        if img is not None:
            yield img

def moves_from_images(path, flip):
    board, moves = chess.Board(), []
    for img in frames(path):
        try:
            seen = read_board(img, flip).board_fen()
        except ValueError:
            continue
        if seen == board.board_fen():
            continue
        for move in list(board.legal_moves):
            board.push(move)
            if board.board_fen() == seen:
                moves.append(move)
                break
            board.pop()
    if not moves:
        raise ValueError("No moves detected. Start from the opening position, "
                         "one image per half-move, or paste the PGN.")
    return moves

# ---------------- 2. ENGINE ----------------
class Engine:
    def __init__(self):
        self.sf = None
        self.name = "Basic engine (weak: ratings are rough)"
        source = os.path.join(FOLDER, "stockfish")
        try:
            target = os.path.join(os.path.expanduser("~"), "stockfish")
            if os.path.exists(source):
                shutil.copy(source, target)
                os.chmod(target, 0o755)
            self.sf = chess.engine.SimpleEngine.popen_uci(target)
            self.name = "Stockfish"
        except Exception as e:
            self.error = str(e)

    def analyse(self, board):
        """Return (centipawns from White's view, best move)."""
        if board.is_checkmate():
            return (-3000 if board.turn else 3000), None
        if board.is_game_over():
            return 0, None
        if self.sf:
            info = self.sf.analyse(board, chess.engine.Limit(time=0.4))
            return info["score"].white().score(mate_score=3000), info["pv"][0]
        best, alpha = None, -10000
        for m in board.legal_moves:
            board.push(m)
            score = -self.search(board, 1, -10000, -alpha)
            board.pop()
            if score > alpha:
                alpha, best = score, m
        return (alpha if board.turn else -alpha), best

    def search(self, b, depth, alpha, beta):
        if b.is_checkmate():
            return -3000
        if depth <= 0:
            score = sum(VALUE[p.piece_type] * (1 if p.color == b.turn else -1)
                        for p in b.piece_map().values())
            if score >= beta:
                return score
            alpha = max(alpha, score)
            moves = b.generate_legal_captures()
        else:
            moves = b.legal_moves
        for m in moves:
            b.push(m)
            score = -self.search(b, depth - 1, -beta, -alpha)
            b.pop()
            if score >= beta:
                return score
            alpha = max(alpha, score)
        return alpha

# ---------------- 3. COACH ----------------
def win_chance(cp):
    return 100 / (1 + math.exp(-0.00368 * cp))

def review(engine, board, move):
    mover = board.turn
    sign = 1 if mover else -1
    before, best = engine.analyse(board)
    san, best_san = board.san(move), board.san(best)
    captured = board.piece_at(move.to_square)
    piece = board.piece_at(move.from_square)
    phase_material = sum(VALUE[p.piece_type] for p in board.piece_map().values()
                         if p.piece_type != 1)
    number = board.fullmove_number
    after_board = board.copy()
    after_board.push(move)
    after, reply = engine.analyse(after_board)
    best_reply = reply
    if move != best:
        best_board = board.copy()
        best_board.push(best)
        best_reply = engine.analyse(best_board)[1]
    reason = explain(board, best, best_reply)
    loss = 0 if move == best else max(0, (before - after) * sign)
    gain = VALUE[captured.piece_type] if captured else 0
    sacrifice = (piece.piece_type != 1 and after_board.is_attacked_by(not mover, move.to_square)
                 and VALUE[piece.piece_type] - gain >= 200)
    if sacrifice and loss <= 10 and after * sign > -50 and before * sign < 500:
        rating = "Brilliant"
    elif move == best:
        rating = "Best"
    else:
        rating = next((n for n, limit in [("Excellent", 20), ("Good", 50),
                      ("Inaccuracy", 100), ("Mistake", 250)] if loss <= limit), "Blunder")
    threat, why, tactical = "None found.", "", False
    if reply:
        r = after_board.san(reply)
        if loss > 50:
            threat = "Your opponent can answer with " + r + "."
            tactical = loss >= 150 and (after_board.is_capture(reply) or after_board.gives_check(reply))
            victim = after_board.piece_at(reply.to_square)
            if victim:
                why = " It lets them capture your %s." % chess.piece_name(victim.piece_type)
    missed = before * sign >= 200 and after * sign < 100
    if rating in ("Brilliant", "Best"):
        text = "Great. This was the strongest choice found."
        if rating == "Brilliant":
            text = "Great sacrifice! You gave up material and kept a good position."
    elif loss <= 50:
        text = "A sound move. The blue arrow is slightly stronger."
    else:
        text = "This made your position worse by about %.1f pawns.%s" % (min(loss, 1000) / 100, why)
    if missed:
        text += " You missed a winning chance."
    if tactical:
        text += " Tactical mistake: check all checks and captures first."
    accuracy = 103.17 * math.exp(-0.04354 * max(0, (win_chance(before*sign) - win_chance(after*sign)))) - 3.17
    phase = "Endgame" if phase_material <= 2600 else "Opening" if number <= 10 else "Middlegame"
    return dict(number=number, color=mover, move=san, rating=rating, best=best_san,
                loss=loss, before=before, after=after, threat=threat, text=text,
                accuracy=min(100, max(0, accuracy)), phase=phase, missed=missed,
                tactical=tactical, fen=board.fen(), played=move, best_move=best, reason=reason)

def explain(board, move, reply):
    """Plain-English reasons why a move is strong."""
    me = board.turn
    piece = board.piece_at(move.from_square)
    name = chess.piece_name(piece.piece_type)
    victim = board.piece_at(move.to_square)
    after = board.copy()
    after.push(move)
    if after.is_checkmate():
        return "It is checkmate. The game ends at once."
    why = []
    if victim:
        free = not after.is_attacked_by(not me, move.to_square)
        why.append("wins a %s%s" % (chess.piece_name(victim.piece_type),
                                    " for free" if free else " (trade)"))
    if after.is_check():
        why.append("gives check, so the king must respond")
    if move.promotion:
        why.append("makes a new " + chess.piece_name(move.promotion))
    if board.is_castling(move):
        why.append("castles to keep your king safe")
    if (board.is_attacked_by(not me, move.from_square)
            and not after.is_attacked_by(not me, move.to_square)):
        why.append("moves your %s out of danger" % name)
    for sq in after.attacks(move.to_square):
        t = after.piece_at(sq)
        if (t and t.color != me and t.piece_type != chess.KING
                and VALUE[t.piece_type] > VALUE[piece.piece_type]):
            why.append("attacks their " + chess.piece_name(t.piece_type))
            break
    home = 0 if me else 7
    if piece.piece_type in (2, 3) and chess.square_rank(move.from_square) == home:
        why.append("brings a new piece into the game")
    if move.to_square in (chess.D4, chess.D5, chess.E4, chess.E5):
        why.append("takes control of the centre")
    if not why:
        why.append({6: "puts your king on a better square",
                    1: "pushes your pawn forward to gain space"}.get(
                    piece.piece_type, "puts your %s on a more useful square" % name))
    text = "It " + " and ".join(why[:3]) + "."
    if reply:
        text += " Likely reply: " + after.san(reply) + "."
    return text

OPENINGS = [("e4 e5 Nf3 Nc6 Bb5", "Ruy Lopez"), ("e4 e5 Nf3 Nc6 Bc4", "Italian Game"),
            ("e4 c5", "Sicilian Defence"), ("e4 e6", "French Defence"),
            ("e4 c6", "Caro-Kann"), ("d4 d5 c4", "Queen's Gambit"),
            ("d4 Nf6", "Indian Defence"), ("e4 e5", "Open Game")]

def report(results, mine, all_sans):
    if not mine:
        return "No moves of your colour to report."
    acc = sum(m["accuracy"] for m in mine) / len(mine)
    line = " ".join(all_sans)
    opening = next((n for s, n in OPENINGS if line.startswith(s)), "Other opening")
    best = min(mine, key=lambda m: (m["rating"] != "Brilliant", m["loss"]))
    bad = sorted(mine, key=lambda m: -m["loss"])
    label = lambda m: "%d. %s (%s, better: %s)" % (m["number"], m["move"], m["rating"], m["best"])
    out = ["GAME REPORT", "Accuracy estimate: %.0f%%" % acc,
           "Rough performance rating: %d" % (400 + max(0, acc - 40) * 30),
           "Opening: " + opening, "Best move: " + label(best), "Worst move: " + label(bad[0])]
    for phase in ("Opening", "Middlegame", "Endgame"):
        part = [m for m in mine if m["phase"] == phase]
        if part:
            a = sum(m["accuracy"] for m in part) / len(part)
            errors = sum(m["loss"] > 100 for m in part)
            out.append("%s: %.0f%% accuracy, %d serious errors" % (phase, a, errors))
        else:
            out.append(phase + ": not reached")
    out.append("\nBiggest mistakes:")
    out += [label(m) for m in bad[:3] if m["loss"] > 50] or ["None serious."]
    tips = []
    if any(m["tactical"] for m in mine):
        tips.append("Tactics puzzles: forks, pins, loose pieces.")
    if any(m["missed"] for m in mine):
        tips.append("Converting winning positions.")
    if any(m["phase"] == "Opening" and m["loss"] > 50 for m in mine):
        tips.append("Opening basics: centre, develop, castle.")
    if any(m["phase"] == "Endgame" and m["loss"] > 50 for m in mine):
        tips.append("King and pawn endgames.")
    tips += ["Before every move, ask what your opponent threatens.",
             "Daily simple checkmate puzzles.", "Review one game each day."]
    return "\n".join(out + ["\nPractise:"] + ["- " + t for t in tips[:3]])

# ---------------- 4. INTERFACE ----------------
class BoardView(Widget):
    board = chess.Board()
    flip = False
    score = 0
    arrows = []

    def draw(self, *_):
        self.canvas.clear()
        bar = 20
        s = min(self.width - 2 * bar, self.height) / 8
        x0, y0 = self.center_x - 4 * s, self.center_y - 4 * s
        with self.canvas:
            share = win_chance(self.score) / 100
            Color(.15, .15, .15)
            Rectangle(pos=(x0 - bar, y0), size=(bar - 4, s * 8))
            Color(.95, .95, .95)
            Rectangle(pos=(x0 - bar, y0), size=(bar - 4, s * 8 * share))
            for sq in chess.SQUARES:
                f, r = chess.square_file(sq), chess.square_rank(sq)
                if self.flip:
                    f, r = 7 - f, 7 - r
                pos = (x0 + f * s, y0 + r * s)
                Color(*((.46, .59, .34) if (f + r) % 2 == 0 else (.93, .93, .82)))
                Rectangle(pos=pos, size=(s, s))
                p = self.board.piece_at(sq)
                if p:
                    glyph = CoreLabel(text=chess.UNICODE_PIECE_SYMBOLS[p.symbol().lower()],
                                      font_name="DejaVuSans", font_size=s * .85,
                                      color=(1, 1, 1, 1) if p.color else (0, 0, 0, 1),
                                      outline_width=2,
                                      outline_color=(0, 0, 0) if p.color else (1, 1, 1))
                    glyph.refresh()
                    t = glyph.texture
                    Color(1, 1, 1)
                    Rectangle(texture=t, size=t.size,
                              pos=(pos[0] + (s - t.width) / 2, pos[1] + (s - t.height) / 2))
            for move, colour in self.arrows:
                self.arrow(move, colour, s, x0, y0)

    def arrow(self, move, colour, s, x0, y0):
        def centre(sq):
            f, r = chess.square_file(sq), chess.square_rank(sq)
            if self.flip:
                f, r = 7 - f, 7 - r
            return x0 + (f + .5) * s, y0 + (r + .5) * s
        (x1, y1), (x2, y2) = centre(move.from_square), centre(move.to_square)
        a = math.atan2(y2 - y1, x2 - x1)
        bx, by = x2 - math.cos(a) * s * .4, y2 - math.sin(a) * s * .4
        dx, dy = -math.sin(a) * s * .25, math.cos(a) * s * .25
        Color(*colour)
        Line(points=[x1, y1, bx, by], width=s * .08)
        Triangle(points=[x2, y2, bx + dx, by + dy, bx - dx, by - dy])

class NiceButton(Button):
    def __init__(self, tint=(.20, .25, .36, 1), **kw):
        super().__init__(background_normal="", background_down="",
                         background_color=(0, 0, 0, 0), bold=True,
                         font_size="16sp", **kw)
        self.tint = tint
        self.bind(pos=self.paint, size=self.paint, state=self.paint)

    def paint(self, *_):
        k = .7 if self.state == "down" else 1
        self.canvas.before.clear()
        with self.canvas.before:
            Color(*[c * k for c in self.tint[:3]], 1)
            RoundedRectangle(pos=self.pos, size=self.size, radius=[24])

class CoachApp(App):
    def build(self):
        Window.clearcolor = (.07, .09, .14, 1)
        self.engine = Engine()
        self.results, self.index, self.busy, self.white = [], 0, False, True
        self.summary = ""
        root = BoxLayout(orientation="vertical", padding=[16, 24, 16, 16], spacing=12)
        self.view = BoardView(size_hint_y=.45)
        self.view.bind(pos=self.view.draw, size=self.view.draw)
        root.add_widget(self.view)
        scroll = ScrollView(size_hint_y=.3)
        self.info = Label(size_hint_y=None, halign="center", valign="top", font_size="15sp")
        self.info.bind(width=lambda w, v: setattr(w, "text_size", (v, None)),
                       texture_size=lambda w, v: setattr(w, "height", v[1]))
        scroll.add_widget(self.info)
        root.add_widget(scroll)
        self.input = TextInput(hint_text="PGN, FEN, or file/folder path", size_hint_y=.1)
        root.add_widget(self.input)

        def row(*items):
            box = BoxLayout(size_hint_y=.07, spacing=12)
            for text, action in items:
                green = (.30, .55, .28, 1)
                b = NiceButton(text=text, tint=green) if text in ("Analyse", "Next >") else NiceButton(text=text)
                b.bind(on_release=action)
                box.add_widget(b)
            root.add_widget(box)
            return box

        top = row(("I am White", self.toggle), ("Paste", self.paste), ("Clear", self.clear))
        self.side = top.children[-1]
        row(("Calibrate", self.do_calibrate), ("Analyse", self.start))
        row(("< Prev", lambda _: self.step(-1)), ("Next >", lambda _: self.step(1)),
            ("Report", lambda _: self.say(self.summary or "Analyse a game first.")))
        self.say("Engine: " + self.engine.name +
                 "\nUse for finished games only.\nPaste a PGN and press Analyse.")
        return root

    def say(self, text):
        self.info.text = text

    def toggle(self, button):
        self.white = not self.white
        button.text = "I am White" if self.white else "I am Black"
        self.view.flip = not self.white
        self.view.draw()

    def paste(self, _):
        self.input.text = Clipboard.paste()

    def clear(self, _):
        self.input.text = ""

    def do_calibrate(self, _):
        try:
            calibrate(self.input.text.strip())
            self.say("Theme learned. Now analyse your screenshots.")
        except Exception as e:
            self.say(str(e))

    def start(self, _):
        if not self.busy:
            self.busy = True
            self.say("Analysing... please wait.")
            args = (self.input.text.strip(), self.white)
            threading.Thread(target=self.work, args=args, daemon=True).start()

    def work(self, text, white):
        try:
            board, moves = self.load(text, white)
            if not moves:  # single position (FEN or one screenshot)
                score, best = self.engine.analyse(board)
                msg = "Evaluation: %+.2f\nThe blue arrow is the best move." % (score / 100)
                if best:
                    msg += "\n" + explain(board, best, None)
                Clock.schedule_once(lambda dt: self.position(board, score, msg, best))
                return
            results, sans = [], []
            for n, move in enumerate(moves, 1):
                results.append(review(self.engine, board, move))
                sans.append(results[-1]["move"])
                board.push(move)
                progress = "Analysing %d/%d" % (n, len(moves))
                Clock.schedule_once(lambda dt, p=progress: self.say(p))
            mine = [m for m in results if m["color"] == white]
            summary = report(results, mine, sans)
            Clock.schedule_once(lambda dt: self.done(results, mine, summary))
        except Exception as e:
            msg = "Problem: %s" % e
            Clock.schedule_once(lambda dt: self.say(msg))
        finally:
            self.busy = False

    def load(self, text, white):
        if not text:
            raise ValueError("The box is empty.")
        if text.lower().endswith(".pgn") and os.path.exists(text):
            with open(text) as f:
                text = f.read()
        if os.path.isdir(text):
            return chess.Board(), moves_from_images(text, not white)
        if text.lower().endswith((".png", ".jpg", ".jpeg")):
            img = load_image(text)
            if img is None:
                raise ValueError("Cannot open that image.")
            board = read_board(img, not white)
            board.turn = white
            board.set_castling_fen("KQkq")
            board.castling_rights = board.clean_castling_rights()
        elif text.count("/") >= 7 and "[" not in text:
            board = chess.Board(text)
        else:
            game = chess.pgn.read_game(io.StringIO(text))
            if not game or game.errors or not list(game.mainline_moves()):
                raise ValueError("That PGN could not be read.")
            if game.headers.get("Result") == "*":
                raise ValueError("This game is unfinished. Analyse it after it ends.")
            return game.board(), list(game.mainline_moves())
        if not board.is_valid():
            raise ValueError("Invalid position. Check the screenshot or FEN.")
        return board, []

    def position(self, board, score, msg, best):
        self.results = []
        self.view.board, self.view.score = board, score
        self.view.arrows = [(best, (0, .45, 1, .85))] if best else []
        self.view.draw()
        self.say(msg)

    def done(self, results, mine, summary):
        self.results, self.index, self.summary = results, 0, summary
        count = lambda r: sum(m["rating"] == r for m in mine)
        acc = sum(m["accuracy"] for m in mine) / max(1, len(mine))
        self.totals = "Accuracy %.0f%%  Mistakes %d  Blunders %d" % (
            acc, count("Mistake"), count("Blunder"))
        self.step(0)

    def step(self, d):
        if not self.results or self.busy:
            return
        self.index = max(0, min(len(self.results) - 1, self.index + d))
        m = self.results[self.index]
        self.view.board, self.view.score = chess.Board(m["fen"]), m["before"]
        blue, red = (0, .45, 1, .85), (.9, .1, .1, .7)
        self.view.arrows = [(m["played"], red), (m["best_move"], blue)]
        if m["played"] == m["best_move"]:
            self.view.arrows = [(m["best_move"], blue)]
        self.view.draw()
        who = "Your move" if m["color"] == self.white else "Opponent"
        self.say("Move %d of %d\n%s\n%s: %d. %s  [%s]\n"
                 "Blue = best, Red = played\n"
                 "Eval: %+.2f -> %+.2f (loss %d)\nThreat: %s\n%s\n\n"
                 "Why blue is best: %s" % (
                     self.index + 1, len(self.results), self.totals, who, m["number"],
                     m["move"], m["rating"], m["before"] / 100,
                     m["after"] / 100, m["loss"], m["threat"], m["text"], m["reason"]))

    def on_stop(self):
        if self.engine.sf:
            self.engine.sf.quit()

if __name__ == "__main__":
    CoachApp().run()
