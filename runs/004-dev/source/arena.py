"""Original local games. This module owns physics, scoring and the clock."""
from dataclasses import dataclass
from io import BytesIO
from itertools import permutations
from random import Random

from PIL import Image, ImageDraw

from controller import KEYS, Controller, Reply

WIDTH, HEIGHT = 176, 120
PERIOD, END = 100, 600
VECTORS = ((1, 0), (0, 1), (-1, 0), (0, -1))
PLAIN = (0, 1, 2, 3)
TRANSFORMS = sorted({tuple((i * sign + rot) % 4 for i in range(4))
                     for sign in (-1, 1) for rot in range(4)} - {PLAIN})
UNSEEN = [p for p in permutations(PLAIN) if p not in TRANSFORMS and p != PLAIN]


@dataclass(frozen=True)
class Case:
    game: str
    seed: int
    changed: bool

    @property
    def label(self):
        return f"{self.game}-{self.seed}"


def cases(split):
    if split == "dev":
        for game in ("static", "moving", "glide"):
            for i in range(24):
                yield Case(game, 100 + i, bool(i % 2))
    elif split == "holdout":
        for i in range(48):
            yield Case("mixed", 900 + i, bool(i % 2))
    else:
        raise ValueError(split)


def delay(tick, fast, seed):
    # Paired exogenous jitter at the same simulated wall time.
    extra = int(Random(seed * 10000 + tick).random() < 0.25)
    return 4 * ((1 if fast else 2) + extra)


class Arena:
    def __init__(self, case):
        rand = Random(case.seed)
        pool = UNSEEN if case.game == "mixed" else TRANSFORMS
        self.mapping = pool[(case.seed // 2) % len(pool)] if case.changed else PLAIN
        self.speed = rand.uniform(1.65, 2.95)
        self.drag = {"glide": .65, "mixed": .72}.get(case.game, 0)
        self.pos = [WIDTH / 2, HEIGHT / 2]
        self.vel = [0., 0.]
        self.goals = []
        self.hits = []
        self.tick = 0
        self.running = Reply()
        self.until = 0
        self.interruptions = 0
        self.first = None
        for _ in range(6):
            x, y = rand.randint(12, WIDTH-12), rand.randint(12, HEIGHT-12)
            dx, dy = rand.choice((-1, 1)) * rand.uniform(.55, 1.4), rand.uniform(-1., 1.)
            if case.game not in ("moving", "mixed"):
                dx = dy = 0
            for _ in range(PERIOD):
                self.goals.append((x, y))
                if not 8 <= x + dx <= WIDTH - 8:
                    dx *= -1
                if not 8 <= y + dy <= HEIGHT - 8:
                    dy *= -1
                x, y = x + dx, y + dy

    def target(self):
        if self.tick >= END or self.tick // PERIOD in self.hits:
            return None
        return self.goals[self.tick]

    def install(self, reply):
        if reply.tool == "skip":
            return
        if reply.tool not in ("press", "probe", "wait"):
            raise ValueError(reply.tool)
        if self.until > self.tick and self.running.key != reply.key:
            self.interruptions += 1
        self.running = reply
        self.until = self.tick + reply.ticks

    def advance(self, ticks):
        for _ in range(ticks):
            if self.tick >= END:
                break
            goal = self.target()
            if goal and sum((a-b)**2 for a, b in zip(goal, self.pos)) <= 10**2:
                self.hits.append(self.tick // PERIOD)
                if self.first is None:
                    self.first = self.tick
            vec = (0, 0)
            if self.tick < self.until and self.running.key:
                vec = VECTORS[self.mapping[KEYS.index(self.running.key)]]
            for i, limit in enumerate((WIDTH, HEIGHT)):
                self.vel[i] = self.drag * self.vel[i] + (1-self.drag) * self.speed * vec[i]
                self.pos[i] = min(limit-6, max(6, self.pos[i] + self.vel[i]))
            self.tick += 1

    def view(self):
        image = Image.new("RGB", (WIDTH, HEIGHT), "#101b2a")
        draw = ImageDraw.Draw(image)
        for x in range(8, WIDTH, 16):
            for y in range(8, HEIGHT, 16):
                draw.point((x, y), fill="#54647c")
        goal = self.target()
        if goal:
            x, y = map(round, goal)
            draw.ellipse((x-5,y-5,x+5,y+5), fill="#ffda36")
        x, y = map(round, self.pos)
        draw.rectangle((x-4,y-4,x+4,y+4), fill="#21e3ef")
        buf = BytesIO()
        image.save(buf, "JPEG", quality=85, subsampling=0)
        return buf.getvalue()


def play(case, version, capture=None):
    game, brain = Arena(case), Controller(version)
    latencies = []
    while game.tick < END:
        jpeg = game.view()
        answer = brain.step(jpeg, game.tick)
        latency = delay(game.tick, answer.fast, case.seed)
        latencies.append(latency * 50)
        if capture is not None:
            capture(game.tick, jpeg, brain.phase, answer, latency,
                    game.running.key if game.until > game.tick else "", len(game.hits))
        game.advance(latency)
        if game.tick < END:
            game.install(answer)
    return dict(case=case.label, game=case.game, seed=case.seed,
                keys="changed" if case.changed else "normal",
                version=version, hits=len(game.hits),
                zero=int(not game.hits), first_s=(game.first if game.first is not None else END)/20,
                decisions=len(latencies), latency_ms=round(sum(latencies)/len(latencies), 2),
                interrupts=game.interruptions,
                wrong_axes=sum(a != b for a, b in zip(brain.mapping, game.mapping))
                if version != "B00" else "")
