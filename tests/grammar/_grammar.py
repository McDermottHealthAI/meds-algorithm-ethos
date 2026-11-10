"""Pattern grammar for generation tests, after MEDS-EIC-AR's ``tests/grammar/_grammar.py``.

Three named programs, ``A`` (4 tokens), ``B`` (3) and ``C`` (9), are emitted with a ``SEP`` between them.
Sequences pack programs until the next would not fit; there is no terminating token, so generation is bounded
only by its budget and must stay grammar-valid across ETHOS's sliding window. ``ALT_PROGRAMS`` has the same
start tokens and token sets with each program's internal order permuted: the negative control proving the FSM
rejects (it is not always-accepting) and that a model learned ``PROGRAMS`` specifically.

    >>> import random
    >>> seq = sample_sequence(random.Random(0), max_len=16)
    >>> seq
    [9, 10, 11, 12, 13, 14, 15, 16, 17, 1]
    >>> GrammarFSM().walk(seq) == len(seq)
    True
    >>> GrammarFSM(programs=ALT_PROGRAMS).walk([2, 3, 4, 5, 1]), GrammarFSM().walk([2, 4, 3, 5, 1])
    (1, 1)
"""

from __future__ import annotations

import random

SEP = 1
PROGRAMS: dict[str, tuple[int, ...]] = {
    "A": (2, 3, 4, 5),
    "B": (6, 7, 8),
    "C": (9, 10, 11, 12, 13, 14, 15, 16, 17),
}
PROGRAM_NAMES = tuple(PROGRAMS)
PROGRAM_WEIGHTS = (0.4, 0.3, 0.3)
ALT_PROGRAMS: dict[str, tuple[int, ...]] = {
    "A": (2, 4, 3, 5),
    "B": (6, 8, 7),
    "C": (9, 11, 10, 13, 12, 15, 14, 17, 16),
}


class GrammarFSM:
    """Walks a token sequence; ``state`` is ``"BETWEEN"``, ``("IN", name, pos)`` or ``None`` (rejected).

    >>> fsm = GrammarFSM()
    >>> [fsm.step(t) for t in (2, 3, 4, 5, SEP)][-1]
    'BETWEEN'
    >>> fsm.step(6), fsm.step(8)
    (('IN', 'B', 0), None)
    """

    def __init__(self, programs: dict[str, tuple[int, ...]] = PROGRAMS) -> None:
        self.programs = programs
        self.state: str | tuple[str, str, int] | None = "BETWEEN"

    def step(self, token: int):
        if self.state is None:
            return None
        if self.state == "BETWEEN":
            name = next((n for n, p in self.programs.items() if p[0] == token), None)
            self.state = None if name is None else ("IN", name, 0)
            return self.state
        _, name, pos = self.state
        program = self.programs[name]
        if pos + 1 < len(program):
            self.state = ("IN", name, pos + 1) if token == program[pos + 1] else None
        else:
            self.state = "BETWEEN" if token == SEP else None
        return self.state

    def walk(self, tokens) -> int:
        """Index of the first invalid token (``len(tokens)`` when all are valid)."""
        for i, token in enumerate(tokens):
            if self.step(int(token)) is None:
                return i
        return len(tokens)


def sample_sequence(rng: random.Random, max_len: int) -> list[int]:
    """Programs separated by SEP, packed until the next program would not fit (always ends with SEP)."""
    tokens: list[int] = []
    while True:
        program = PROGRAMS[rng.choices(PROGRAM_NAMES, weights=PROGRAM_WEIGHTS, k=1)[0]]
        if len(tokens) + len(program) + 1 > max_len:
            break
        tokens.extend(program)
        tokens.append(SEP)
    return tokens or [*PROGRAMS["B"], SEP]


def multi_program_sequence(rng: random.Random, max_len: int) -> list[int]:
    """A sequence with at least two programs, so a prediction time after the first leaves a future."""
    tokens = sample_sequence(rng, max_len)
    while tokens.count(SEP) < 2:
        tokens = sample_sequence(rng, max_len)
    return tokens
