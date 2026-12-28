"""The same decisions, grouped differently: by how many places the card-by-card design really fills.
speed.pieces groups by places before the deck is left out during fights, so pieces come out up to a third too wide.
Here every decision is cut out of its piece and put together again with others of nearly the same real length."""
import torch

GROUPS = ("card", "enemy", "relic", "power", "pile", "option", "word", "link")
# Which group each input belongs to; the rest are one value per decision.
OWNER = {"card_ids": "card", "card_marks": "card", "card_data": "card", "enemy_ids": "enemy", "enemy_data": "enemy",
         "relic_ids": "relic", "relic_amounts": "relic", "power_owners": "power", "power_ids": "power", "power_amounts": "power",
         "pile_kinds": "pile", "pile_cards": "pile", "pile_marks": "pile", "option_kinds": "option", "option_words": "option",
         "option_relics": "option", "option_enemies": "option", "option_data": "option", "words": "word",
         "link_options": "link", "link_cards": "link", **{f"{g}_mask": g for g in GROUPS}}


def real_places(b, in_fight_at):
    """Places a decision fills in the card-by-card design, after the deck is left out in fights."""
    fight = b["globals"][:, in_fight_at] > 0
    in_pile = b["pile_mask"] * ~((b["pile_kinds"] == 4) & fight.unsqueeze(1))
    return 1 + sum(b[f"{g}_mask"].sum(1) for g in ("option", "card", "enemy", "relic", "word")) + in_pile.sum(1)


def needed(b):
    """For every decision, how wide each group must be: its own count, and far enough for every index that points into it."""
    n = {g: b[f"{g}_mask"].sum(1).long() for g in GROUPS}
    reach = lambda ids, group: torch.where(b[f"{group}_mask"] > 0, ids + 1, 0).amax(1) if ids.shape[1] else torch.zeros(len(ids), dtype=torch.long)
    n["enemy"] = torch.maximum(n["enemy"], torch.maximum(reach(b["power_owners"], "power") - 1, reach(b["option_enemies"], "option")))
    n["option"] = torch.maximum(n["option"], reach(b["link_options"], "link"))
    n["card"] = torch.maximum(n["card"], reach(b["link_cards"], "link"))
    return n


def split(parts):
    """All decisions of all pieces, one value tensor per input, each row padded to the widest piece. Kept on the processor."""
    parts = [{k: v.cpu() for k, v in b.items()} for b in parts]
    wide = {g: max(b[f"{g}_mask"].shape[1] for b in parts) for g in GROUPS}
    out = {}
    for k in parts[0]:
        g = OWNER.get(k)
        rows = []
        for b in parts:
            v = b[k]
            if g is not None and v.shape[1] < wide[g]:
                pad = [0, 0] * (v.dim() - 2) + [0, wide[g] - v.shape[1]]
                v = torch.nn.functional.pad(v, pad)
            rows.append(v)
        out[k] = torch.cat(rows)
    return out


# Fixed shapes, so that compiled code (MLX) is reused from step to step: every width is rounded up to a step,
# and the number of decisions in a piece follows from the rounded length alone.
STEPS = dict(card=16, enemy=8, relic=24, power=24, pile=32, option=16, word=8, link=16)  # coarse where the extra width costs little
LENGTH_STEP, COUNT_STEP = 8, 16


def up(x, step):
    return -(-x // step) * step


def take(all_, rows, device, rounded=False, count=None):
    """One piece: the chosen decisions, each group cut to the width they need.
    rounded: widths rounded up to STEPS, and filler decisions (keep = 0) added up to count."""
    b = {k: v[rows] for k, v in all_.items()}
    need = needed(b)
    wide = {g: max(1, int(need[g].max())) for g in GROUPS}
    if rounded:
        wide = {g: up(w, STEPS[g]) for g, w in wide.items()}
        b["keep"] = torch.ones(len(rows))
        if count is not None and count > len(rows):
            extra = count - len(rows)
            b = {k: torch.cat([v, v[:1].expand(extra, *v.shape[1:]) * 0]) for k, v in b.items()}
            b["option_mask"][-extra:, 0] = 1  # a filler still has one option, so its numbers stay finite
        out = {}
        for k, v in b.items():
            if k in OWNER:
                v = v[:, :wide[OWNER[k]]]
                if v.shape[1] < wide[OWNER[k]]:
                    v = torch.nn.functional.pad(v, [0, 0] * (v.dim() - 2) + [0, wide[OWNER[k]] - v.shape[1]])
            out[k] = v.contiguous().to(device)
        return out
    return {k: (v[:, :wide[OWNER[k]]] if k in OWNER else v).contiguous().to(device) for k, v in b.items()}


def by_length(parts, in_fight_at, device, budget, multiple=1, rounded=False):
    """The decisions of parts, sorted by real length and cut into pieces of at most budget places (decisions x widest).
    With multiple > 1 the number of decisions per piece is rounded down to it, where possible.
    rounded: fixed shapes (see STEPS); the last piece is filled up with filler decisions to a multiple of COUNT_STEP."""
    all_ = split(parts)
    length = real_places(all_, in_fight_at)
    order = torch.argsort(length, descending=True, stable=True)
    out, start, n = [], 0, len(order)
    while start < n:
        longest = int(length[order[start]])
        if rounded:
            count = max(COUNT_STEP, budget // up(longest, LENGTH_STEP) // COUNT_STEP * COUNT_STEP)
        else:
            count = max(1, budget // longest)
            if multiple > 1 and count >= multiple:
                count -= count % multiple
        end = min(n, start + count)
        out.append(take(all_, order[start:end], device, rounded, up(end - start, COUNT_STEP) if rounded else None))
        start = end
    return out
