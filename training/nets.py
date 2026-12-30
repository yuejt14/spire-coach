"""Two designs of the same size, with the same inputs and the same outputs.
Summary: today's design, wider. Every group of things is added up into one summary, and options are scored against it.
CardByCard: every card, enemy, relic and option keeps its own place and looks at all the others (a transformer)."""
import torch
import torch.nn.functional as F
from torch import nn

PILES = 5
LOW, HIGH, BINS = -0.25, 2.25, 51  # what a run can bring, cut into steps: predicting the step works better than predicting the number


class Base(nn.Module):
    def value_of(self, logits):
        return (logits.float().softmax(-1) * self.steps).sum(-1)

    def value_loss(self, logits, returns):
        """The true result, smeared over the steps around it (HL-Gauss)."""
        width = (HIGH - LOW) / (BINS - 1)
        edges = torch.linspace(LOW - width / 2, HIGH + width / 2, BINS + 1, device=returns.device)
        heights = torch.erf((edges - returns.clamp(LOW, HIGH).unsqueeze(-1)) / (0.75 * width * 2 ** 0.5))
        target = heights[:, 1:] - heights[:, :-1]
        return -(target / target.sum(-1, keepdim=True) * F.log_softmax(logits.float(), -1)).sum(-1)

    def tables(self, info, card, small):
        self.kinds = info["kinds"]
        self.register_buffer("steps", torch.linspace(LOW, HIGH, BINS), persistent=False)
        self.cards = nn.Embedding(info["cardRows"], card)
        self.marks = nn.Embedding(len(info["marks"]), card)
        self.powers = nn.Embedding(len(info["powers"]), 2 * small)
        self.monsters = nn.Embedding(len(info["monsters"]), small)
        self.relics = nn.Embedding(len(info["relics"]), 2 * small)
        self.words = nn.Embedding(len(info["words"]), small)

    def look(self, cards, marks):
        return self.cards(cards) + self.marks(marks) * (marks > 0).unsqueeze(-1)

    def amount(self, table, ids, amounts):
        e = table(ids)
        half = e.shape[-1] // 2
        return e[..., :half] + e[..., half:] * amounts.unsqueeze(-1)

    def owned(self, b):
        e = self.amount(self.powers, b["power_ids"], b["power_amounts"]) * b["power_mask"].unsqueeze(-1)
        return e.new_zeros(len(e), 1 + b["enemy_ids"].shape[1], e.shape[-1]).scatter_add_(1, b["power_owners"].unsqueeze(-1).expand_as(e), e)

    def pooled(self, b, pile):
        p = pile * (0.2 * b["pile_mask"]).unsqueeze(-1)
        return p.new_zeros(len(p), PILES, p.shape[-1]).scatter_add_(1, b["pile_kinds"].unsqueeze(-1).expand_as(p), p)

    @staticmethod
    def small_start(*layers):
        for layer in layers:
            nn.init.normal_(layer.weight, std=0.01)
            nn.init.zeros_(layer.bias)


class Summary(Base):
    budget = 400_000  # places filled per step, so it fits next to a running training

    def __init__(self, info, card=144, small=72, hidden=288, wide=1208, option=432):
        super().__init__()
        self.tables(info, card, small)
        for e in (self.cards, self.marks, self.powers, self.monsters, self.relics, self.words):
            nn.init.normal_(e.weight, std=0.1)
        self.card = nn.Linear(card + info["cardSize"], hidden)
        self.enemy = nn.Linear(2 * small + info["enemySize"], hidden)
        self.state1 = nn.Linear(info["globalSize"] + 3 * small + PILES * card + 2 * hidden, wide)
        self.state2, self.state3 = nn.Linear(wide, wide), nn.Linear(wide, wide)
        self.value, self.win = nn.Linear(wide, BINS), nn.Linear(wide, 1)
        self.option_state = nn.Linear(wide, option)
        self.option_card, self.option_enemy = nn.Linear(hidden, option, bias=False), nn.Linear(hidden, option, bias=False)
        self.option_data = nn.Linear(info["kinds"] + info["optionSize"] + 2 * small, option, bias=False)
        self.option2, self.option3 = nn.Linear(option, hidden), nn.Linear(hidden, 1)
        self.small_start(self.option3, self.value, self.win)

    def forward(self, b):
        owned = self.owned(b)
        relics = (self.amount(self.relics, b["relic_ids"], b["relic_amounts"]) * b["relic_mask"].unsqueeze(-1)).sum(1)
        words = (self.words(b["words"]) * b["word_mask"].unsqueeze(-1)).sum(1)
        piles = self.pooled(b, self.look(b["pile_cards"], b["pile_marks"]))
        c = torch.relu(self.card(torch.cat([self.look(b["card_ids"], b["card_marks"]), b["card_data"]], -1))) * b["card_mask"].unsqueeze(-1)
        m = torch.relu(self.enemy(torch.cat([self.monsters(b["enemy_ids"]), owned[:, 1:], b["enemy_data"]], -1))) * b["enemy_mask"].unsqueeze(-1)
        s = torch.relu(self.state1(torch.cat([b["globals"], owned[:, 0], relics, words, piles.flatten(1), c.sum(1), m.sum(1)], -1)))
        s = s + torch.relu(self.state2(s))
        s = s + torch.relu(self.state3(s))
        word = self.words(b["option_words"]) * (b["option_words"] > 0).unsqueeze(-1)
        relic = self.amount(self.relics, b["option_relics"], torch.zeros_like(b["option_mask"])) * (b["option_relics"] > 0).unsqueeze(-1)
        o = self.option_state(s).unsqueeze(1) + self.option_data(torch.cat([F.one_hot(b["option_kinds"], self.kinds).float(), b["option_data"], word, relic], -1))
        o = o + self.option_enemy(picked(m, b["option_enemies"].clamp(min=0)) * (b["option_enemies"] >= 0).unsqueeze(-1))
        about = self.option_card(picked(c, b["link_cards"])) * b["link_mask"].unsqueeze(-1)
        o = o.scatter_add(1, b["link_options"].unsqueeze(-1).expand_as(about), about.to(o.dtype))
        scores = self.option3(torch.relu(self.option2(torch.relu(o)))).squeeze(-1)
        return scores.float().masked_fill(b["option_mask"] == 0, -1e9), self.value(s).float(), self.win(s).squeeze(-1).float()


def picked(table, at):
    return table.gather(1, at.unsqueeze(-1).expand(-1, -1, table.shape[-1]))


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.up, self.down = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.down.weight)
        nn.init.zeros_(self.down.bias)

    def forward(self, x, mask):
        n, w, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(n, w, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        x = x + self.out(F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2).reshape(n, w, d))
        return x + self.down(F.gelu(self.up(self.n2(x))))


class CardByCard(Base):
    budget = 48_000

    def flat(self):
        """All weights in the order CardNet.cs reads them: the tables as they are, layers one row per input and then their bias."""
        parts = []
        for name, p in self.named_parameters():
            module = self.get_submodule(name.rsplit(".", 1)[0])
            parts.append(p.t() if isinstance(module, nn.Linear) and name.endswith(".weight") else p)
        return torch.cat([p.detach().reshape(-1) for p in parts]).float().cpu().numpy()

    def __init__(self, info, d=256, layers=6, heads=8):
        super().__init__()
        self.tables(info, d, d)
        for e in (self.cards, self.marks, self.powers, self.monsters, self.relics, self.words):
            nn.init.normal_(e.weight, std=0.1)
        self.in_fight = info["inFightAt"]
        self.kind, self.option_kind, self.pile_kind = nn.Embedding(6, d), nn.Embedding(info["kinds"], d), nn.Embedding(PILES, d)  # what sort of thing a place holds
        for e in (self.kind, self.option_kind, self.pile_kind):
            nn.init.normal_(e.weight, std=0.1)
        self.state, self.piles = nn.Linear(info["globalSize"], d), nn.Linear(PILES * d, d)
        self.card, self.enemy, self.option = nn.Linear(info["cardSize"], d), nn.Linear(info["enemySize"], d), nn.Linear(info["optionSize"], d)
        self.about_card, self.about_enemy = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(d)
        self.score1, self.score2 = nn.Linear(2 * d, d), nn.Linear(d, 1)
        self.judge, self.value, self.win = nn.Linear(d, 2 * d), nn.Linear(2 * d, BINS), nn.Linear(2 * d, 1)
        self.small_start(self.score2, self.value, self.win)

    def forward(self, b):
        owned = self.owned(b)
        look = self.look(b["pile_cards"], b["pile_marks"])
        fight = b["globals"][:, self.in_fight] > 0
        state = self.state(b["globals"]) + owned[:, 0] + self.piles(self.pooled(b, look).flatten(1)) + self.kind.weight[0]
        c = self.look(b["card_ids"], b["card_marks"]) + self.card(b["card_data"])
        m = self.monsters(b["enemy_ids"]) + owned[:, 1:] + self.enemy(b["enemy_data"])
        o = self.option_kind(b["option_kinds"]) + self.option(b["option_data"]) + self.words(b["option_words"]) * (b["option_words"] > 0).unsqueeze(-1)
        o = o + self.amount(self.relics, b["option_relics"], torch.zeros_like(b["option_mask"])) * (b["option_relics"] > 0).unsqueeze(-1)
        o = o + self.about_enemy(picked(m, b["option_enemies"].clamp(min=0))) * (b["option_enemies"] >= 0).unsqueeze(-1)
        about = self.about_card(picked(c, b["link_cards"])) * b["link_mask"].unsqueeze(-1)
        o = o.scatter_add(1, b["link_options"].unsqueeze(-1).expand_as(about), about.to(o.dtype))
        # During a fight the whole deck is only part of the summary; its cards are already in the hand and the piles.
        in_pile = b["pile_mask"] * ~((b["pile_kinds"] == 4) & fight.unsqueeze(1))
        groups = [(state.unsqueeze(1), b["option_mask"].new_ones(len(state), 1)), (o + self.kind.weight[1], b["option_mask"]), (c + self.kind.weight[2], b["card_mask"]), (m + self.kind.weight[3], b["enemy_mask"]),
                  (self.amount(self.relics, b["relic_ids"], b["relic_amounts"]) + self.kind.weight[4], b["relic_mask"]), (self.words(b["words"]) + self.kind.weight[5], b["word_mask"]),
                  (look + self.pile_kind(b["pile_kinds"]), in_pile)]
        x, mask = torch.cat([g[0].float() for g in groups], 1), torch.cat([g[1] for g in groups], 1) > 0
        # Close the gaps, so that no time goes into empty places. The options stay right behind the state.
        width, order = int(mask.sum(1).max()), torch.argsort(~mask, dim=1, stable=True)
        x, mask = picked(x, order[:, :width]), mask.gather(1, order[:, :width])
        for block in self.blocks:
            x = block(x, mask[:, None, None, :])
        x = self.norm(x)
        s, n = x[:, 0], b["option_mask"].shape[1]
        places = torch.arange(1, n + 1, device=x.device).clamp(max=x.shape[1] - 1).expand(len(x), -1)
        o = picked(x, places)
        scores = self.score2(F.gelu(self.score1(torch.cat([o, s.unsqueeze(1).expand_as(o)], -1)))).squeeze(-1)
        j = F.gelu(self.judge(s))
        return scores.float().masked_fill(b["option_mask"] == 0, -1e9), self.value(j).float(), self.win(j).squeeze(-1).float()


DESIGNS = {"summary": Summary, "cards": CardByCard}


def size(net):
    return sum(p.numel() for p in net.parameters())