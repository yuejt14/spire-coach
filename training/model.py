"""The model: one network for fights and for the choices between them.
Net.cs runs the same maths in C#, so any change here must be made there too."""
import torch
from torch import nn

CARD, SMALL, HIDDEN, WIDE, OPTION, PILES = 64, 32, 128, 512, 192, 5


class RunNet(nn.Module):
    def __init__(self, info):
        super().__init__()
        self.kinds = info["kinds"]
        self.cards = nn.Embedding(info["cardRows"], CARD)  # cards, upgraded cards, potions
        self.marks = nn.Embedding(len(info["marks"]), CARD)  # enchantments and afflictions on cards
        self.powers = nn.Embedding(len(info["powers"]), 2 * SMALL)
        self.monsters = nn.Embedding(len(info["monsters"]), SMALL)
        self.relics = nn.Embedding(len(info["relics"]), 2 * SMALL)
        self.words = nn.Embedding(len(info["words"]), SMALL)  # places, event choices, bosses
        for e in self.tables():
            nn.init.normal_(e.weight, std=0.1)
        self.card = nn.Linear(CARD + info["cardSize"], HIDDEN)
        self.enemy = nn.Linear(2 * SMALL + info["enemySize"], HIDDEN)
        self.state1 = nn.Linear(info["globalSize"] + 3 * SMALL + PILES * CARD + 2 * HIDDEN, WIDE)
        self.state2 = nn.Linear(WIDE, WIDE)
        self.state3 = nn.Linear(WIDE, WIDE)
        self.value = nn.Linear(WIDE, 2)  # what the run will still bring, and the chance to win it
        self.option_state = nn.Linear(WIDE, OPTION)
        self.option_card = nn.Linear(HIDDEN, OPTION, bias=False)
        self.option_enemy = nn.Linear(HIDDEN, OPTION, bias=False)
        self.option_data = nn.Linear(info["kinds"] + info["optionSize"] + 2 * SMALL, OPTION, bias=False)
        self.option2 = nn.Linear(OPTION, HIDDEN)
        self.option3 = nn.Linear(HIDDEN, 1)
        nn.init.normal_(self.option3.weight, std=0.01)
        nn.init.zeros_(self.option3.bias)
        nn.init.normal_(self.value.weight, std=0.01)
        nn.init.zeros_(self.value.bias)

    def tables(self):
        return self.cards, self.marks, self.powers, self.monsters, self.relics, self.words

    def layers(self):
        return (self.card, self.enemy, self.state1, self.state2, self.state3, self.value, self.option_state, self.option_card, self.option_enemy,
                self.option_data, self.option2, self.option3)

    def look(self, cards, marks):
        return self.cards(cards) + self.marks(marks) * (marks > 0).unsqueeze(-1)

    def forward(self, b):
        n = len(b["globals"])
        # Powers: owner 0 is the player, 1 + k is enemy k.
        e = self.powers(b["power_ids"])
        e = (e[..., :SMALL] + e[..., SMALL:] * b["power_amounts"].unsqueeze(-1)) * b["power_mask"].unsqueeze(-1)
        owned = e.new_zeros(n, 1 + b["enemy_ids"].shape[1], SMALL).scatter_add_(1, b["power_owners"].unsqueeze(-1).expand_as(e), e)
        r = self.relics(b["relic_ids"])
        relics = ((r[..., :SMALL] + r[..., SMALL:] * b["relic_amounts"].unsqueeze(-1)) * b["relic_mask"].unsqueeze(-1)).sum(1)
        words = (self.words(b["words"]) * b["word_mask"].unsqueeze(-1)).sum(1)
        p = self.look(b["pile_cards"], b["pile_marks"]) * (0.2 * b["pile_mask"]).unsqueeze(-1)
        piles = p.new_zeros(n, PILES, CARD).scatter_add_(1, b["pile_kinds"].unsqueeze(-1).expand_as(p), p)
        c = torch.relu(self.card(torch.cat([self.look(b["card_ids"], b["card_marks"]), b["card_data"]], -1))) * b["card_mask"].unsqueeze(-1)
        m = torch.relu(self.enemy(torch.cat([self.monsters(b["enemy_ids"]), owned[:, 1:], b["enemy_data"]], -1))) * b["enemy_mask"].unsqueeze(-1)
        s = torch.relu(self.state1(torch.cat([b["globals"], owned[:, 0], relics, words, piles.flatten(1), c.sum(1), m.sum(1)], -1)))
        s = s + torch.relu(self.state2(s))
        s = s + torch.relu(self.state3(s))
        value, win = self.value(s).unbind(-1)

        kinds = nn.functional.one_hot(b["option_kinds"], self.kinds).float()
        word = self.words(b["option_words"]) * (b["option_words"] > 0).unsqueeze(-1)
        relic = self.relics(b["option_relics"])[..., :SMALL] * (b["option_relics"] > 0).unsqueeze(-1)
        o = self.option_state(s).unsqueeze(1) + self.option_data(torch.cat([kinds, b["option_data"], word, relic], -1))
        target = m.gather(1, b["option_enemies"].clamp(min=0).unsqueeze(-1).expand(-1, -1, HIDDEN)) * (b["option_enemies"] >= 0).unsqueeze(-1)  # -1 is no enemy
        o = o + self.option_enemy(target)
        # Every option gets the cards and potions it is about.
        about = self.option_card(c.gather(1, b["link_cards"].unsqueeze(-1).expand(-1, -1, HIDDEN))) * b["link_mask"].unsqueeze(-1)
        o = o.scatter_add(1, b["link_options"].unsqueeze(-1).expand_as(about), about.to(o.dtype))
        scores = self.option3(torch.relu(self.option2(torch.relu(o)))).squeeze(-1)
        return scores.masked_fill(b["option_mask"] == 0, -1e9), value, win

    def flat(self):
        """All weights in the order Net.cs reads them, one row per input."""
        parts = [e.weight for e in self.tables()]
        for layer in self.layers():
            parts.append(layer.weight.t())
            if layer.bias is not None:
                parts.append(layer.bias)
        return torch.cat([p.detach().reshape(-1) for p in parts]).float().cpu().numpy()
