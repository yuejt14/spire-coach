using System.Text.Json;
using System.Text.RegularExpressions;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;

namespace SimHost;

/// <summary>Gives everything the model can meet a fixed number. 0 is reserved for anything unknown.</summary>
public static class Vocabulary
{
    public static readonly string[] Cards = Names(ModelDb.AllCards);
    public static readonly string[] Powers = Names(ModelDb.AllPowers);
    public static readonly string[] Monsters = Names(ModelDb.All.OfType<MonsterModel>());
    public static readonly string[] Relics = Names(ModelDb.AllRelics);
    public static readonly string[] Potions = Names(ModelDb.AllPotions);

    /// <summary>Enchantments and afflictions: what can be attached to a card.</summary>
    public static readonly string[] Marks = Names(AllMarks);

    /// <summary>Places, event choices, bosses, reasons to pick a card: everything that is not an object of the game.</summary>
    public static readonly string[] Words = ["?", .. AllWords().Distinct().OrderBy(n => n, StringComparer.Ordinal)];

    /// <summary>Words the model met but that are not in the list. Should stay empty.</summary>
    public static readonly Dictionary<string, int> UnknownWords = [];

    private static readonly Dictionary<ModelId, int> Numbers = Number();
    private static readonly Dictionary<string, int> WordNumbers = Words.Select((w, i) => (w, i)).ToDictionary(x => x.w, x => x.i);

    private static IEnumerable<AbstractModel> AllMarks => ModelDb.All.Where(m => m is EnchantmentModel or AfflictionModel);

    private static string[] Names(IEnumerable<AbstractModel> models) =>
        ["?", .. models.Select(m => m.Id.Entry).Distinct().OrderBy(n => n, StringComparer.Ordinal)];

    private static Dictionary<ModelId, int> Number()
    {
        var all = new Dictionary<ModelId, int>();
        void Add(IEnumerable<AbstractModel> models, string[] names)
        {
            foreach (var m in models) all[m.Id] = Array.BinarySearch(names, 1, names.Length - 1, m.Id.Entry, StringComparer.Ordinal);
        }
        Add(ModelDb.AllCards, Cards);
        Add(ModelDb.AllPowers, Powers);
        Add(ModelDb.All.OfType<MonsterModel>(), Monsters);
        Add(ModelDb.AllRelics, Relics);
        Add(ModelDb.AllPotions, Potions);
        Add(AllMarks, Marks);
        return all;
    }

    private static IEnumerable<string> AllWords()
    {
        foreach (var place in new[] { "Map", "Rewards", "Shop", "Chest", "Card reward", "Rest site", "Picking cards", "Crystal Sphere", "Pick a relic", "Pick a bundle" }) yield return place;
        foreach (var other in new[] { "leave", "stop", "REMOVE_A_CARD", "CHOOSE_A_CARD", "CardReward", "CardRemovalReward", "SpecialCardReward", "Bing Bong", "Daughter of the Wind", "Mr. Struggles" }) yield return other;
        foreach (var type in Enum.GetNames<MapPointType>()) yield return "PATH " + type;
        foreach (var e in ModelDb.AllEvents.Concat(ModelDb.AllAncients)) yield return "Event " + e.Id.Entry;
        foreach (var e in ModelDb.ActsByIndex.SelectMany(a => a).SelectMany(a => a.AllBossEncounters)) yield return "BOSS " + e.Id.Entry;
        // The rest are keys of the game's own text files, which are the same in every language.
        foreach (var file in Directory.GetFiles(Path.Combine(GameBoot.GameDir, "loc"), "*.json"))
        {
            var table = Path.GetFileNameWithoutExtension(file);
            foreach (var key in JsonSerializer.Deserialize<Dictionary<string, string>>(File.ReadAllText(file))!.Keys)
            {
                if (Regex.Match(key, @"^.*\.options\.[^.]+") is { Success: true } option) yield return option.Value;
                else if (key.EndsWith("electionScreenPrompt") || key.EndsWith("selectionPrompt") || table == "card_selection") yield return key;
                else if (table is "rest_site_ui" or "card_reward_ui" && Regex.Match(key, @"^OPTION_(.*)\.name$") is { Success: true } name) yield return name.Groups[1].Value;
            }
        }
    }

    public static int Of(AbstractModel model) => Numbers.TryGetValue(model.Id, out int n) ? n : 0;

    public static int OfWord(string word)
    {
        if (WordNumbers.TryGetValue(word, out int n)) return n;
        UnknownWords[word] = UnknownWords.GetValueOrDefault(word) + 1;
        return 0;
    }

    /// <summary>Upgraded cards count as cards of their own.</summary>
    public static int OfCard(CardModel card) => Of(card) * 2 + (card.IsUpgraded ? 1 : 0);

    public static int OfMark(CardModel card) => card.Affliction is { } a ? Of(a) : card.Enchantment is { } e ? Of(e) : 0;

    /// <summary>Potions share the card table, after all the cards.</summary>
    public static int OfPotion(PotionModel potion) => Cards.Length * 2 + Of(potion);
    public static int CardRows => Cards.Length * 2 + Potions.Length;
}
