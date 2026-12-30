using System.Text.Json;
using MegaCrit.Sts2.Core.Models;

namespace SimHost;

/// <summary>
/// The mod's version of SimHost's Vocabulary: the same numbers for the same things, but read from model.json,
/// the lists the model learned with. Observation.cs and Net.cs use it exactly as in training.
/// </summary>
public static class Vocabulary
{
    public static string[] Cards = [], Powers = [], Monsters = [], Relics = [], Potions = [], Marks = [], Words = [];

    /// <summary>Words the model met but that are not in the list. Should stay empty.</summary>
    public static readonly Dictionary<string, int> UnknownWords = [];

    private static readonly Dictionary<ModelId, int> Numbers = [];
    private static Dictionary<string, int> _wordNumbers = [];

    /// <summary>Reads the lists. Returns how many things of the game the model has never heard of: more than a few means the game has changed since training.</summary>
    public static int Load(JsonElement meta)
    {
        string[] List(string name) => meta.GetProperty(name).EnumerateArray().Select(e => e.GetString()!).ToArray();
        Cards = List("cards"); Powers = List("powers"); Monsters = List("monsters"); Relics = List("relics"); Potions = List("potions"); Marks = List("marks"); Words = List("words");
        _wordNumbers = Words.Select((w, i) => (w, i)).ToDictionary(x => x.w, x => x.i);
        Numbers.Clear();
        int unknown = 0;
        void Add(IEnumerable<AbstractModel> models, string[] names)
        {
            var index = names.Select((n, i) => (n, i)).ToDictionary(x => x.n, x => x.i);
            foreach (var m in models)
            {
                if (index.TryGetValue(m.Id.Entry, out int n)) Numbers[m.Id] = n;
                else unknown++;
            }
        }
        Add(ModelDb.AllCards, Cards);
        Add(ModelDb.AllPowers, Powers);
        Add(ModelDb.All.OfType<MonsterModel>(), Monsters);
        Add(ModelDb.AllRelics, Relics);
        Add(ModelDb.AllPotions, Potions);
        Add(ModelDb.All.Where(m => m is EnchantmentModel or AfflictionModel), Marks);
        return unknown;
    }

    public static int Of(AbstractModel model) => Numbers.TryGetValue(model.Id, out int n) ? n : 0;

    public static int OfWord(string word)
    {
        if (_wordNumbers.TryGetValue(word, out int n)) return n;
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
