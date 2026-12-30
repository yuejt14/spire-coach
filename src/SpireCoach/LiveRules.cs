using System.Reflection;
using HarmonyLib;
using MegaCrit.Sts2.Core.CardSelection;
using MegaCrit.Sts2.Core.Commands;

namespace SimHost;

/// <summary>
/// The one part of SimHost's LiveRules the model needs: why the player is being asked to pick cards, noted the same way as in training.
/// The patches only write this down before the game's own code runs; they change nothing in the game.
/// </summary>
public static class LiveRules
{
    /// <summary>Why the player is being asked to pick cards right now: the key of the text on that screen.</summary>
    public static string? PickingFor;

    public static void Install()
    {
        var harmony = new Harmony("spirecoach.picking");
        foreach (var ask in typeof(CardSelectCmd).GetMethods(BindingFlags.Static | BindingFlags.Public))
        {
            var note = ask.GetParameters().Any(p => p.ParameterType == typeof(CardSelectorPrefs) && p.Name == "prefs") ? nameof(NotePrompt)
                : ask.Name == "FromChooseACardScreen" ? nameof(NoteChooseACard) : ask.Name == "FromHandForUpgrade" ? nameof(NoteUpgrade) : null;
            if (note != null) harmony.Patch(ask, prefix: new HarmonyMethod(typeof(LiveRules), note));
        }
    }

    private static void NotePrompt(CardSelectorPrefs prefs) => PickingFor = prefs.Prompt?.LocEntryKey;
    private static void NoteChooseACard() => PickingFor = "CHOOSE_A_CARD";
    private static void NoteUpgrade() => PickingFor = "TO_UPGRADE";
}
