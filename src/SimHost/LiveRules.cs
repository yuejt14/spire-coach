using System.Reflection;
using System.Reflection.Emit;
using HarmonyLib;
using MegaCrit.Sts2.Core.CardSelection;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.Merchant;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent;
using MegaCrit.Sts2.Core.Helpers;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Relics;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Models.Events;
using MegaCrit.Sts2.Core.Models.Potions;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.TestSupport;

namespace SimHost;

/// <summary>
/// The game's test mode mostly skips graphics, but in a few places it also changes the rules
/// (fixed prizes, prices that never vary). Those places get the rules of a normal game back.
/// </summary>
public static class LiveRules
{
    private const BindingFlags Any = BindingFlags.Static | BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;

    public static void Install()
    {
        var harmony = new Harmony("simhost.liverules");
        foreach (var (type, name) in new[]
        {
            (typeof(CallingBell), "GenerateRewards"), (typeof(Cauldron), "GenerateRewards"), (typeof(ScrollBoxes), "GetCardPool"),
            (typeof(LargeCapsule), "GetStrikeForCharacter"), (typeof(LargeCapsule), "GetDefendForCharacter"), (typeof(MerchantPotionEntry), "CalcCost"),
        })
            harmony.Patch(type.GetMethod(name, Any) ?? throw new MissingMethodException(type.Name, name), transpiler: new HarmonyMethod(typeof(LiveRules), nameof(NotATest)));

        harmony.Patch(AccessTools.Method(typeof(RelicSelectCmd), "FromChooseARelicScreen"), prefix: new HarmonyMethod(typeof(LiveRules), nameof(ChooseRelic)));
        harmony.Patch(AccessTools.Method(typeof(CardSelectCmd), "FromChooseABundleScreen"), prefix: new HarmonyMethod(typeof(LiveRules), nameof(ChooseBundle)));
        harmony.Patch(AccessTools.Method(typeof(MegaCrit.Sts2.Core.Nodes.Events.Custom.CrystalSphere.NCrystalSphereScreen), "ShowScreen"), prefix: new HarmonyMethod(typeof(LiveRules), nameof(NoScreen)));
        harmony.Patch(AccessTools.Method(typeof(MegaCrit.Sts2.Core.Models.Events.Trial), "AddVfxAnchoredToPortrait"), prefix: new HarmonyMethod(typeof(LiveRules), nameof(NoScreen)));
        harmony.Patch(AccessTools.PropertyGetter(typeof(FoulPotion), "PassesCustomUsabilityCheck"), postfix: new HarmonyMethod(typeof(LiveRules), nameof(CanThrowFoulPotion)));
        harmony.Patch(AccessTools.Method(typeof(FoulPotion), "OnUse"), prefix: new HarmonyMethod(typeof(LiveRules), nameof(ThrowFoulPotion)));
        foreach (var ask in typeof(CardSelectCmd).GetMethods(BindingFlags.Static | BindingFlags.Public))
        {
            var note = ask.GetParameters().Any(p => p.ParameterType == typeof(CardSelectorPrefs) && p.Name == "prefs") ? nameof(NotePrompt)
                : ask.Name == "FromChooseACardScreen" ? nameof(NoteChooseACard) : ask.Name == "FromHandForUpgrade" ? nameof(NoteUpgrade) : null;
            if (note != null) harmony.Patch(ask, prefix: new HarmonyMethod(typeof(LiveRules), note));
        }
        harmony.Patch(AccessTools.Method(typeof(CrystalSphereMinigame), "PlayMinigame"), postfix: new HarmonyMethod(typeof(LiveRules), nameof(PlayCrystalSphere)));
    }

    /// <summary>For comparing with real run files: also keep the statistics that test mode leaves out. They change no rules.</summary>
    public static void KeepFullHistory()
    {
        var harmony = new Harmony("simhost.history");
        foreach (var (type, name) in new[] { (typeof(MegaCrit.Sts2.Core.Runs.RunManager), "UpdatePlayerStatsInMapPointHistory"), (typeof(MerchantRoom), "Exit") })
            harmony.Patch(type.GetMethod(name, Any) ?? throw new MissingMethodException(type.Name, name), transpiler: new HarmonyMethod(typeof(LiveRules), nameof(NotATest)));
    }

    /// <summary>Why the player is being asked to pick cards right now: the key of the text on that screen.</summary>
    public static string? PickingFor;

    private static void NotePrompt(CardSelectorPrefs prefs) => PickingFor = prefs.Prompt?.LocEntryKey;
    private static void NoteChooseACard() => PickingFor = "CHOOSE_A_CARD";
    private static void NoteUpgrade() => PickingFor = "TO_UPGRADE";

    private static IEnumerable<CodeInstruction> NotATest(IEnumerable<CodeInstruction> code, MethodBase original)
    {
        int changed = 0;
        foreach (var line in code)
        {
            if (line.operand is MethodInfo { Name: "get_IsOn" or "get_IsOff" } m && m.DeclaringType == typeof(TestMode))
            {
                line.opcode = m.Name == "get_IsOn" ? OpCodes.Ldc_I4_0 : OpCodes.Ldc_I4_1;
                line.operand = null;
                changed++;
            }
            yield return line;
        }
        if (changed == 0) throw new InvalidOperationException($"{original.DeclaringType!.Name}.{original.Name} no longer asks about test mode.");
    }

    private static bool NoScreen() => false;

    // Outside fights a Foul Potion can only be thrown at a merchant. The game finds him by his button on the screen.
    private static void CanThrowFoulPotion(FoulPotion __instance, ref bool __result)
    {
        if (CombatManager.Instance.IsInProgress) return;
        var room = __instance.Owner.RunState.CurrentRoom;
        __result = room is MerchantRoom || room is EventRoom { LocalMutableEvent: FakeMerchant { StartedFight: false } };
    }

    private static bool ThrowFoulPotion(FoulPotion __instance, ref Task __result)
    {
        if (CombatManager.Instance.IsInProgress || __instance.Owner.RunState.CurrentRoom is not EventRoom { LocalMutableEvent: FakeMerchant fake }) return true;
        __result = fake.FoulPotionThrown(__instance);
        return false;
    }

    // Choices the game normally shows on a screen of its own.
    private static bool ChooseRelic(IReadOnlyList<RelicModel> relics, ref Task<RelicModel?> __result)
    {
        if (FullRun.Current is not { } run) return true;
        __result = Task.FromResult(relics.Count == 0 ? null : run.ChooseRelic(relics))!;
        return false;
    }

    private static bool ChooseBundle(IReadOnlyList<IReadOnlyList<CardModel>> bundles, ref Task<IEnumerable<CardModel>> __result)
    {
        if (FullRun.Current is not { } run) return true;
        __result = Task.FromResult<IEnumerable<CardModel>>(bundles.Count == 0 ? [] : run.ChooseBundle(bundles));
        return false;
    }

    private static void PlayCrystalSphere(CrystalSphereMinigame __instance)
    {
        if (FullRun.Current is not { } run) return;
        SynchronizationContext.Current!.Post(_ => TaskHelper.RunSafely(run.Dig(__instance)), null);
    }
}
