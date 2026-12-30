using System.Reflection;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Context;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent;
using MegaCrit.Sts2.Core.GameActions;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Potions;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Cards.Holders;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.Events;
using MegaCrit.Sts2.Core.Nodes.Events.Custom;
using MegaCrit.Sts2.Core.Nodes.Events.Custom.CrystalSphere;
using MegaCrit.Sts2.Core.Nodes.GodotExtensions;
using MegaCrit.Sts2.Core.Nodes.Rewards;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Nodes.Screens.GameOverScreen;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Nodes.Screens.Shops;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using SimHost;

namespace SpireCoach;

/// <summary>
/// Lets the model play while the player wants it to: it takes the model's favourite choice through the game's own buttons, one
/// step at a time and slowly enough to watch. Off at every start. Solo runs only: the model has never played with others.
/// If a step changes nothing it is tried again, and after a few times the player gets the game back.
/// </summary>
public sealed class AutoPlay(Advisor advisor)
{
    private const double InFight = 0.7, Elsewhere = 1.1, Again = 2.5;
    private const int Patience = 4;

    private readonly Dictionary<string, int> _tried = [];
    private string _last = "";
    private double _sinceStep, _sinceChange, _idle;
    private string? _seen;
    private int _floor = -1;
    private object? _shopDone;
    private Action? _next;

    public bool On { get; private set; }

    /// <summary>What the panel says about it.</summary>
    public string Status { get; private set; } = "";

    public void Toggle()
    {
        if (On) { Stop("AI play is off"); return; }
        var state = RunManager.Instance?.DebugOnlyGetState();
        if (state == null) { Status = "Start a run first"; return; }
        if (state.Players.Count > 1) { Status = "AI play works in solo runs only"; return; }
        On = true;
        _tried.Clear();
        _next = null;
        _sinceStep = _sinceChange = _idle = 0;
        Status = "AI is playing";
        GD.Print("[SpireCoach] AI play on");
    }

    public void Stop(string why)
    {
        if (On) GD.Print($"[SpireCoach] AI play off: {why}");
        On = false;
        _next = null;
        Status = why;
    }

    /// <summary>Takes the next step if it is time for one.</summary>
    public void Step(Advice? advice, double passed)
    {
        if (!On) return;
        _sinceStep += passed;
        _sinceChange += passed;
        if (RunManager.Instance?.DebugOnlyGetState() is not RunState state || state.Players.Count != 1) { Stop("The run is over"); return; }
        var me = LocalContext.GetMe(state.Players);
        var top = Buttons.Overlay;
        if (me == null || !me.Creature.IsAlive || top is NGameOverScreen) { Stop("The run is over"); return; }
        if (NMapScreen.Instance is { IsOpen: true, IsTraveling: true }) return;
        if (NModalContainer.Instance?.OpenModal != null || advisor.Covered) { Status = "AI waits: close this screen first"; return; }
        Status = "AI is playing";
        if (state.TotalFloor != _floor) { _floor = state.TotalFloor; _tried.Clear(); }

        bool fighting = CombatManager.Instance.IsInProgress;
        double pause = fighting ? InFight : Elsewhere;
        if (_next != null)
        {
            if (_sinceStep < pause) return;
            var next = _next;
            _next = null;
            _sinceStep = 0;
            next();
            return;
        }
        // Wait for cards to finish, except for one that is itself waiting for a card to be picked.
        bool asking = top != null || NPlayerHand.Instance is { IsInCardSelection: true };
        if (fighting && !asking && RunManager.Instance.ActionExecutor.CurrentlyRunningAction != null) { _sinceChange = 0; return; }

        var (name, act, item) = Choose(state, me, top as Node, fighting, advice);
        if (act == null)
        {
            _seen = null;
            // Enemies may take their time, but a screen that waits for the player should not leave the AI silent.
            _idle = fighting && top == null || NMapScreen.Instance is { IsOpen: true } ? 0 : _idle + passed;
            if (_idle < 8) return;
            if (_idle - passed < 8) GD.Print($"[SpireCoach] AI finds nothing to do: {top?.GetType().Name ?? state.CurrentRoom?.GetType().Name}");
            Status = "AI finds nothing to do here: your turn";
            return;
        }
        _idle = 0;
        name += "|" + Advisor.Snapshot(me);
        if (name != _seen) { _seen = name; _sinceChange = 0; return; } // wait until the screen has settled
        if (_sinceChange < pause / 2 || _sinceStep < (name == _last ? Again : pause)) return;
        int times = _tried[name] = _tried.GetValueOrDefault(name) + 1;
        if (times > Patience)
        {
            if (item == null || !advisor.Refused.Add(item)) Stop("AI got stuck here: your turn. F4 lets it go on");
            return;
        }
        _last = name;
        _sinceStep = 0;
        act();
    }

    private (string Name, Action? Act, object? Item) Choose(RunState state, Player me, Node? top, bool fighting, Advice? advice)
    {
        bool map = top == null && !fighting && NMapScreen.Instance is { IsOpen: true };
        // Steps that are no decision and come first.
        switch (top)
        {
            case NRewardsScreen when Buttons.All<NRewardButton>(top).FirstOrDefault(b => b.Reward is GoldReward && Buttons.Ready(b)) is { } gold: return ("gold", gold.ForceClick, null);
            case NCardGridSelectionScreen or NChooseABundleSelectionScreen when Buttons.ConfirmPreview(top) is NClickableControl sure: return ("confirm", sure.ForceClick, null);
            case null when !fighting && !map && state.CurrentRoom is EventRoom && NRun.Instance?.EventRoom?.Layout is NAncientEventLayout ancient
                && Advisor.Peek<NClickableControl>(ancient, "_dialogueHitbox") is { } talk && Buttons.Ready(talk):
                return ("talk " + Advisor.Peek<int>(ancient, "_currentDialogueLine"), () => talk.EmitSignal(NClickableControl.SignalName.Released, talk), null);
            case null when !fighting && !map && Buttons.Shop is { IsOpen: false } && !ReferenceEquals(_shopDone, state.CurrentRoom) && ShopKeeper is { } keeper && Buttons.Ready(keeper): return ("shop", keeper.ForceClick, null);
        }
        if ((advice?.Tips[0] ?? advisor.Forced) is { } tip)
            return (tip.Between is { Kind: RunOptionKind.Buy or RunOptionKind.Reward } o ? tip.Label : advice?.Key ?? tip.Label, () => Take(tip, me, state, top),
                tip.Between is { Kind: RunOptionKind.Buy or RunOptionKind.Reward } p ? p.Item : null);

        if (map) return ("", null, null); // on the way already
        // Nothing to choose: go on.
        Control? on = top switch
        {
            NCardGridSelectionScreen => Buttons.Confirm(top),
            NRewardsScreen or NCrystalSphereScreen => Advisor.Peek<Control>(top, "_proceedButton"),
            not null => null,
            null when fighting => NPlayerHand.Instance is { IsInCardSelection: true } hand ? Advisor.Peek<Control>(hand, "_selectModeConfirmButton") : null,
            null => state.CurrentRoom switch
            {
                TreasureRoom when NRun.Instance?.TreasureRoom is { } chest => Advisor.Peek<Control>(chest, "_chestButton") is { } lid && Buttons.Ready(lid) && !Advisor.Peek<bool>(chest, "_hasChestBeenOpened") ? lid : chest.ProceedButton,
                RestSiteRoom => NRun.Instance?.RestSiteRoom?.ProceedButton,
                MerchantRoom => NRun.Instance?.MerchantRoom?.ProceedButton,
                EventRoom when NRun.Instance?.EventRoom?.CustomEventNode is NFakeMerchant fake => Advisor.Peek<Control>(fake, "_proceedButton"),
                EventRoom when Advisor.LocalEvent?.IsFinished == true => NRun.Instance?.EventRoom?.Layout?.OptionButtons.FirstOrDefault(Buttons.Ready),
                _ => null,
            },
        };
        return Buttons.Ready(on) && on is NClickableControl button ? ("go on " + button.GetType().Name, button.ForceClick, null) : ("", null, null);
    }

    private static NMerchantButton? ShopKeeper => NRun.Instance?.MerchantRoom?.MerchantButton ?? (NRun.Instance?.EventRoom?.CustomEventNode as NFakeMerchant)?.MerchantButton;

    private void Take(Tip tip, Player me, RunState state, Node? top)
    {
        GD.Print($"[SpireCoach] AI: {tip.Label} ({tip.Chance:P0})");
        if (tip.Fight is { } f)
        {
            switch (f.Kind)
            {
                case OptionKind.Play: f.Card!.TryManualPlay(f.Enemy); return;
                case OptionKind.Potion: f.Potion!.EnqueueManualUse(f.Enemy); return;
                case OptionKind.EndTurn: NCombatRoom.Instance?.Ui?.EndTurnButton?.CallReleaseLogic(); return;
                case OptionKind.Pick: Pick(top, f.Card!); return;
                default: Click(tip); return;
            }
        }
        var o = tip.Between!.Value;
        switch (o.Kind)
        {
            case RunOptionKind.Card or RunOptionKind.PickCard: Pick(top, (CardModel)o.Item!); return;
            case RunOptionKind.Path when Buttons.Of(tip) is NMapPoint point && Buttons.Ready(point):
                // A click on a point that is scrolled out of view does nothing, so the map is told directly.
                NMapScreen.Instance!.OnMapPointSelectedLocally(point);
                return;
            case RunOptionKind.UsePotion when o.Item is FoulPotion foul && Buttons.Shop is { IsOpen: true }:
                // It is thrown at the merchant, who stands behind the open shop.
                Click(new Tip("", 1, null, new RunOption(RunOptionKind.Leave, "leave")));
                _next = () => foul.EnqueueManualUse(null);
                return;
            case RunOptionKind.UsePotion: ((PotionModel)o.Item!).EnqueueManualUse(null); return;
            case RunOptionKind.DropPotion:
                RunManager.Instance.ActionQueueSynchronizer.RequestEnqueue(new DiscardPotionGameAction(me, (uint)me.GetPotionSlotIndex((PotionModel)o.Item!), CombatManager.Instance.IsInProgress));
                return;
            case RunOptionKind.Buy when Buttons.Shop is { } shop && Buttons.All<NMerchantSlot>(shop).FirstOrDefault(s => ReferenceEquals(s.Entry, o.Item)) is { } slot:
                Call(slot, "OnTryPurchase", shop.Inventory);
                return;
            case RunOptionKind.Dig when top is NCrystalSphereScreen && o.Item is DigSpot spot && Advisor.Peek<CrystalSphereMinigame>(top, "_entity") is { } game:
            {
                var want = spot.Big ? CrystalSphereMinigame.CrystalSphereToolType.Big : CrystalSphereMinigame.CrystalSphereToolType.Small;
                if (game.CrystalSphereTool != want && Advisor.Peek<NClickableControl>(top, spot.Big ? "_bigDivinationButton" : "_smallDivinationButton") is { } tool) tool.ForceClick();
                Click(tip);
                return;
            }
            case RunOptionKind.Leave when top == null && Buttons.Shop is { IsOpen: true }: _shopDone = state.CurrentRoom; Click(tip); return;
            default: Click(tip); return;
        }
    }

    private static void Click(Tip tip)
    {
        if (Buttons.Of(tip) is NClickableControl button && Buttons.Ready(button)) button.ForceClick();
    }

    private static void Pick(Node? top, CardModel card)
    {
        // A long list of cards draws only the part in view, so the list itself is told.
        if (top is NCardGridSelectionScreen grid) { Call(grid, "OnCardClicked", card); return; }
        NCardHolder? holder = top == null ? Buttons.InHand(card) : Buttons.OnScreen(top, card);
        holder?.EmitSignal(NCardHolder.SignalName.Pressed, holder);
    }

    /// <summary>Calls the method the game itself calls on a click.</summary>
    private static void Call(object on, string method, object with)
    {
        var found = on.GetType().GetMethods(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)
            .FirstOrDefault(m => m.Name == method && m.GetParameters() is [var p] && p.ParameterType.IsInstanceOfType(with));
        if (found == null) throw new MissingMethodException(on.GetType().Name, method);
        found.Invoke(on, [with]);
    }
}
