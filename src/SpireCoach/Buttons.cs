using System.Collections;
using Godot;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Events;
using MegaCrit.Sts2.Core.Events.Custom.CrystalSphereEvent;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Cards;
using MegaCrit.Sts2.Core.Nodes.Cards.Holders;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.Events.Custom;
using MegaCrit.Sts2.Core.Nodes.Events.Custom.CrystalSphere;
using MegaCrit.Sts2.Core.Nodes.GodotExtensions;
using MegaCrit.Sts2.Core.Nodes.Potions;
using MegaCrit.Sts2.Core.Nodes.Relics;
using MegaCrit.Sts2.Core.Nodes.RestSite;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Nodes.Screens.Shops;
using MegaCrit.Sts2.Core.Nodes.Screens.TreasureRoomRelic;
using SimHost;

namespace SpireCoach;

/// <summary>Finds the card, button or map point on screen that belongs to a choice. It only looks things up.</summary>
public static class Buttons
{
    /// <summary>
    /// The screen that lies over the room, or null. An open map is in front of it, as in the game's own order (ActiveScreenContext):
    /// after a fight the rewards stay underneath the map until the next room.
    /// </summary>
    public static IOverlayScreen? Overlay => NMapScreen.Instance is { IsOpen: true } ? null : NOverlayStack.Instance?.Peek();

    /// <summary>What the player would click for this choice, or null if it is not on screen.</summary>
    public static Control? Of(Tip tip)
    {
        var top = Overlay as Node;
        if (tip.Fight is { } f)
            return f.Kind switch
            {
                OptionKind.Play => HandCard(f.Card),
                OptionKind.Potion => Potion(f.Potion),
                OptionKind.EndTurn => NCombatRoom.Instance?.Ui?.EndTurnButton,
                OptionKind.Pick => PickCard(top, f.Card),
                _ => StopPicking(top),
            };
        if (tip.Between is not { } o) return null;
        switch (o.Kind)
        {
            case RunOptionKind.Path: return NMapScreen.Instance is { } map ? All<NMapPoint>(map).FirstOrDefault(p => p.Point == o.Item) : null;
            case RunOptionKind.Event: return NRun.Instance?.EventRoom?.Layout?.OptionButtons.FirstOrDefault(b => ReferenceEquals(b.Option, o.Item));
            case RunOptionKind.Rest: return NRun.Instance?.RestSiteRoom is { } rest ? All<NRestSiteButton>(rest).FirstOrDefault(b => b.Option?.OptionId == o.Label) : null;
            case RunOptionKind.Reward:
                return top is NRewardsScreen ? Advisor.Peek<IEnumerable>(top, "_rewardButtons")?.OfType<Control>().FirstOrDefault(b => ReferenceEquals(b.GetType().GetProperty("Reward")?.GetValue(b), o.Item)) : null;
            case RunOptionKind.ChestRelic: return NRun.Instance?.TreasureRoom is { } chest ? All<NTreasureRoomRelicHolder>(chest).FirstOrDefault(h => h.Relic?.Model == o.Item && h.IsVisibleInTree()) : null;
            case RunOptionKind.Relic: return top == null ? null : All<NRelicBasicHolder>(top).FirstOrDefault(h => h.Relic?.Model == o.Item);
            case RunOptionKind.Card or RunOptionKind.PickCard: return PickCard(top, o.Item as CardModel);
            case RunOptionKind.StopPicking: return StopPicking(top);
            case RunOptionKind.CardAlternative:
            {
                if (top == null || Advisor.Peek<Control>(top, "_rewardAlternativesContainer") is not { } row) return null;
                int at = Advisor.Peek<IEnumerable>(top, "_extraOptions")?.Cast<object>().ToList().FindIndex(x => ReferenceEquals(x, o.Item)) ?? -1;
                var buttons = All<NCardRewardAlternativeButton>(row).Where(b => !b.IsQueuedForDeletion()).ToList();
                return at >= 0 && at < buttons.Count ? buttons[at] : null;
            }
            case RunOptionKind.Bundle: return top == null ? null : All<NCardBundle>(top).FirstOrDefault(b => ReferenceEquals(b.Bundle, o.Item))?.Hitbox;
            case RunOptionKind.Buy: return Shop is { } shop ? All<NMerchantSlot>(shop).FirstOrDefault(s => ReferenceEquals(s.Entry, o.Item))?.Hitbox : null;
            case RunOptionKind.UsePotion or RunOptionKind.DropPotion: return Potion(o.Item as PotionModel);
            case RunOptionKind.Dig when top is NCrystalSphereScreen && o.Item is DigSpot spot:
                return All<NCrystalSphereCell>(top).FirstOrDefault(c => c.Entity.X == spot.X && c.Entity.Y == spot.Y);
            case RunOptionKind.Leave:
                if (top is NRewardsScreen) return Advisor.Peek<Control>(top, "_proceedButton");
                if (Shop is { IsOpen: true } open) return Advisor.Peek<Control>(open, "_backButton");
                return NRun.Instance?.TreasureRoom?.ProceedButton;
            default: return null;
        }
    }

    /// <summary>The enemy the choice is aimed at.</summary>
    public static Control? Enemy(Tip tip) => tip.Fight?.Enemy is { } enemy ? NCombatRoom.Instance?.GetCreatureNode(enemy)?.Hitbox : null;

    /// <summary>The shop on screen, the real one or the Fake Merchant's.</summary>
    public static NMerchantInventory? Shop => NRun.Instance?.MerchantRoom?.Inventory ?? (NRun.Instance?.EventRoom?.CustomEventNode as NFakeMerchant)?.Inventory;

    public static NHandCardHolder? InHand(CardModel? card) => NPlayerHand.Instance?.ActiveHolders.FirstOrDefault(h => Alive(h) && h.CardNode?.Model == card);

    public static NCardHolder? OnScreen(Node? screen, CardModel? card) =>
        screen == null || card == null ? null : All<NCardHolder>(screen).FirstOrDefault(h => h.CardModel == card && h.IsVisibleInTree() && !h.IsQueuedForDeletion());

    private static Control? HandCard(CardModel? card) => InHand(card)?.Hitbox;

    private static Control? PickCard(Node? screen, CardModel? card) => (screen == null ? InHand(card) : OnScreen(screen, card))?.Hitbox;

    private static Control? StopPicking(Node? screen) => screen switch
    {
        null => NPlayerHand.Instance is { } hand ? Advisor.Peek<Control>(hand, "_selectModeConfirmButton") : null,
        NChooseACardSelectionScreen => Advisor.Peek<Control>(screen, "_skipButton"),
        _ => Confirm(screen),
    };

    /// <summary>The button that confirms picked cards: the one of the preview, if a preview is open.</summary>
    public static Control? Confirm(Node screen) => Named(screen, true).Concat(Named(screen, false)).FirstOrDefault(Ready);

    public static Control? ConfirmPreview(Node screen) => Named(screen, true).FirstOrDefault(Ready);

    private static IEnumerable<Control> Named(Node screen, bool preview)
    {
        const System.Reflection.BindingFlags own = System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic | System.Reflection.BindingFlags.Public;
        return screen.GetType().GetFields(own).Where(f => f.FieldType == typeof(NConfirmButton) && f.Name.Contains("review") == preview).Select(f => f.GetValue(screen)).OfType<Control>();
    }

    private static Control? Potion(PotionModel? potion) => NRun.Instance?.GlobalUi?.TopBar?.PotionContainer is { } bar
        ? Advisor.Peek<List<NPotionHolder>>(bar, "_holders")?.FirstOrDefault(h => Alive(h) && h.Potion?.Model == potion) : null;

    public static bool Alive(GodotObject? thing) => thing != null && GodotObject.IsInstanceValid(thing);

    /// <summary>On screen and willing to be clicked.</summary>
    public static bool Ready(Control? c) => Alive(c) && c!.IsVisibleInTree() && !c.IsQueuedForDeletion() && c is not NClickableControl { IsEnabled: false };

    public static List<T> All<T>(Node start) where T : Node
    {
        var found = new List<T>();
        var open = new Stack<Node>();
        open.Push(start);
        while (open.TryPop(out var node))
        {
            if (!Alive(node)) continue;
            if (node is T t) found.Add(t);
            for (int i = node.GetChildCount() - 1; i >= 0; i--) open.Push(node.GetChild(i));
        }
        return found;
    }
}
