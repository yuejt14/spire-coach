using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Runs;

namespace SimHost;

// The choices between fights, shared with the Spire Coach mod (src/SpireCoach), which links this file.

public enum RunOptionKind { Path, Event, Rest, Reward, ChestRelic, Card, CardAlternative, Buy, PickCard, StopPicking, Bundle, Relic, Leave, UsePotion, DropPotion, Dig }

/// <summary>One possible choice between fights. Item is the game's own object behind it.</summary>
public readonly record struct RunOption(RunOptionKind Kind, string Label, object? Item = null, int Price = 0);

/// <summary>
/// One way to dig in the Crystal Sphere. Holds only what a player can see: how many hidden cells it uncovers,
/// and which items show in or next to that spot already.
/// </summary>
public sealed record DigSpot(int X, int Y, bool Big, int Uncovers, IReadOnlyList<string> ItemsInSight);

/// <summary>One moment between fights where the player has to choose.</summary>
public sealed record RunDecision(Player Player, RunState State, string Place, List<RunOption> Options)
{
    // Only used while cards are picked from a list: why, which are picked already, and how many are left to pick.
    public string? Purpose;
    public IReadOnlyList<CardModel> Chosen = [];
    public int MinPicksLeft, MaxPicksLeft;
}
