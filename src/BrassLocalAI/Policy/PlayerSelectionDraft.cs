namespace BrassLegacyAI
{
    // Navigation includes Human without treating it as an executable AI family.
    public enum PlayerSelectionPage { Human, V4, Gamma, AlphaTest }
    public sealed class PlayerSelectionDraft
    {
        public readonly PlayerSelectionPage Page;
        public readonly AiChoice Choice;
        public readonly string Difficulty;
        public readonly int SearchK;
        public readonly double Temperature;
        // 1.4.69: the NN seat's Q-weight cap and search ("shared" or "separate").
        public readonly int QWeightCap;
        public readonly string Trees;
        public PlayerSelectionDraft(PlayerSelectionPage page, AiChoice choice, string difficulty) : this(page, choice, difficulty, 16) { }
        public PlayerSelectionDraft(PlayerSelectionPage page, AiChoice choice, string difficulty, int searchK) : this(page, choice, difficulty, searchK, 1.0) { }
        public PlayerSelectionDraft(PlayerSelectionPage page, AiChoice choice, string difficulty, int searchK, double temperature)
            : this(page, choice, difficulty, searchK, temperature, Native.NativePackage.DefaultQWeightCap, "shared") { }
        public PlayerSelectionDraft(PlayerSelectionPage page, AiChoice choice, string difficulty, int searchK, double temperature, int qWeightCap, string trees)
        { Page = page; Choice = choice; Difficulty = difficulty; SearchK = searchK; Temperature = temperature; QWeightCap = qWeightCap; Trees = trees; }
    }
}
