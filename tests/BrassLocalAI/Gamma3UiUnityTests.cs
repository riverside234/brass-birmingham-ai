using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using BrassApplication.AI;
using BrassLegacyAI;
using BrassLegacyAI.Native;
using Newtonsoft.Json.Linq;
using TMPro;
using UnityEngine;
using UnityEngine.UI;

// 1.4.70: Gamma-3 (g12630) beside the default Gamma-2, Q-weight cap 50 by default, and the shared tree only (1.4.69's
// tree choice removed). Replaces the 1.4.67-1.4.69 chooser test; the driver runs this under BRASS_GAMMA3_UI_TEST.
// It checks the registry, the default and its badge, every installed package's admission (five counts, the four caps,
// no separate trees) and Gamma-3's input; the chooser's order (five cards in two rows), defaults, controls, hints,
// keyboard rows, the Ultra-to-V4 fallback and Apply/Cancel; the layout at three resolutions (1280x720 is no longer
// checked: user, 2026-12-18) and three text sizes (every
// control inside the window, the rows in order without overlap, no clipped label), with a picture of each; the setup
// preferences (version 4, and 1.4.69's cap 123 moving to 50); and a game that seats Gamma-2 at Ultra and cap 64,
// Gamma-3 and V4 through save and load, including a 1.4.69 seat that names separate trees.
public sealed partial class LocalAiUnityDriver
{
    readonly List<object> gamma3Layouts = new List<object>();
    static string SelectedTile(AiSelectionPanel panel)
    { return panel.Tiles.Where(b => b.GetComponent<AiControlSurface>().Selected).Select(b => b.name).SingleOrDefault(); }
    Bounds Box(AiSelectionPanel panel, Component item)
    { return RectTransformUtility.CalculateRelativeRectTransformBounds(panel.Window, item.transform); }
    void Gamma3Pick(int seat, string key, int difficulty)
    {
        Rows()[seat].GetComponent<AiSetupRow>().OpenPicker(); var panel = AiSelectionPanel.Active;
        bool native = NativeModel.ValidChoice(key);
        panel.SelectPage(native ? PlayerSelectionPage.AlphaTest : PlayerSelectionPage.V4);
        panel.Tiles.Single(b => b.name == key).onClick.Invoke();
        panel.DifficultyButtons[difficulty].onClick.Invoke();
        Check(panel.ApplyButton.interactable, "choice can be applied: " + key); panel.ApplyButton.onClick.Invoke();
        Check(!AiSelectionPanel.IsOpen && LocalMenu.Choice(Setup.PlayerMetadata[seat]).EntryId == key, "Apply seats " + key);
    }
    // Labels that must show in full (card descriptions may end in an ellipsis on small screens; the footer shows them whole).
    List<string> Clipped(AiSelectionPanel panel)
    {
        var clipped = new List<string>();
        foreach (var text in panel.Window.GetComponentsInChildren<TextMeshProUGUI>()) {
            if (!text.gameObject.activeInHierarchy || text.text.Length == 0 || text.name == "Description" || text.name == "Full description") continue;
            text.ForceMeshUpdate();
            // Overflow-mode text draws past a short box (a tall line) without losing anything; Ellipsis/Truncate hide text.
            bool over = text.overflowMode != TextOverflowModes.Overflow && text.isTextOverflowing;
            if (!text.enableAutoSizing) {
                var size = text.GetPreferredValues(text.text, text.enableWordWrapping ? text.rectTransform.rect.width : 0, 0);
                over |= text.enableWordWrapping ? size.y > text.rectTransform.rect.height + 1 : size.x > text.rectTransform.rect.width + 1;
            }
            if (over) clipped.Add(text.transform.parent.name + "/" + text.name + ": " + text.text);
        }
        return clipped;
    }
    void CheckNeuralLayout(AiSelectionPanel panel, string label, bool small)
    {
        Canvas.ForceUpdateCanvases();
        AssertInsideTarget(panel.Window, "window " + label);
        var controls = panel.Tiles.Concat(panel.DifficultyButtons).Concat(panel.SearchKButtons).Concat(panel.QWeightCapButtons)
            .Concat(panel.TemperatureButtons).Concat(new[] { panel.ApplyButton }).ToArray();
        foreach (var control in controls) AssertInsideTarget((RectTransform)control.transform, control.name + " " + label);
        foreach (var name in new[] { "Model caption", "Difficulty caption", "NN search caption", "NN Q weight caption", "NN opening caption" })
            AssertInsideTarget(panel.Window.Find(name).GetComponent<RectTransform>(), name + " " + label);
        // The cards: two rows of three or fewer, without overlap.
        var cards = panel.Tiles.ToArray();
        for (int i = 0; i < cards.Length; i++) for (int j = i + 1; j < cards.Length; j++) {
            Bounds a = Box(panel, cards[i]), b = Box(panel, cards[j]);
            Check(a.max.x < b.min.x || b.max.x < a.min.x || a.max.y < b.min.y || b.max.y < a.min.y, "cards apart: " + cards[i].name + ", " + cards[j].name + " " + label);
        }
        // Rows from top to bottom, each fully above the next (Unity's y grows upward).
        var rows = new[] { cards, panel.DifficultyButtons, panel.SearchKButtons, panel.QWeightCapButtons, panel.TemperatureButtons };
        for (int r = 0; r + 1 < rows.Length; r++)
            Check(rows[r].Min(b => Box(panel, b).min.y) > rows[r + 1].Max(b => Box(panel, b).max.y), "row " + r + " above row " + (r + 1) + " " + label);
        Check(rows.Last().Min(b => Box(panel, b).min.y) > Box(panel, panel.Window.Find("Current AI")).max.y, "settings above the footer " + label);
        foreach (var row in rows.Skip(1)) for (int i = 0; i + 1 < row.Length; i++)
            Check(Box(panel, row[i]).max.x < Box(panel, row[i + 1]).min.x, "no overlap in a row: " + row[i].name + " " + label);
        var note = panel.Window.Find("NN note");
        if (note.gameObject.activeSelf) {
            AssertInsideTarget((RectTransform)note, "note " + label);
            Check(Box(panel, note).max.y < panel.TemperatureButtons.Min(b => Box(panel, b).min.y) && Box(panel, note).min.y > Box(panel, panel.Window.Find("Current AI")).max.y, "note between the settings and the footer " + label);
        }
        // Help beside a row where it fits in full (hidden otherwise); the opening row's always fits.
        Check(panel.Window.Find("NN opening temperature help").gameObject.activeSelf, "opening help shown " + label);
        foreach (var help in new[] { new { name = "NN search help", row = panel.SearchKButtons }, new { name = "NN Q weight help", row = panel.QWeightCapButtons },
            new { name = "NN opening temperature help", row = panel.TemperatureButtons } }) {
            var text = panel.Window.Find(help.name);
            if (!text.gameObject.activeSelf) continue;
            AssertInsideTarget((RectTransform)text, help.name + " " + label);
            Check(Box(panel, text).min.x > Box(panel, help.row.Last()).max.x, help.name + " right of its buttons " + label);
        }
        var clipped = Clipped(panel);
        Check(clipped.Count == 0, "no clipped label " + label + ": " + string.Join(" | ", clipped));
        if (!small) foreach (var tile in panel.Tiles) {
            var description = tile.transform.Find("Description").GetComponent<TextMeshProUGUI>(); description.ForceMeshUpdate();
            Check(!description.isTextOverflowing, "card description in full " + label + ": " + tile.name);
        }
    }
    static bool DetailText(string text, string key)
    {
        return text == DifficultyCatalog.NativeDetailLong(key) || text == DifficultyCatalog.NativeDetail(key) || text == DifficultyCatalog.NativeDetailShort(key);
    }
    static string Label(Button button) { return button.GetComponentInChildren<TextMeshProUGUI>().text; }
    static bool Chosen(Button[] row, int index)
    { return Enumerable.Range(0, row.Length).All(i => row[i].GetComponent<AiControlSurface>().Selected == (i == index) && row[i].transform.Find("Selected mark").gameObject.activeSelf == (i == index)); }
    // The setup preferences' seat caps as LocalSetupPreferences.Decode reads them (null when refused).
    static int[] PreferenceCaps(JObject preferences)
    {
        var type = typeof(LocalMenu).Assembly.GetType("BrassLegacyAI.LocalSetupPreferences");
        var decoded = type.GetMethod("Decode", BrassPatch.ReflectionAccess.Flags).Invoke(null, new object[] { preferences.ToString(Newtonsoft.Json.Formatting.None) });
        if (decoded == null) return null;
        return ((Array)type.GetField("Seats", BrassPatch.ReflectionAccess.Flags).GetValue(decoded)).Cast<object>()
            .Select(s => (int)s.GetType().GetField("QWeightCap", BrassPatch.ReflectionAccess.Flags).GetValue(s)).ToArray();
    }
    IEnumerator Gamma3UiCases()
    {
        Call(menu, "CreateNewGameConfiguration"); yield return null;
        while (Get<int>(menu, "_numberOfPlayers") < 4) menu.IncreaseNumberOfPlayers(); menu.SetIntroductoryGame(false); yield return null;

        // Registry, default, catalog and packages.
        var gamma = NativeModel.Gamma3; var gamma2 = NativeModel.Gamma2;
        Check(NativeModel.All.Last() == gamma && gamma.Label == "Gamma-3" && gamma.Key == "gamma-3" && gamma.DirectoryName == "gamma3-g12630" &&
            NativeModel.Default == gamma2, "Gamma-3 registered; Gamma-2 stays the default");
        Check(gamma.Enabled && gamma2.Enabled && NativeModel.Gamma1.Enabled && NativeModel.Beta2.Enabled && NativeModel.Beta.Enabled &&
            !NativeModel.Alpha.Enabled && !NativeModel.IL.Enabled, "installed: Gamma-3, Gamma-2, Gamma-1, Beta-Plus, Beta");
        var entries = AiSelectionCatalog.Entries(AiFamily.AlphaTest);
        Check(entries.Select(e => e.Choice.EntryId).SequenceEqual(new[] { "gamma-2", "gamma-3", "gamma-1", "beta-2", "beta" }) && entries.All(e => e.Available),
            "installed models only: the default first, then the most recently added");
        Check(entries[0].Badge == "Default" && entries.Skip(1).All(e => e.Badge == ""), "the default model is marked");
        Check(gamma.Description.Contains("latest") && !NativeModel.Gamma1.Description.Contains("latest"), "Gamma-3 is the latest checkpoint; Gamma-1 no longer claims it");
        Check(AiSelectionCatalog.DefaultNeural("alpha-test") == "gamma-2" && AiSelectionCatalog.DefaultNeural("il") == "gamma-2" &&
            AiSelectionCatalog.DefaultNeural("gamma-3") == "gamma-3", "a retired model falls back to the default; an installed one is kept");
        // Ultra: NN seats only; five counts everywhere.
        Check(NativePackage.SimulationChoices.SequenceEqual(new[] { 3000, 5000, 7000, 9000, 11000 }) && NativeJob.TurnMilliseconds(11000) == 45000,
            "five simulation counts; Ultra's turn clock is 44 s plus 1 s");
        Check(DifficultyCatalog.Contains("ultra") && DifficultyCatalog.Allowed("ultra", true) && !DifficultyCatalog.Allowed("ultra", false) &&
            DifficultyCatalog.Keys.Length == 4 && DifficultyCatalog.NativeKeys.Last() == "ultra", "Ultra for NN seats only");
        foreach (var model in NativeModel.All.Where(m => m.Enabled)) {
            var package = new NativePackage(model.Location, 16, 1.0);
            Check(((JArray)package.Policy["simulations"]).Values<int>().SequenceEqual(NativePackage.SimulationChoices) &&
                package.Policy["c2_by_simulations"]["11000"] != null, model.Label + " package lists Ultra");
            // Every cap's c2 by count (cap 123 is the 1.4.65-1.4.67 K16 map); no separate trees.
            var caps = (JObject)package.Policy["c2_by_q_weight_cap"];
            Check(caps.Properties().Select(p => int.Parse(p.Name)).SequenceEqual(NativePackage.QWeightCapChoices) &&
                ((JObject)caps["123"]).Properties().Select(p => (double)p.Value).SequenceEqual(new[] { .1, .1, .073, .057, .047 }) &&
                ((JObject)caps["50"]).Properties().Select(p => (double)p.Value).SequenceEqual(new[] { .066, .041, .03, .023, .019 }) &&
                package.Policy["separate_trees"] == null, model.Label + " package lists the Q-weight caps and the shared tree only");
        }
        Check(NativePackage.QWeightCapChoices.SequenceEqual(new[] { 50, 64, 96, 123 }) && NativePackage.DefaultQWeightCap == 50 &&
            NativePackage.AbsentQWeightCap == 123 && !NativePackage.ValidQWeightCap(0) && NativePackage.ValidSavedTrees("separate") &&
            NativePackage.ValidSavedTrees("shared") && !NativePackage.ValidSavedTrees("both"), "caps 50-123, 50 by default; 1.4.69's saved searches readable");
        foreach (int k in NativePackage.SearchKChoices) foreach (double t in new[] { 1.0, 1.5 }) {
            var package = new NativePackage(gamma.Location, k, t);
            Check(package.ModelSpec == gamma && (string)package.ModelManifest["reward_id"] == gamma.Reward && (string)package.ModelManifest["model_id"] == gamma.Model &&
                (string)package.Policy["method"] == NativePackage.Method && (int)package.Policy["k"] == k, "Gamma-3 package admitted, K" + k + " T" + t);
            var wrong = (JObject)package.ModelManifest.DeepClone(); wrong["reward_id"] = NativeModel.Beta.Reward;
            bool rejected = false; try { NativePackage.ValidateAcceptance((JObject)package.Policy["acceptance"], wrong); } catch (InvalidDataException) { rejected = true; }
            Check(rejected, "Gamma-3 cannot take another reward");
            wrong = (JObject)package.Policy["acceptance"].DeepClone(); wrong["checkpoint_sha256"] = gamma2.Checkpoint;
            rejected = false; try { NativePackage.ValidateAcceptance(wrong, package.ModelManifest); } catch (InvalidDataException) { rejected = true; }
            Check(rejected, "Gamma-3 cannot claim another checkpoint");
        }
        var warm = JObject.Parse(File.ReadAllText(Path.Combine(gamma.Location, "warmup.json")));
        var input = NativeInput.FromView((JObject)warm["view"], new[] { 0, 1, 10, 20 }, (JArray)warm["recall"], "neutral", gamma);
        Check((string)input["context"]["model_id"] == gamma.Model && (string)input["context"]["profile_id"] == "gamma3-g12630-neutral/1.0.0" &&
            (string)input["reward"]["version"] == "brass-combined-return/2.0.0" && (double)input["context"]["max_cost"] == .025 &&
            ((JArray)input["ledger"]["spent"]).Values<double>().SequenceEqual(new[] { 0.0, .0025, .025, .025 }), "Gamma-3 input: its identity, the 2.0.0 reward and its debt scale");

        // The chooser.
        var row = Rows()[1].GetComponent<AiSetupRow>();
        row.OpenPicker(); var panel = AiSelectionPanel.Active;
        Check(panel.GetComponentsInChildren<Button>(true).All(b => b.name != "Page Gamma"), "no placeholder Gamma page");
        Check(panel.CurrentPage == PlayerSelectionPage.V4 && panel.DifficultyButtons.Length == 4, "a V4 seat opens on its own page, four difficulties");
        panel.SelectPage(PlayerSelectionPage.AlphaTest); yield return null;
        Check(panel.CurrentPage == PlayerSelectionPage.AlphaTest && panel.Filter == null && panel.GridScroll == null, "NN page: cards only, no search box");
        Check(panel.Tiles.Select(b => b.name).SequenceEqual(new[] { "gamma-2", "gamma-3", "gamma-1", "beta-2", "beta" }) && panel.Tiles.All(b => b.interactable),
            "five model cards, the default first");
        Check(SelectedTile(panel) == "gamma-2", "a seat new to NN starts on the default model");
        Check(panel.Tiles.First().transform.Find("Badge/Badge label").GetComponent<TextMeshProUGUI>().text == "Default" &&
            panel.Tiles.Skip(1).All(t => t.transform.Find("Badge") == null), "badge on Gamma-2 only");
        Check(panel.DifficultyButtons.Length == 5 && panel.DifficultyKeys.SequenceEqual(DifficultyCatalog.NativeKeys) &&
            panel.SearchKButtons.Length == 3 && panel.TemperatureButtons.Length == 3, "five difficulties, K and opening rows");
        Check(panel.GetComponentsInChildren<Button>(true).All(b => !b.name.StartsWith("NN search trees")) &&
            panel.Window.Find("NN search caption") != null, "no choice of tree: the search row is K alone");
        Check(panel.QWeightCapButtons.Select(Label).SequenceEqual(new[] { "50", "64", "96", "123" }) && panel.DraftQWeightCap == 50 && Chosen(panel.QWeightCapButtons, 0),
            "Q-weight cap row: 50 (chosen), 64, 96, 123");
        for (int i = 0; i < 5; i++) {
            string key = DifficultyCatalog.NativeKeys[i]; var button = panel.DifficultyButtons[i];
            Check(button.GetComponentInChildren<TextMeshProUGUI>().text == DifficultyCatalog.Label(key) &&
                DetailText(button.transform.Find("Detail").GetComponent<TextMeshProUGUI>().text, key), "difficulty " + key + " shows simulations and time");
        }
        Check(DifficultyCatalog.NativeDetail("hard") == "7,000 sims · 3–11 s" && DifficultyCatalog.NativeDetailLong("hard") == "7,000 simulations\nabout 3–11 s" &&
            DifficultyCatalog.NativeDetailShort("ultra") == "11k · 5–17 s", "difficulty detail text: the ranges cover every installed model");
        Check(panel.SearchKButtons.Select(b => b.name).SequenceEqual(new[] { "NN search K8", "NN search K16", "NN search K32" }), "K choices");
        Check(panel.TemperatureButtons.Select(b => b.GetComponentInChildren<TextMeshProUGUI>().text).SequenceEqual(new[] { "1.0", "1.3", "1.5" }), "opening choices");
        var openingHelp = panel.Window.Find("NN opening temperature help").GetComponent<TextMeshProUGUI>().text;
        Check(openingHelp.Contains("First 3 moves") && openingHelp.Contains("then 1.0"), "opening help names the cutoff");
        Check(panel.Window.Find("NN Q weight help").GetComponent<TextMeshProUGUI>().text.EndsWith("default 50") &&
            panel.Window.Find("NN search help").GetComponent<TextMeshProUGUI>().text.EndsWith("default K = 16"), "help names the defaults");
        panel.DifficultyButtons[4].GetComponent<AiChoiceHint>().OnSelect(null);
        Check(panel.Detail == DifficultyCatalog.NativeDescription("ultra") && panel.Detail.Contains("11,000 simulations"), "focus on Ultra explains it");
        panel.SearchKButtons[2].GetComponent<AiChoiceHint>().OnSelect(null);
        Check(panel.Detail.StartsWith("K = 32: the search compares 32 first moves"), "focus on K explains it");
        panel.QWeightCapButtons[0].GetComponent<AiChoiceHint>().OnSelect(null);
        Check(panel.Detail.StartsWith("Q weight cap 50:") && panel.Detail.Contains("50 is the default; 123 was the cap before 1.4.68"), "focus on a cap explains it");
        panel.Tiles.ElementAt(1).GetComponent<AiChoiceHint>().OnSelect(null);
        Check(panel.Detail == "Gamma-3 · " + gamma.Description, "focus on a card shows its description");
        // Keyboard rows: the cards in their two rows, then the settings.
        var tiles = panel.Tiles.ToArray(); var page = panel.GetComponentsInChildren<Button>(true).Single(b => b.name == "Page AlphaTest");
        Check(tiles[0].navigation.selectOnDown == tiles[3] && tiles[1].navigation.selectOnDown == tiles[4] && tiles[2].navigation.selectOnDown == tiles[4] &&
            tiles[3].navigation.selectOnUp == tiles[0] && tiles[1].navigation.selectOnRight == tiles[2] && tiles[3].navigation.selectOnRight == tiles[4] &&
            tiles[3].navigation.selectOnDown == panel.DifficultyButtons[0] && tiles[4].navigation.selectOnDown == panel.DifficultyButtons[1] &&
            panel.DifficultyButtons[0].navigation.selectOnUp == tiles[3] && panel.DifficultyButtons[4].navigation.selectOnUp == tiles[4] &&
            tiles[0].navigation.selectOnUp == page && tiles[3].navigation.selectOnLeft == page, "arrow keys follow the card rows");
        Check(panel.SearchKButtons[1].navigation.selectOnUp == panel.DifficultyButtons[1] && panel.SearchKButtons[2].navigation.selectOnDown == panel.QWeightCapButtons[2] &&
            panel.QWeightCapButtons[3].navigation.selectOnUp == panel.SearchKButtons[2] && panel.QWeightCapButtons[3].navigation.selectOnDown == panel.TemperatureButtons[2] &&
            panel.TemperatureButtons[2].navigation.selectOnDown == panel.ApplyButton, "arrow keys move along and between the settings rows");
        // Drafts.
        panel.Tiles.Single(b => b.name == "gamma-3").onClick.Invoke();
        Check(SelectedTile(panel) == "gamma-3" && LocalMenu.Choice(row.Player).Family == AiFamily.V4, "a card is a draft until Apply");
        panel.Tiles.Single(b => b.name == "gamma-2").onClick.Invoke();
        panel.DifficultyButtons[2].onClick.Invoke(); panel.SearchKButtons[1].onClick.Invoke(); panel.TemperatureButtons[0].onClick.Invoke();
        Check(panel.ApplyButton.interactable && panel.Window.Find("Current AI").GetComponent<TextMeshProUGUI>().text ==
            "Selection: NN · Gamma-2 · Hard · 7,000 simulations · K = 16 · Q cap 50 · Opening 1.0", "selection line");

        // Layout and pictures (1280x720 is not checked: five cards take two rows, which leaves too little height there).
        foreach (var size in new[] { new Vector2Int(1600, 900), new Vector2Int(1920, 1080), new Vector2Int(1920, 1200) }) {
            router.Resize(size.x, size.y); yield return null; yield return null;
            foreach (int preset in new[] { 0, 1, 2 }) {
                while (panel.TextScale > 1 + preset * .15f + .01f) panel.ChangeTextSize(-1);
                while (panel.TextScale < 1 + preset * .15f - .01f) panel.ChangeTextSize(1);
                yield return null;
                string label = size.x + "x" + size.y + "-text" + preset;
                CheckNeuralLayout(panel, label, size.x < 1600);
                Check(SelectedTile(panel) == "gamma-2" && panel.DraftDifficulty == "hard" && panel.DraftSearchK == 16 && panel.DraftQWeightCap == 50,
                    "drafts survive resizing " + label);
                Capture("gamma3-chooser-" + label + ".png");
                gamma3Layouts.Add(new { size = label, roomy = panel.RoomyLayout, note = panel.Window.Find("NN note").gameObject.activeSelf,
                    searchHelp = panel.Window.Find("NN search help").gameObject.activeSelf, capHelp = panel.Window.Find("NN Q weight help").gameObject.activeSelf,
                    cardHeight = Box(panel, panel.Tiles.First()).size.y, cardWidth = Box(panel, panel.Tiles.First()).size.x, clipped = Clipped(panel).Count });
            }
        }
        router.Resize(1920, 1080); yield return null; yield return null;
        while (panel.TextScale > 1.16f) panel.ChangeTextSize(-1); while (panel.TextScale < 1.14f) panel.ChangeTextSize(1); yield return null;
        panel.SelectPage(PlayerSelectionPage.V4); yield return null;
        Check(panel.Tiles.Count() == 7 && panel.Filter != null && panel.TemperatureButtons.Length == 0 && panel.DifficultyButtons.Length == 4,
            "V4 page unchanged: six styles, Random, search and four difficulties");
        Capture("gamma3-chooser-v4-1920x1080.png");
        panel.SelectPage(PlayerSelectionPage.Human); yield return null; Capture("gamma3-chooser-human-1920x1080.png");
        panel.SelectPage(PlayerSelectionPage.AlphaTest); yield return null;
        Check(SelectedTile(panel) == "gamma-2" && panel.DraftDifficulty == "hard", "page changes keep the NN draft");
        // Ultra, and its fallback on the V4 page.
        panel.DifficultyButtons[4].onClick.Invoke();
        Check(panel.DraftDifficulty == "ultra" && panel.ApplyButton.interactable && panel.Window.Find("Current AI").GetComponent<TextMeshProUGUI>().text ==
            "Selection: NN · Gamma-2 · Ultra · 11,000 simulations · K = 16 · Q cap 50 · Opening 1.0", "Ultra can be chosen for an NN seat");
        panel.SelectPage(PlayerSelectionPage.V4); yield return null;
        Check(panel.DraftDifficulty == "max" && panel.DifficultyButtons[3].GetComponent<AiControlSurface>().Selected && panel.ApplyButton.interactable,
            "on the V4 page Ultra falls back to Max");
        panel.SelectPage(PlayerSelectionPage.AlphaTest); yield return null;
        panel.DifficultyButtons[4].onClick.Invoke(); yield return null;
        // Cap 64; the other drafts stay.
        panel.QWeightCapButtons[1].onClick.Invoke(); yield return null;
        Check(panel.DraftQWeightCap == 64 && Chosen(panel.QWeightCapButtons, 1) && panel.DraftDifficulty == "ultra" && SelectedTile(panel) == "gamma-2" &&
            panel.Window.Find("Current AI").GetComponent<TextMeshProUGUI>().text ==
            "Selection: NN · Gamma-2 · Ultra · 11,000 simulations · K = 16 · Q cap 64 · Opening 1.0", "Ultra at cap 64");
        CheckNeuralLayout(panel, "cap64-1920x1080", false);
        Capture("gamma3-chooser-ultra-cap64-1920x1080.png");
        panel.ApplyButton.onClick.Invoke(); yield return null;
        var player = Setup.PlayerMetadata[1];
        Check(!AiSelectionPanel.IsOpen && LocalMenu.Choice(player).EntryId == "gamma-2" && LocalMenu.Difficulty(player) == "ultra" &&
            LocalMenu.TableSearchK(player) == 16 && LocalMenu.TableTemperature(player) == 1.0 && LocalMenu.RowLabel(player) == "Gamma-2" &&
            LocalMenu.TableQWeightCap(player) == 64, "Apply seats Gamma-2 at Ultra, K16, 1.0, cap 64");
        Check(row.GetComponentsInChildren<TextMeshProUGUI>(true).Any(t => t.text == "Gamma-2 · Q 64"), "the setup row shows the cap");
        // The setup preferences: version 4, each seat's cap, no search. 1.4.69's (version 3) cap 123, its default then,
        // or no cap reads as 50; its other caps stay; its saved search is read and dropped.
        var preferences = JObject.Parse(((Dictionary<string, string>)typeof(LocalMenu).GetField("TestPreferences", BrassPatch.ReflectionAccess.Flags).GetValue(null))["BrassLocalAI.Setup.v2"]);
        Check((int)preferences["version"] == 4 && (int)preferences["seats"][1]["nn_q_weight_cap"] == 64 && (int)preferences["seats"][0]["nn_q_weight_cap"] == 50 &&
            ((JArray)preferences["seats"]).All(s => s["nn_search_trees"] == null), "the setup preferences keep each seat's cap");
        Check(PreferenceCaps(preferences).Take(2).SequenceEqual(new[] { 50, 64 }), "version 4 reads back as written");
        var v3 = (JObject)preferences.DeepClone(); v3["version"] = 3;
        v3["seats"][0]["nn_q_weight_cap"] = 123; v3["seats"][0]["nn_search_trees"] = "separate"; ((JObject)v3["seats"][2]).Remove("nn_q_weight_cap");
        v3["seats"][3]["nn_q_weight_cap"] = 96; v3["seats"][3]["nn_search_trees"] = "shared";
        Check(PreferenceCaps(v3).SequenceEqual(new[] { 50, 64, 50, 96 }), "1.4.69 preferences: 123 and none move to 50, 64 and 96 stay");
        var v4 = (JObject)preferences.DeepClone(); v4["seats"][0]["nn_q_weight_cap"] = 123;
        Check(PreferenceCaps(v4)[0] == 123, "a cap of 123 chosen in 1.4.70 stays 123");
        v3["seats"][0]["nn_search_trees"] = "both"; var refusedCap = (JObject)preferences.DeepClone(); refusedCap["seats"][1]["nn_q_weight_cap"] = 100;
        Check(PreferenceCaps(v3) == null && PreferenceCaps(refusedCap) == null, "an unknown saved search or cap is refused");
        Capture("gamma3-setup-rows-1920x1080.png");
        row.OpenPicker(); panel = AiSelectionPanel.Active;
        Check(panel.CurrentPage == PlayerSelectionPage.AlphaTest && SelectedTile(panel) == "gamma-2" && panel.DraftDifficulty == "ultra" &&
            panel.DraftQWeightCap == 64 && Chosen(panel.QWeightCapButtons, 1), "reopening shows the seat's model, Ultra and cap 64");
        panel.Tiles.Single(b => b.name == "beta").onClick.Invoke(); panel.Close(); yield return null;
        Check(LocalMenu.Choice(player).EntryId == "gamma-2", "Cancel keeps Gamma-2");

        // A game with Gamma-2 at Ultra and cap 64, Gamma-3 and V4, through save and load. A V4 seat cannot start at Ultra.
        Gamma3Pick(2, "gamma-3", 1); Gamma3Pick(3, "balanced", 0); yield return null;
        Check(LocalMenu.CanStart(menu), "Gamma-2, Gamma-3 and V4 share a table");
        var v4Seat = Setup.PlayerMetadata[3];
        LocalMenu.SelectDifficulty(v4Seat, "ultra"); Check(!LocalMenu.CanStart(menu), "a V4 seat at Ultra cannot start");
        LocalMenu.SelectDifficulty(v4Seat, "easy"); Check(LocalMenu.CanStart(menu), "back at Easy it can");
        var app = menu.StartGame(93312); Check(app != null, "the menu starts the game");
        var state = LocalGameState.Read(app.Metadata);
        history.Repository.Save(app); var loaded = history.Repository.Load(app.Metadata.GameId);
        Check(JToken.DeepEquals(state, LocalGameState.Read(loaded.Metadata)), "save and load keep every seat's model and settings");
        Check(state["assignments"].Any(x => (string)x["model_id"] == gamma2.Model && (string)x["execution"]["difficulty"] == "ultra") &&
            state["assignments"].Any(x => (string)x["model_id"] == gamma.Model && (string)x["execution"]["difficulty"] == "mid"),
            "the save binds Gamma-2 at Ultra and Gamma-3's weights");
        var g2 = state["assignments"].First(x => (string)x["model_id"] == gamma2.Model); var g3 = state["assignments"].First(x => (string)x["model_id"] == gamma.Model);
        Check((int)g2["nn_q_weight_cap"] == 64 && (int)g3["nn_q_weight_cap"] == 50 && g2["nn_search_trees"] == null && g3["nn_search_trees"] == null &&
            NativeGameState.QWeightCap(state, (int)g2["color"]) == 64 && NativeGameState.QWeightCap(state, (int)g3["color"]) == 50,
            "the save binds each NN seat's cap and no search");
        var older = (JObject)g3.DeepClone(); older.Remove("nn_q_weight_cap");
        Check(NativeGameState.QWeightCap(older) == 123, "a seat saved without a cap reads as 123");
        var resigned = (JObject)state.DeepClone();
        resigned["assignment_sha256"] = (string)typeof(MixedGameState).GetMethod("AssignmentHash", BrassPatch.ReflectionAccess.Flags).Invoke(null, new object[] { resigned });
        Check((string)resigned["assignment_sha256"] == (string)state["assignment_sha256"], "the save's signature is recomputed the game's way");
        // A 1.4.69 seat that names separate trees still loads (and plays the shared tree).
        var separate = (JObject)state.DeepClone(); separate["assignments"].First(x => (string)x["model_id"] == gamma2.Model)["nn_search_trees"] = "separate";
        separate["assignment_sha256"] = (string)typeof(MixedGameState).GetMethod("AssignmentHash", BrassPatch.ReflectionAccess.Flags).Invoke(null, new object[] { separate });
        BrassPatch.Persistence.SaveExtensions.Set(loaded.Metadata, separate);
        Check(NativeGameState.QWeightCap(LocalGameState.Read(loaded.Metadata), (int)g2["color"]) == 64, "a 1.4.69 save naming separate trees loads");
        foreach (var change in new Action<JObject>[] { x => x["nn_q_weight_cap"] = 100, x => x["nn_q_weight_cap"] = 0, x => x["nn_search_trees"] = "both" }) {
            var wrong = (JObject)state.DeepClone(); change((JObject)wrong["assignments"].First(x => (string)x["model_id"] == gamma2.Model));
            // Re-signed, so only the setting's own check can refuse it.
            wrong["assignment_sha256"] = (string)typeof(MixedGameState).GetMethod("AssignmentHash", BrassPatch.ReflectionAccess.Flags).Invoke(null, new object[] { wrong });
            BrassPatch.Persistence.SaveExtensions.Set(loaded.Metadata, wrong); bool refused = false;
            try { LocalGameState.Read(loaded.Metadata); } catch (InvalidDataException) { refused = true; }
            Check(refused, "an unknown saved search or cap is refused");
        }
        var bad = (JObject)state.DeepClone(); bad["assignments"].First(x => (string)x["model_id"] == gamma2.Model)["model_id"] = gamma.Model;
        BrassPatch.Persistence.SaveExtensions.Set(loaded.Metadata, bad); bool invalid = false;
        try { LocalGameState.Read(loaded.Metadata); } catch (InvalidDataException) { invalid = true; }
        Check(invalid, "a swapped model is rejected on load");
        File.WriteAllText(Path.Combine(Path.GetDirectoryName(Output), "gamma3-ui-layouts.json"), JArray.FromObject(gamma3Layouts).ToString());
    }
}
