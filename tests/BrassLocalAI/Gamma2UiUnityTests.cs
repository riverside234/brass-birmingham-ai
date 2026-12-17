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

// 1.4.67: Gamma-2 (g11870), the default NN model, and Ultra (11,000 simulations) for NN seats. 1.4.66 brought Gamma-1
// and the redesigned NN chooser; this replaces its test. The driver runs this under BRASS_GAMMA2_UI_TEST.
// 1.4.69: the search row's tree choice (Shared or Separate; the quoted times hold for both), the Q-weight cap row
// (50, 64, 96, 123; 123 by default), and both through Apply, the setup row, preferences and saves.
// It checks the registry, the default and its badge, every installed package's admission with the five counts and
// the model input; the chooser's order, defaults, controls, hints, keyboard rows, the Ultra-to-V4 fallback and
// Apply/Cancel; the layout at four resolutions and three text sizes (every control inside the window, the rows in
// order without overlap, no clipped label), with a picture of each; that a V4 seat cannot start at Ultra; and a game
// that seats Gamma-2 at Ultra, Gamma-1 and V4 through save and load.
public sealed partial class LocalAiUnityDriver
{
    readonly List<object> gamma2Layouts = new List<object>();
    static string SelectedTile(AiSelectionPanel panel)
    { return panel.Tiles.Where(b => b.GetComponent<AiControlSurface>().Selected).Select(b => b.name).SingleOrDefault(); }
    Bounds Box(AiSelectionPanel panel, Component item)
    { return RectTransformUtility.CalculateRelativeRectTransformBounds(panel.Window, item.transform); }
    void Gamma2Pick(int seat, string key, int difficulty)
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
        var controls = panel.Tiles.Concat(panel.DifficultyButtons).Concat(panel.TreeButtons).Concat(panel.SearchKButtons).Concat(panel.QWeightCapButtons)
            .Concat(panel.TemperatureButtons).Concat(new[] { panel.ApplyButton }).ToArray();
        foreach (var control in controls) AssertInsideTarget((RectTransform)control.transform, control.name + " " + label);
        foreach (var name in new[] { "Model caption", "Difficulty caption", "NN search caption", "NN Q weight caption", "NN opening caption" })
            AssertInsideTarget(panel.Window.Find(name).GetComponent<RectTransform>(), name + " " + label);
        // Rows from top to bottom, each fully above the next (Unity's y grows upward). The search row: tree, then K.
        var search = panel.TreeButtons.Concat(panel.SearchKButtons).ToArray();
        var rows = new[] { panel.Tiles.ToArray(), panel.DifficultyButtons, search, panel.QWeightCapButtons, panel.TemperatureButtons };
        for (int r = 0; r + 1 < rows.Length; r++)
            Check(rows[r].Min(b => Box(panel, b).min.y) > rows[r + 1].Max(b => Box(panel, b).max.y), "row " + r + " above row " + (r + 1) + " " + label);
        Check(rows.Last().Min(b => Box(panel, b).min.y) > Box(panel, panel.Window.Find("Current AI")).max.y, "settings above the footer " + label);
        foreach (var row in rows) for (int i = 0; i + 1 < row.Length; i++)
            Check(Box(panel, row[i]).max.x < Box(panel, row[i + 1]).min.x, "no overlap in a row: " + row[i].name + " " + label);
        var note = panel.Window.Find("NN note");
        if (note.gameObject.activeSelf) {
            AssertInsideTarget((RectTransform)note, "note " + label);
            Check(Box(panel, note).max.y < panel.TemperatureButtons.Min(b => Box(panel, b).min.y) && Box(panel, note).min.y > Box(panel, panel.Window.Find("Current AI")).max.y, "note between the settings and the footer " + label);
        }
        // Help beside a row where it fits in full (hidden otherwise); the opening row's always fits.
        Check(panel.Window.Find("NN opening temperature help").gameObject.activeSelf, "opening help shown " + label);
        foreach (var help in new[] { new { name = "NN search help", row = search }, new { name = "NN Q weight help", row = panel.QWeightCapButtons },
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
    IEnumerator Gamma2UiCases()
    {
        Call(menu, "CreateNewGameConfiguration"); yield return null;
        while (Get<int>(menu, "_numberOfPlayers") < 4) menu.IncreaseNumberOfPlayers(); menu.SetIntroductoryGame(false); yield return null;

        // Registry, default, catalog and packages.
        var gamma = NativeModel.Gamma2;
        Check(NativeModel.All.Last() == gamma && NativeModel.Default == gamma && gamma.Label == "Gamma-2" && gamma.Key == "gamma-2" &&
            gamma.DirectoryName == "gamma2-g11870", "Gamma-2 registered as the default");
        Check(gamma.Enabled && NativeModel.Gamma1.Enabled && NativeModel.Beta2.Enabled && NativeModel.Beta.Enabled && !NativeModel.Alpha.Enabled && !NativeModel.IL.Enabled,
            "installed: Gamma-2, Gamma-1, Beta-Plus, Beta");
        var entries = AiSelectionCatalog.Entries(AiFamily.AlphaTest);
        Check(entries.Select(e => e.Choice.EntryId).SequenceEqual(new[] { "gamma-2", "gamma-1", "beta-2", "beta" }) && entries.All(e => e.Available),
            "installed models only, the default first");
        Check(entries[0].Badge == "Default" && entries.Skip(1).All(e => e.Badge == ""), "the default model is marked");
        Check(!NativeModel.Gamma1.Description.Contains("newest"), "Gamma-1 no longer claims to be the newest");
        Check(AiSelectionCatalog.DefaultNeural("alpha-test") == "gamma-2" && AiSelectionCatalog.DefaultNeural("il") == "gamma-2" &&
            AiSelectionCatalog.DefaultNeural("gamma-1") == "gamma-1", "a retired model falls back to the default; an installed one is kept");
        // Ultra: NN seats only; five counts everywhere.
        Check(NativePackage.SimulationChoices.SequenceEqual(new[] { 3000, 5000, 7000, 9000, 11000 }) && NativeJob.TurnMilliseconds(11000) == 45000,
            "five simulation counts; Ultra's turn clock is 44 s plus 1 s");
        Check(DifficultyCatalog.Contains("ultra") && DifficultyCatalog.Allowed("ultra", true) && !DifficultyCatalog.Allowed("ultra", false) &&
            DifficultyCatalog.Keys.Length == 4 && DifficultyCatalog.NativeKeys.Last() == "ultra", "Ultra for NN seats only");
        Check(DifficultyCatalog.Simulations("ultra") == 11000 && DifficultyCatalog.Label("ultra") == "Ultra" &&
            DifficultyCatalog.NativeSummary("ultra") == "Ultra · 11,000 simulations" && DifficultyCatalog.Read(DifficultyCatalog.Snapshot("ultra")) == "ultra",
            "Ultra's count, labels and save record");
        foreach (var model in NativeModel.All.Where(m => m.Enabled)) {
            var package = new NativePackage(model.Location, 16, 1.0);
            Check(((JArray)package.Policy["simulations"]).Values<int>().SequenceEqual(NativePackage.SimulationChoices) &&
                package.Policy["c2_by_simulations"]["11000"] != null, model.Label + " package lists Ultra");
            // 1.4.69: every cap's c2 by count (cap 123 is the 1.4.65-1.4.67 K16 map) and half the count in each separate tree.
            var caps = (JObject)package.Policy["c2_by_q_weight_cap"];
            Check(caps.Properties().Select(p => int.Parse(p.Name)).SequenceEqual(NativePackage.QWeightCapChoices) &&
                ((JObject)caps["123"]).Properties().Select(p => (double)p.Value).SequenceEqual(new[] { .1, .1, .073, .057, .047 }) &&
                (double)caps["50"]["3000"] == .066 && NativePackage.SimulationChoices.All(s => (int)package.Policy["separate_trees"]["simulations_per_tree"][s.ToString()] == s / 2),
                model.Label + " package lists the Q-weight caps and the separate trees");
        }
        Check(NativePackage.QWeightCapChoices.SequenceEqual(new[] { 50, 64, 96, 123 }) && NativePackage.DefaultQWeightCap == 123 &&
            NativePackage.SearchTreeChoices.SequenceEqual(new[] { "shared", "separate" }) && NativePackage.MethodFor("separate") == "separate_trees_v1" &&
            !NativePackage.ValidQWeightCap(0) && !NativePackage.ValidTrees("both"), "Q-weight caps 50-123 (no uncapped choice) and two searches");
        foreach (int k in NativePackage.SearchKChoices) foreach (double t in new[] { 1.0, 1.5 }) {
            var package = new NativePackage(gamma.Location, k, t);
            Check(package.ModelSpec == gamma && (string)package.ModelManifest["reward_id"] == gamma.Reward && (string)package.ModelManifest["model_id"] == gamma.Model &&
                (string)package.Policy["method"] == NativePackage.Method && (int)package.Policy["k"] == k, "Gamma-2 package admitted, K" + k + " T" + t);
            var wrong = (JObject)package.ModelManifest.DeepClone(); wrong["reward_id"] = NativeModel.Beta.Reward;
            bool rejected = false; try { NativePackage.ValidateAcceptance((JObject)package.Policy["acceptance"], wrong); } catch (InvalidDataException) { rejected = true; }
            Check(rejected, "Gamma-2 cannot take another reward");
            wrong = (JObject)package.Policy["acceptance"].DeepClone(); wrong["checkpoint_sha256"] = NativeModel.Gamma1.Checkpoint;
            rejected = false; try { NativePackage.ValidateAcceptance(wrong, package.ModelManifest); } catch (InvalidDataException) { rejected = true; }
            Check(rejected, "Gamma-2 cannot claim another checkpoint");
        }
        var warm = JObject.Parse(File.ReadAllText(Path.Combine(gamma.Location, "warmup.json")));
        var input = NativeInput.FromView((JObject)warm["view"], new[] { 0, 1, 10, 20 }, (JArray)warm["recall"], "neutral", gamma);
        Check((string)input["context"]["model_id"] == gamma.Model && (string)input["context"]["profile_id"] == "gamma2-g11870-neutral/1.0.0" &&
            (string)input["reward"]["version"] == "brass-combined-return/2.0.0" && (double)input["context"]["max_cost"] == .025 &&
            ((JArray)input["ledger"]["spent"]).Values<double>().SequenceEqual(new[] { 0.0, .0025, .025, .025 }), "Gamma-2 input: its identity, the 2.0.0 reward and its debt scale");

        // The chooser.
        var row = Rows()[1].GetComponent<AiSetupRow>();
        row.OpenPicker(); var panel = AiSelectionPanel.Active;
        Check(panel.GetComponentsInChildren<Button>(true).All(b => b.name != "Page Gamma"), "no placeholder Gamma page");
        Check(panel.CurrentPage == PlayerSelectionPage.V4 && panel.DifficultyButtons.Length == 4, "a V4 seat opens on its own page, four difficulties");
        panel.SelectPage(PlayerSelectionPage.AlphaTest); yield return null;
        Check(panel.CurrentPage == PlayerSelectionPage.AlphaTest && panel.Filter == null && panel.GridScroll == null, "NN page: cards only, no search box");
        Check(panel.Tiles.Select(b => b.name).SequenceEqual(new[] { "gamma-2", "gamma-1", "beta-2", "beta" }) && panel.Tiles.All(b => b.interactable),
            "four model cards, the default first");
        Check(SelectedTile(panel) == "gamma-2", "a seat new to NN starts on the default model");
        Check(panel.Tiles.First().transform.Find("Badge/Badge label").GetComponent<TextMeshProUGUI>().text == "Default" &&
            panel.Tiles.Skip(1).All(t => t.transform.Find("Badge") == null), "badge on Gamma-2 only");
        Check(panel.DifficultyButtons.Length == 5 && panel.DifficultyKeys.SequenceEqual(DifficultyCatalog.NativeKeys) &&
            panel.SearchKButtons.Length == 3 && panel.TemperatureButtons.Length == 3, "five difficulties, K and opening rows");
        Check(panel.TreeButtons.Select(Label).SequenceEqual(new[] { "Shared", "Separate" }) && panel.DraftTrees == "shared" && Chosen(panel.TreeButtons, 0),
            "search row: Shared (chosen) and Separate");
        Check(panel.QWeightCapButtons.Select(Label).SequenceEqual(new[] { "50", "64", "96", "123" }) && panel.DraftQWeightCap == 123 && Chosen(panel.QWeightCapButtons, 3),
            "Q-weight cap row: 50, 64, 96, 123 (chosen); no uncapped choice");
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
        panel.DifficultyButtons[4].GetComponent<AiChoiceHint>().OnSelect(null);
        Check(panel.Detail == DifficultyCatalog.NativeDescription("ultra") && panel.Detail.Contains("11,000 simulations"), "focus on Ultra explains it");
        panel.SearchKButtons[2].GetComponent<AiChoiceHint>().OnSelect(null);
        Check(panel.Detail.StartsWith("K = 32: the search compares 32 first moves"), "focus on K explains it");
        panel.TreeButtons[1].GetComponent<AiChoiceHint>().OnSelect(null);
        Check(panel.Detail.StartsWith("Separate trees (the 1.4.64 search)"), "focus on Separate explains it");
        panel.QWeightCapButtons[0].GetComponent<AiChoiceHint>().OnSelect(null);
        Check(panel.Detail.StartsWith("Q weight cap 50:") && panel.Detail.Contains("123 was the cap before 1.4.68"), "focus on a cap explains it");
        panel.Tiles.Last().GetComponent<AiChoiceHint>().OnSelect(null);
        Check(panel.Detail == "Beta · " + NativeModel.Beta.Description, "focus on a card shows its description");
        // Keyboard rows.
        var tiles = panel.Tiles.ToArray();
        Check(tiles[0].navigation.selectOnDown == panel.DifficultyButtons[0] && tiles[2].navigation.selectOnRight == tiles[3] &&
            panel.DifficultyButtons[1].navigation.selectOnUp == tiles[1] && panel.DifficultyButtons[4].navigation.selectOnUp == tiles[3] &&
            tiles[3].navigation.selectOnDown == panel.DifficultyButtons[3] && panel.TreeButtons[1].navigation.selectOnUp == panel.DifficultyButtons[1] &&
            panel.TreeButtons[1].navigation.selectOnRight == panel.SearchKButtons[0] && panel.SearchKButtons[1].navigation.selectOnUp == panel.DifficultyButtons[3] &&
            panel.QWeightCapButtons[0].navigation.selectOnUp == panel.TreeButtons[0] && panel.SearchKButtons[2].navigation.selectOnDown == panel.QWeightCapButtons[3] &&
            panel.QWeightCapButtons[2].navigation.selectOnDown == panel.TemperatureButtons[2] &&
            panel.TemperatureButtons[2].navigation.selectOnDown == panel.ApplyButton, "arrow keys move along and between rows");
        // Drafts.
        panel.Tiles.Single(b => b.name == "gamma-1").onClick.Invoke();
        Check(SelectedTile(panel) == "gamma-1" && LocalMenu.Choice(row.Player).Family == AiFamily.V4, "a card is a draft until Apply");
        panel.Tiles.Single(b => b.name == "gamma-2").onClick.Invoke();
        panel.DifficultyButtons[2].onClick.Invoke(); panel.SearchKButtons[1].onClick.Invoke(); panel.TemperatureButtons[0].onClick.Invoke();
        Check(panel.ApplyButton.interactable && panel.Window.Find("Current AI").GetComponent<TextMeshProUGUI>().text ==
            "Selection: NN · Gamma-2 · Hard · 7,000 simulations · Shared tree · K = 16 · Q cap 123 · Opening 1.0", "selection line");

        // Layout and pictures.
        foreach (var size in new[] { new Vector2Int(1600, 900), new Vector2Int(1920, 1080), new Vector2Int(1920, 1200), new Vector2Int(1280, 720) }) {
            router.Resize(size.x, size.y); yield return null; yield return null;
            foreach (int preset in new[] { 0, 1, 2 }) {
                while (panel.TextScale > 1 + preset * .15f + .01f) panel.ChangeTextSize(-1);
                while (panel.TextScale < 1 + preset * .15f - .01f) panel.ChangeTextSize(1);
                yield return null;
                string label = size.x + "x" + size.y + "-text" + preset;
                CheckNeuralLayout(panel, label, size.x < 1600);
                Check(SelectedTile(panel) == "gamma-2" && panel.DraftDifficulty == "hard" && panel.DraftSearchK == 16 &&
                    panel.DraftTrees == "shared" && panel.DraftQWeightCap == 123, "drafts survive resizing " + label);
                Capture("gamma2-chooser-" + label + ".png");
                gamma2Layouts.Add(new { size = label, roomy = panel.RoomyLayout, note = panel.Window.Find("NN note").gameObject.activeSelf,
                    searchHelp = panel.Window.Find("NN search help").gameObject.activeSelf, capHelp = panel.Window.Find("NN Q weight help").gameObject.activeSelf,
                    cardHeight = Box(panel, panel.Tiles.First()).size.y, cardWidth = Box(panel, panel.Tiles.First()).size.x, clipped = Clipped(panel).Count });
            }
        }
        router.Resize(1920, 1080); yield return null; yield return null;
        while (panel.TextScale > 1.16f) panel.ChangeTextSize(-1); while (panel.TextScale < 1.14f) panel.ChangeTextSize(1); yield return null;
        panel.SelectPage(PlayerSelectionPage.V4); yield return null;
        Check(panel.Tiles.Count() == 7 && panel.Filter != null && panel.TemperatureButtons.Length == 0 && panel.DifficultyButtons.Length == 4,
            "V4 page unchanged: six styles, Random, search and four difficulties");
        Capture("gamma2-chooser-v4-1920x1080.png");
        panel.SelectPage(PlayerSelectionPage.Human); yield return null; Capture("gamma2-chooser-human-1920x1080.png");
        panel.SelectPage(PlayerSelectionPage.AlphaTest); yield return null;
        Check(SelectedTile(panel) == "gamma-2" && panel.DraftDifficulty == "hard", "page changes keep the NN draft");
        // Ultra, and its fallback on the V4 page.
        panel.DifficultyButtons[4].onClick.Invoke();
        Check(panel.DraftDifficulty == "ultra" && panel.ApplyButton.interactable && panel.Window.Find("Current AI").GetComponent<TextMeshProUGUI>().text ==
            "Selection: NN · Gamma-2 · Ultra · 11,000 simulations · Shared tree · K = 16 · Q cap 123 · Opening 1.0", "Ultra can be chosen for an NN seat");
        panel.SelectPage(PlayerSelectionPage.V4); yield return null;
        Check(panel.DraftDifficulty == "max" && panel.DifficultyButtons[3].GetComponent<AiControlSurface>().Selected && panel.ApplyButton.interactable,
            "on the V4 page Ultra falls back to Max");
        panel.SelectPage(PlayerSelectionPage.AlphaTest); yield return null;
        panel.DifficultyButtons[4].onClick.Invoke(); yield return null;
        Capture("gamma2-chooser-ultra-1920x1080.png");
        // 1.4.69: Separate trees and cap 64; the other drafts and the difficulty buttons' quotes (they hold for both) stay.
        panel.TreeButtons[1].onClick.Invoke(); yield return null;
        Check(panel.DraftTrees == "separate" && Chosen(panel.TreeButtons, 1) && panel.DraftDifficulty == "ultra" && SelectedTile(panel) == "gamma-2" &&
            Chosen(panel.DifficultyButtons, 4) && panel.Detail.StartsWith("Separate trees (the 1.4.64 search)") &&
            Enumerable.Range(0, 5).All(i => DetailText(panel.DifficultyButtons[i].transform.Find("Detail").GetComponent<TextMeshProUGUI>().text, DifficultyCatalog.NativeKeys[i])),
            "Separate: chosen and explained; the difficulty buttons keep their quotes");
        panel.QWeightCapButtons[1].onClick.Invoke();
        Check(panel.DraftQWeightCap == 64 && Chosen(panel.QWeightCapButtons, 1) && panel.Window.Find("Current AI").GetComponent<TextMeshProUGUI>().text ==
            "Selection: NN · Gamma-2 · Ultra · 11,000 simulations · Separate trees · K = 16 · Q cap 64 · Opening 1.0", "Separate trees at cap 64");
        CheckNeuralLayout(panel, "separate-1920x1080", false);
        Capture("q-cap-trees-chooser-separate-1920x1080.png");
        panel.ApplyButton.onClick.Invoke(); yield return null;
        var player = Setup.PlayerMetadata[1];
        Check(!AiSelectionPanel.IsOpen && LocalMenu.Choice(player).EntryId == "gamma-2" && LocalMenu.Difficulty(player) == "ultra" &&
            LocalMenu.TableSearchK(player) == 16 && LocalMenu.TableTemperature(player) == 1.0 && LocalMenu.RowLabel(player) == "Gamma-2" &&
            LocalMenu.TableTrees(player) == "separate" && LocalMenu.TableQWeightCap(player) == 64, "Apply seats Gamma-2 at Ultra, K16, 1.0, separate trees, cap 64");
        Check(row.GetComponentsInChildren<TextMeshProUGUI>(true).Any(t => t.text == "Gamma-2 · Separate · Q 64"), "the setup row shows the search and cap");
        var preferences = JObject.Parse(((Dictionary<string, string>)typeof(LocalMenu).GetField("TestPreferences", BrassPatch.ReflectionAccess.Flags).GetValue(null))["BrassLocalAI.Setup.v2"]);
        Check((string)preferences["seats"][1]["nn_search_trees"] == "separate" && (int)preferences["seats"][1]["nn_q_weight_cap"] == 64 &&
            (int)preferences["seats"][0]["nn_q_weight_cap"] == 123, "the setup preferences keep each seat's search and cap");
        Capture("gamma2-setup-rows-1920x1080.png");
        row.OpenPicker(); panel = AiSelectionPanel.Active;
        Check(panel.CurrentPage == PlayerSelectionPage.AlphaTest && SelectedTile(panel) == "gamma-2" && panel.DraftDifficulty == "ultra" &&
            panel.DraftTrees == "separate" && panel.DraftQWeightCap == 64 && Chosen(panel.TreeButtons, 1) && Chosen(panel.QWeightCapButtons, 1),
            "reopening shows the seat's model, Ultra, separate trees and cap 64");
        panel.Tiles.Single(b => b.name == "beta").onClick.Invoke(); panel.Close(); yield return null;
        Check(LocalMenu.Choice(player).EntryId == "gamma-2", "Cancel keeps Gamma-2");

        // A game with Gamma-2 at Ultra, Gamma-1 and V4, through save and load. A V4 seat cannot start at Ultra.
        Gamma2Pick(2, "gamma-1", 1); Gamma2Pick(3, "balanced", 0); yield return null;
        Check(LocalMenu.CanStart(menu), "Gamma-2, Gamma-1 and V4 share a table");
        var v4 = Setup.PlayerMetadata[3];
        LocalMenu.SelectDifficulty(v4, "ultra"); Check(!LocalMenu.CanStart(menu), "a V4 seat at Ultra cannot start");
        LocalMenu.SelectDifficulty(v4, "easy"); Check(LocalMenu.CanStart(menu), "back at Easy it can");
        var app = menu.StartGame(93312); Check(app != null, "the menu starts the game");
        var state = LocalGameState.Read(app.Metadata);
        history.Repository.Save(app); var loaded = history.Repository.Load(app.Metadata.GameId);
        Check(JToken.DeepEquals(state, LocalGameState.Read(loaded.Metadata)), "save and load keep every seat's model and settings");
        Check(state["assignments"].Any(x => (string)x["model_id"] == gamma.Model && (string)x["execution"]["difficulty"] == "ultra") &&
            state["assignments"].Any(x => (string)x["model_id"] == NativeModel.Gamma1.Model), "the save binds Gamma-2 at Ultra and Gamma-1's weights");
        var g2 = state["assignments"].First(x => (string)x["model_id"] == gamma.Model); var g1 = state["assignments"].First(x => (string)x["model_id"] == NativeModel.Gamma1.Model);
        Check((string)g2["nn_search_trees"] == "separate" && (int)g2["nn_q_weight_cap"] == 64 && (string)g1["nn_search_trees"] == "shared" && (int)g1["nn_q_weight_cap"] == 123 &&
            NativeGameState.Trees(state, (int)g2["color"]) == "separate" && NativeGameState.QWeightCap(state, (int)g2["color"]) == 64,
            "the save binds each NN seat's search and cap");
        var older = (JObject)g1.DeepClone(); older.Remove("nn_search_trees"); older.Remove("nn_q_weight_cap");
        Check(NativeGameState.Trees(older) == "shared" && NativeGameState.QWeightCap(older) == 123, "a seat saved before 1.4.69 reads as the shared tree at cap 123");
        var resigned = (JObject)state.DeepClone();
        resigned["assignment_sha256"] = (string)typeof(MixedGameState).GetMethod("AssignmentHash", BrassPatch.ReflectionAccess.Flags).Invoke(null, new object[] { resigned });
        Check((string)resigned["assignment_sha256"] == (string)state["assignment_sha256"], "the save's signature is recomputed the game's way");
        foreach (var change in new Action<JObject>[] { x => x["nn_q_weight_cap"] = 100, x => x["nn_q_weight_cap"] = 0, x => x["nn_search_trees"] = "both" }) {
            var wrong = (JObject)state.DeepClone(); change((JObject)wrong["assignments"].First(x => (string)x["model_id"] == gamma.Model));
            // Re-signed, so only the setting's own check can refuse it.
            wrong["assignment_sha256"] = (string)typeof(MixedGameState).GetMethod("AssignmentHash", BrassPatch.ReflectionAccess.Flags).Invoke(null, new object[] { wrong });
            BrassPatch.Persistence.SaveExtensions.Set(loaded.Metadata, wrong); bool refused = false;
            try { LocalGameState.Read(loaded.Metadata); } catch (InvalidDataException) { refused = true; }
            Check(refused, "an unknown saved search or cap is refused");
        }
        var bad = (JObject)state.DeepClone(); bad["assignments"].First(x => (string)x["model_id"] == gamma.Model)["model_id"] = NativeModel.Gamma1.Model;
        BrassPatch.Persistence.SaveExtensions.Set(loaded.Metadata, bad); bool invalid = false;
        try { LocalGameState.Read(loaded.Metadata); } catch (InvalidDataException) { invalid = true; }
        Check(invalid, "a swapped model is rejected on load");
        File.WriteAllText(Path.Combine(Path.GetDirectoryName(Output), "gamma2-ui-layouts.json"), JArray.FromObject(gamma2Layouts).ToString());
    }
}
