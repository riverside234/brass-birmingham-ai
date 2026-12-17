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

// 1.4.66: Gamma-1 (g12310) and the redesigned NN chooser. The driver runs this under BRASS_GAMMA1_UI_TEST.
// It checks the registry, the package admission and the model input; the chooser's order, defaults, controls,
// hints, keyboard rows and Apply/Cancel; the layout at four resolutions and three text sizes (every control inside
// the window, the rows in order without overlap, no clipped label), with a picture of each; and a game that seats
// Gamma-1, Beta-Plus and V4 through save and load.
public sealed partial class LocalAiUnityDriver
{
    readonly List<object> gamma1Layouts = new List<object>();
    static string SelectedTile(AiSelectionPanel panel)
    { return panel.Tiles.Where(b => b.GetComponent<AiControlSurface>().Selected).Select(b => b.name).SingleOrDefault(); }
    Bounds Box(AiSelectionPanel panel, Component item)
    { return RectTransformUtility.CalculateRelativeRectTransformBounds(panel.Window, item.transform); }
    void Gamma1Pick(int seat, string key, int difficulty)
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
        var controls = panel.Tiles.Concat(panel.DifficultyButtons).Concat(panel.SearchKButtons).Concat(panel.TemperatureButtons).Concat(new[] { panel.ApplyButton }).ToArray();
        foreach (var control in controls) AssertInsideTarget((RectTransform)control.transform, control.name + " " + label);
        foreach (var name in new[] { "NN search help", "NN opening temperature help", "Model caption", "Difficulty caption" })
            AssertInsideTarget(panel.Window.Find(name).GetComponent<RectTransform>(), name + " " + label);
        // Rows from top to bottom, each fully above the next (Unity's y grows upward).
        var rows = new[] { panel.Tiles.ToArray(), panel.DifficultyButtons, panel.SearchKButtons, panel.TemperatureButtons };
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
        foreach (var help in new[] { "NN search help", "NN opening temperature help" })
            Check(Box(panel, panel.Window.Find(help)).min.x > Box(panel, panel.SearchKButtons.Last()).max.x, help + " right of the buttons " + label);
        var clipped = Clipped(panel);
        Check(clipped.Count == 0, "no clipped label " + label + ": " + string.Join(" | ", clipped));
        if (!small) foreach (var tile in panel.Tiles) {
            var description = tile.transform.Find("Description").GetComponent<TextMeshProUGUI>(); description.ForceMeshUpdate();
            Check(!description.isTextOverflowing, "card description in full " + label + ": " + tile.name);
        }
    }
    IEnumerator Gamma1UiCases()
    {
        Call(menu, "CreateNewGameConfiguration"); yield return null;
        while (Get<int>(menu, "_numberOfPlayers") < 4) menu.IncreaseNumberOfPlayers(); menu.SetIntroductoryGame(false); yield return null;

        // Registry, catalog and package.
        var gamma = NativeModel.Gamma1;
        Check(NativeModel.All.Last() == gamma && gamma.Label == "Gamma-1" && gamma.Key == "gamma-1" && gamma.DirectoryName == "gamma1-g12310", "Gamma-1 registered");
        Check(gamma.Enabled && NativeModel.Beta2.Enabled && NativeModel.Beta.Enabled && !NativeModel.Alpha.Enabled && !NativeModel.IL.Enabled, "installed: Gamma-1, Beta-Plus, Beta");
        var entries = AiSelectionCatalog.Entries(AiFamily.AlphaTest);
        Check(entries.Select(e => e.Choice.EntryId).SequenceEqual(new[] { "gamma-1", "beta-2", "beta" }) && entries.All(e => e.Available), "installed models only, newest first");
        Check(entries[0].Badge == "Newest" && entries.Skip(1).All(e => e.Badge == ""), "the newest model is marked");
        Check(AiSelectionCatalog.DefaultNeural("alpha-test") == "gamma-1" && AiSelectionCatalog.DefaultNeural("il") == "gamma-1" && AiSelectionCatalog.DefaultNeural("beta") == "beta",
            "a retired model falls back to the newest; an installed one is kept");
        Check(!AiSelectionCatalog.CanChoose(new AiChoice(AiFamily.AlphaTest, "alpha-test")) && AiSelectionCatalog.CanChoose(new AiChoice(AiFamily.AlphaTest, "gamma-1")), "retired models cannot be chosen");
        foreach (int k in NativePackage.SearchKChoices) foreach (double t in new[] { 1.0, 1.5 }) {
            var package = new NativePackage(gamma.Location, k, t);
            Check(package.ModelSpec == gamma && (string)package.ModelManifest["reward_id"] == gamma.Reward && (string)package.ModelManifest["model_id"] == gamma.Model &&
                (string)package.Policy["method"] == NativePackage.Method && (int)package.Policy["k"] == k, "Gamma-1 package admitted, K" + k + " T" + t);
            var wrong = (JObject)package.ModelManifest.DeepClone(); wrong["reward_id"] = NativeModel.Beta.Reward;
            bool rejected = false; try { NativePackage.ValidateAcceptance((JObject)package.Policy["acceptance"], wrong); } catch (InvalidDataException) { rejected = true; }
            Check(rejected, "Gamma-1 cannot take another reward");
            wrong = (JObject)package.Policy["acceptance"].DeepClone(); wrong["checkpoint_sha256"] = NativeModel.Beta2.Checkpoint;
            rejected = false; try { NativePackage.ValidateAcceptance(wrong, package.ModelManifest); } catch (InvalidDataException) { rejected = true; }
            Check(rejected, "Gamma-1 cannot claim another checkpoint");
        }
        foreach (var model in NativeModel.All.Where(m => m.Enabled)) new NativePackage(model.Location, 16, 1.0);
        var warm = JObject.Parse(File.ReadAllText(Path.Combine(gamma.Location, "warmup.json")));
        var input = NativeInput.FromView((JObject)warm["view"], new[] { 0, 1, 10, 20 }, (JArray)warm["recall"], "neutral", gamma);
        Check((string)input["context"]["model_id"] == gamma.Model && (string)input["context"]["profile_id"] == "gamma1-g12310-neutral/1.0.0" &&
            (string)input["reward"]["version"] == "brass-combined-return/2.0.0" && (double)input["context"]["max_cost"] == .025 &&
            ((JArray)input["ledger"]["spent"]).Values<double>().SequenceEqual(new[] { 0.0, .0025, .025, .025 }), "Gamma-1 input: its identity, the 2.0.0 reward and its debt scale");

        // The chooser.
        var row = Rows()[1].GetComponent<AiSetupRow>();
        row.OpenPicker(); var panel = AiSelectionPanel.Active;
        Check(panel.GetComponentsInChildren<Button>(true).All(b => b.name != "Page Gamma"), "no placeholder Gamma page");
        Check(panel.CurrentPage == PlayerSelectionPage.V4, "a V4 seat opens on its own page");
        panel.SelectPage(PlayerSelectionPage.AlphaTest); yield return null;
        Check(panel.CurrentPage == PlayerSelectionPage.AlphaTest && panel.Filter == null && panel.GridScroll == null, "NN page: cards only, no search box");
        Check(panel.Tiles.Select(b => b.name).SequenceEqual(new[] { "gamma-1", "beta-2", "beta" }) && panel.Tiles.All(b => b.interactable), "three model cards, newest first");
        Check(SelectedTile(panel) == "gamma-1", "a seat new to NN starts on the newest model");
        Check(panel.Tiles.First().transform.Find("Badge/Badge label").GetComponent<TextMeshProUGUI>().text == "Newest", "badge on Gamma-1");
        Check(panel.DifficultyButtons.Length == 4 && panel.SearchKButtons.Length == 3 && panel.TemperatureButtons.Length == 3, "difficulty, K and opening rows");
        for (int i = 0; i < 4; i++) {
            string key = DifficultyCatalog.Keys[i]; var button = panel.DifficultyButtons[i];
            Check(button.GetComponentInChildren<TextMeshProUGUI>().text == DifficultyCatalog.Label(key) &&
                button.transform.Find("Detail").GetComponent<TextMeshProUGUI>().text == (panel.RoomyLayout ? DifficultyCatalog.NativeDetailLong(key) : DifficultyCatalog.NativeDetail(key)),
                "difficulty " + key + " shows simulations and time");
        }
        Check(DifficultyCatalog.NativeDetail("hard") == "7,000 sims · 3–9 s" && DifficultyCatalog.NativeDetailLong("hard") == "7,000 simulations\nabout 3–9 s", "difficulty detail text");
        Check(panel.SearchKButtons.Select(b => b.name).SequenceEqual(new[] { "NN search K8", "NN search K16", "NN search K32" }), "K choices");
        Check(panel.TemperatureButtons.Select(b => b.GetComponentInChildren<TextMeshProUGUI>().text).SequenceEqual(new[] { "1.0", "1.3", "1.5" }), "opening choices");
        var openingHelp = panel.Window.Find("NN opening temperature help").GetComponent<TextMeshProUGUI>().text;
        Check(openingHelp.Contains("First 3 moves") && openingHelp.Contains("then 1.0"), "opening help names the cutoff");
        panel.DifficultyButtons[2].GetComponent<AiChoiceHint>().OnSelect(null);
        Check(panel.Detail == DifficultyCatalog.NativeDescription("hard"), "focus on a difficulty explains it");
        panel.SearchKButtons[2].GetComponent<AiChoiceHint>().OnSelect(null);
        Check(panel.Detail.StartsWith("K = 32: the search compares 32 first moves"), "focus on K explains it");
        panel.Tiles.Last().GetComponent<AiChoiceHint>().OnSelect(null);
        Check(panel.Detail == "Beta · " + NativeModel.Beta.Description, "focus on a card shows its description");
        // Keyboard rows.
        var tiles = panel.Tiles.ToArray();
        Check(tiles[0].navigation.selectOnDown == panel.DifficultyButtons[0] && tiles[1].navigation.selectOnRight == tiles[2] &&
            panel.DifficultyButtons[1].navigation.selectOnUp == tiles[1] && panel.DifficultyButtons[3].navigation.selectOnUp == tiles[2] &&
            panel.SearchKButtons[1].navigation.selectOnUp == panel.DifficultyButtons[1] && panel.TemperatureButtons[2].navigation.selectOnDown == panel.ApplyButton,
            "arrow keys move along and between rows");
        // Drafts.
        panel.Tiles.Single(b => b.name == "beta-2").onClick.Invoke();
        Check(SelectedTile(panel) == "beta-2" && LocalMenu.Choice(row.Player).Family == AiFamily.V4, "a card is a draft until Apply");
        panel.Tiles.Single(b => b.name == "gamma-1").onClick.Invoke();
        panel.DifficultyButtons[2].onClick.Invoke(); panel.SearchKButtons[1].onClick.Invoke(); panel.TemperatureButtons[0].onClick.Invoke();
        Check(panel.ApplyButton.interactable && panel.Window.Find("Current AI").GetComponent<TextMeshProUGUI>().text ==
            "Selection: NN · Gamma-1 · Hard · 7,000 simulations · K = 16 · Opening 1.0", "selection line");

        // Layout and pictures.
        foreach (var size in new[] { new Vector2Int(1600, 900), new Vector2Int(1920, 1080), new Vector2Int(1920, 1200), new Vector2Int(1280, 720) }) {
            router.Resize(size.x, size.y); yield return null; yield return null;
            foreach (int preset in new[] { 0, 1, 2 }) {
                while (panel.TextScale > 1 + preset * .15f + .01f) panel.ChangeTextSize(-1);
                while (panel.TextScale < 1 + preset * .15f - .01f) panel.ChangeTextSize(1);
                yield return null;
                string label = size.x + "x" + size.y + "-text" + preset;
                CheckNeuralLayout(panel, label, size.x < 1600);
                Check(SelectedTile(panel) == "gamma-1" && panel.DraftDifficulty == "hard" && panel.DraftSearchK == 16, "drafts survive resizing " + label);
                Capture("gamma1-chooser-" + label + ".png");
                gamma1Layouts.Add(new { size = label, roomy = panel.RoomyLayout, note = panel.Window.Find("NN note").gameObject.activeSelf, cardHeight = Box(panel, panel.Tiles.First()).size.y, clipped = Clipped(panel).Count });
            }
        }
        router.Resize(1920, 1080); yield return null; yield return null;
        while (panel.TextScale > 1.16f) panel.ChangeTextSize(-1); while (panel.TextScale < 1.14f) panel.ChangeTextSize(1); yield return null;
        panel.SelectPage(PlayerSelectionPage.V4); yield return null;
        Check(panel.Tiles.Count() == 7 && panel.Filter != null && panel.TemperatureButtons.Length == 0, "V4 page unchanged: six styles, Random and search");
        Capture("gamma1-chooser-v4-1920x1080.png");
        panel.SelectPage(PlayerSelectionPage.Human); yield return null; Capture("gamma1-chooser-human-1920x1080.png");
        panel.SelectPage(PlayerSelectionPage.AlphaTest); yield return null;
        Check(SelectedTile(panel) == "gamma-1" && panel.DraftDifficulty == "hard", "page changes keep the NN draft");
        panel.ApplyButton.onClick.Invoke(); yield return null;
        var player = Setup.PlayerMetadata[1];
        Check(!AiSelectionPanel.IsOpen && LocalMenu.Choice(player).EntryId == "gamma-1" && LocalMenu.Difficulty(player) == "hard" &&
            LocalMenu.TableSearchK(player) == 16 && LocalMenu.TableTemperature(player) == 1.0 && LocalMenu.RowLabel(player) == "Gamma-1", "Apply seats Gamma-1 at Hard, K16, 1.0");
        Capture("gamma1-setup-rows-1920x1080.png");
        row.OpenPicker(); panel = AiSelectionPanel.Active;
        Check(panel.CurrentPage == PlayerSelectionPage.AlphaTest && SelectedTile(panel) == "gamma-1", "reopening shows the seat's model");
        panel.Tiles.Single(b => b.name == "beta").onClick.Invoke(); panel.Close(); yield return null;
        Check(LocalMenu.Choice(player).EntryId == "gamma-1", "Cancel keeps Gamma-1");

        // A game with Gamma-1, Beta-Plus and V4, through save and load.
        Gamma1Pick(2, "beta-2", 1); Gamma1Pick(3, "balanced", 0); yield return null;
        Check(LocalMenu.CanStart(menu), "Gamma-1, Beta-Plus and V4 share a table");
        var app = menu.StartGame(93312); Check(app != null, "the menu starts the game");
        var state = LocalGameState.Read(app.Metadata);
        history.Repository.Save(app); var loaded = history.Repository.Load(app.Metadata.GameId);
        Check(JToken.DeepEquals(state, LocalGameState.Read(loaded.Metadata)), "save and load keep every seat's model and settings");
        Check(state["assignments"].Any(x => (string)x["model_id"] == gamma.Model) && state["assignments"].Any(x => (string)x["model_id"] == NativeModel.Beta2.Model), "the save binds Gamma-1's and Beta-Plus's weights");
        var bad = (JObject)state.DeepClone(); bad["assignments"].First(x => (string)x["model_id"] == gamma.Model)["model_id"] = NativeModel.Beta2.Model;
        BrassPatch.Persistence.SaveExtensions.Set(loaded.Metadata, bad); bool invalid = false;
        try { LocalGameState.Read(loaded.Metadata); } catch (InvalidDataException) { invalid = true; }
        Check(invalid, "a swapped model is rejected on load");
        File.WriteAllText(Path.Combine(Path.GetDirectoryName(Output), "gamma1-ui-layouts.json"), JArray.FromObject(gamma1Layouts).ToString());
    }
}
