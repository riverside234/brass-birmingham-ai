using System;
using System.Globalization;
using System.IO;
using Newtonsoft.Json.Linq;

namespace BrassLegacyAI
{
    // Execution settings are independent of immutable research profiles and intent IDs.
    public static class DifficultyCatalog
    {
        public const string Version = "local-ai-execution/1.2.0";
        public const string PreviousVersion = "local-ai-execution/1.1.0";
        public const string OriginalVersion = "local-ai-execution/1.0.0";
        public const string Default = "hard";
        public const string Existing = "existing";
        public const int ExistingMilliseconds = 10000;
        // V4 seats choose among Keys; NN seats among NativeKeys, which adds Ultra (1.4.67, 11,000 simulations).
        public static readonly string[] Keys = { "easy", "mid", "hard", "max" };
        public static readonly string[] NativeKeys = { "easy", "mid", "hard", "max", "ultra" };
        // Any known key (saves, preferences, records). Ultra is valid for NN seats only: see Allowed.
        public static bool Contains(string key) { return Array.IndexOf(NativeKeys, key) >= 0; }
        public static bool Allowed(string key, bool neural) { return Array.IndexOf(neural ? NativeKeys : Keys, key) >= 0; }
        public static int Milliseconds(string key)
        {
            switch (key) {
                case "easy": return 4000;
                case "mid": return 8000;
                case "hard": return 10000;
                case "max": return 12000;
                // Ultra is NN-only: the record kept beside the key (an NN seat's turn is its simulations, not this).
                case "ultra": return 14000;
                case Existing: return ExistingMilliseconds;
                default: throw new InvalidDataException("Unknown AI difficulty. The saved game has been preserved.");
            }
        }
        public static string Label(string key)
        {
            switch (key) {
                case "easy": return "Easy"; case "mid": return "Mid"; case "hard": return "Hard"; case "max": return "Max"; case "ultra": return "Ultra"; case Existing: return "Existing";
                default: throw new InvalidDataException("Unknown AI difficulty.");
            }
        }
        public static string Summary(string key) { return Label(key) + " · " + Milliseconds(key) / 1000 + "s"; }
        public static string Description(string key) { return "Allows up to " + Milliseconds(key) / 1000 + " seconds of search for this AI's turn. It may finish sooner. Preparing the board and playing animations can add time."; }
        // 1.4.65: an NN seat searches a fixed number of simulations per turn; its thinking time varies with the
        // position. Legacy (non-NN) seats keep their allowances. Saves keep the key (and the allowance record), so
        // the key alone decides the count and a save stays readable by 1.4.64. 1.4.67 adds Ultra; a save with an Ultra
        // seat needs 1.4.67 (older releases refuse it and keep the save).
        public static int Simulations(string key)
        {
            switch (key) {
                case "easy": return 3000;
                case "mid": return 5000;
                case "hard": return 7000;
                case "max": return 9000;
                case "ultra": return 11000;
                default: throw new InvalidDataException("Unknown NN difficulty. The saved game has been preserved.");
            }
        }
        // Thinking time on this laptop by difficulty: the fastest and slowest search on 15 fixed local positions (K16,
        // worker on the performance cores) across the installed models: Beta-Plus (artifacts/shared-tree/measurement.json),
        // Gamma-1 (artifacts/gamma1/release-1.4.66/qualification.json) and Gamma-2, the default and the slowest
        // (artifacts/gamma2/measurement.json; with 1.4.68's c_scale 0.1 and random seeds artifacts/search-noise/measurement.json,
        // which build-search-noise.py checks against these ranges).
        // 1.4.69: the same ranges hold for separate trees (the 1.4.64 search, half the simulations in each of two trees),
        // measured the same way on Gamma-2 at cap 123 (artifacts/q-cap-trees/measurement.json, which build-q-cap-trees.py
        // checks against these ranges).
        static int[] NativeSeconds(string key)
        {
            switch (key) {
                case "easy": return new[] { 1, 5 }; case "mid": return new[] { 2, 7 }; case "hard": return new[] { 3, 11 }; case "max": return new[] { 4, 14 };
                case "ultra": return new[] { 5, 17 };
                default: throw new InvalidDataException("Unknown NN difficulty.");
            }
        }
        public static string Count(int simulations) { return simulations.ToString("N0", CultureInfo.InvariantCulture); }
        // "3–9 s": the measured thinking-time range on this laptop.
        public static string NativeTime(string key) { var seconds = NativeSeconds(key); return seconds[0] + "–" + seconds[1] + " s"; }
        // "7,000 sims · 3–9 s", the second line of an NN difficulty button (1.4.66 chooser).
        public static string NativeDetail(string key) { return Count(Simulations(key)) + " sims · " + NativeTime(key); }
        // "7k · 3–9 s", the same on a narrow button (1.4.67: five NN difficulties on a short window).
        public static string NativeDetailShort(string key) { return Simulations(key) / 1000 + "k · " + NativeTime(key); }
        // "7,000 simulations\nabout 3–9 s", the same on two lines when the chooser has room.
        public static string NativeDetailLong(string key) { return Count(Simulations(key)) + " simulations\nabout " + NativeTime(key); }
        // "Hard · 7k" on an NN difficulty button.
        public static string NativeButton(string key) { return Label(key) + " · " + Simulations(key) / 1000 + "k"; }
        // "Hard · 7,000 simulations"
        public static string NativeSummary(string key) { return Label(key) + " · " + Count(Simulations(key)) + " simulations"; }
        public static string Summary(string key, bool native) { return native ? NativeSummary(key) : Summary(key); }
        public static string NativeDescription(string key)
        {
            var seconds = NativeSeconds(key);
            return "Searches " + Count(Simulations(key)) + " simulations for this AI's turn. Thinking time depends on the position: about " +
                seconds[0] + "–" + seconds[1] + " s on this laptop.";
        }
        public static JObject Snapshot(string key)
        {
            if (!Contains(key)) throw new InvalidDataException("Select Easy, Mid, Hard, Max or Ultra for a new AI player.");
            return new JObject { ["version"] = Version, ["difficulty"] = key, ["search_ms"] = Milliseconds(key) };
        }
        public static string Read(JToken token)
        {
            var value = token as JObject;
            if (value == null || value.Count != 3 || value["version"]?.Type != JTokenType.String ||
                ((string)value["version"] != Version && (string)value["version"] != PreviousVersion && (string)value["version"] != OriginalVersion) || value["difficulty"]?.Type != JTokenType.String ||
                !Contains((string)value["difficulty"]) || value["search_ms"]?.Type != JTokenType.Integer ||
                (long)value["search_ms"] != RecordedMilliseconds((string)value["version"], (string)value["difficulty"]))
                throw new InvalidDataException("Saved AI difficulty is incomplete or incompatible. The save has been preserved.");
            return (string)value["difficulty"];
        }
        static int RecordedMilliseconds(string version, string key)
        {
            if (version == Version) return Milliseconds(key);
            if (version == OriginalVersion) return PreviousMilliseconds(key);
            // Max did not exist in either previous execution format.
            switch (key) { case "easy": return 6000; case "mid": return 10000; case "hard": return 15000; default: throw new InvalidDataException("Unknown saved AI difficulty."); }
        }
        static int PreviousMilliseconds(string key)
        {
            // Validate old records without rewriting their signed assignments.
            // Named difficulties use the current allowance when play resumes.
            switch (key) { case "easy": return 2000; case "mid": return 5000; case "hard": return 12000; default: throw new InvalidDataException("Unknown AI difficulty."); }
        }
    }
}
