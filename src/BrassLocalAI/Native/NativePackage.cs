using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using Newtonsoft.Json.Linq;

namespace BrassLegacyAI.Native
{
    // This admission is deliberately model-specific and independent of measured
    // readiness. Never alter the research manifest's null calibration receipt.
    public sealed class NativePackage
    {
        // 1.4.65: one shared search tree for a fixed number of simulations (shared_tree_v1). 1.4.66 adds Gamma-1; 1.4.67 Gamma-2 and Ultra.
        // 1.4.69: each NN seat may search with the 1.4.64 separate trees instead, and cap the Q weight.
        public const string Protocol = "brass-local-native/2.0.0";
        public const string Method = "shared_tree_v1";
        public const string SeparateMethod = "separate_trees_v1";
        // 1.4.69: an NN seat's search: "shared" (one tree, the default) or "separate" (two trees pooled at the root, 1.4.64).
        public static readonly IReadOnlyList<string> SearchTreeChoices = Array.AsReadOnly(new[]{"shared","separate"});
        public static bool ValidTrees(string trees) { return trees!=null && SearchTreeChoices.Contains(trees); }
        public static string MethodFor(string trees) { if(!ValidTrees(trees))throw new ArgumentOutOfRangeException("trees"); return trees=="separate"?SeparateMethod:Method; }
        // 1.4.69: every NN seat searches with a Q-weight cap: c2 = min(c_scale 0.1, cap / (c1 + f·S)) holds the final root
        // pick's Q weight c2·(c1 + max N) near the cap (the policy's c2_by_q_weight_cap). 123 is the default, the weight
        // 1.4.65-1.4.67 held; saves and preferences from before 1.4.69 read as 123.
        public static readonly IReadOnlyList<int> QWeightCapChoices = Array.AsReadOnly(new[]{50,64,96,123});
        public const int DefaultQWeightCap = 123;
        public static bool ValidQWeightCap(int cap) { return QWeightCapChoices.Contains(cap); }
        public const string Backend = "brass-gumbel-is-mcts/alpha-g890-v1";
        public const string Model = "1145fecba3289511df1c518bb71fbfb5b2f6df351777151a5eb999b89cba0761";
        public const string Export = "64e4a8340f4beb7bbc4ee70219b5e461b1185bcde9e25c4bfc78e30936c91ae9";
        public const string Checkpoint = "ecad3b932a8dd9d3b5d0cc49b5e9bb94a9e98b4536ffdc86a44179d003995cb8";
        public const string Profile = "alpha-test-g890-neutral/1.0.0";
        public readonly string Directory, Source, PolicyHash, PolicyPath;
        public readonly NativeModel ModelSpec;
        public readonly int SearchK;
        public readonly double Temperature;
        public static readonly IReadOnlyList<int> SearchKChoices = Array.AsReadOnly(new[]{8,16,32});
        public static readonly IReadOnlyList<double> OpeningTemperatureChoices = Array.AsReadOnly(new[]{1.0,1.3,1.5});
        // Simulations per turn: Easy, Mid, Hard, Max, Ultra (DifficultyCatalog.Simulations).
        public static readonly IReadOnlyList<int> SimulationChoices = Array.AsReadOnly(DifficultyCatalog.NativeKeys.Select(DifficultyCatalog.Simulations).ToArray());
        public static bool ValidSearchK(int searchK) { return SearchKChoices.Contains(searchK); }
        public static bool ValidSimulations(int simulations) { return SimulationChoices.Contains(simulations); }
        public static bool ValidTemperature(double temperature) { return OpeningTemperatureChoices.Contains(temperature); }
        // Older preferences and signed saves can still name the former warmest choice.
        internal static double UpgradeOpeningTemperature(double temperature) { return temperature==2.0?1.5:temperature; }
        public readonly JObject Policy, ModelManifest;
        public static string GameRoot { get { return Path.GetFullPath(Path.Combine(Path.GetDirectoryName(typeof(NativePackage).Assembly.Location), "../..")); } }
        public static string Location { get { return Path.Combine(GameRoot, "BrassNative", "alpha-g890"); } }
        public static bool Enabled { get { return NativeModel.All.Any(m=>m.Enabled); } }
        public static string Hash(string path) { using(var sha=SHA256.Create()) using(var stream=File.OpenRead(path)) return BitConverter.ToString(sha.ComputeHash(stream)).Replace("-", "").ToLowerInvariant(); }
        public NativePackage(string directory) : this(directory,16) { }
        public NativePackage(string directory,int searchK)
            : this(directory,searchK,1.0) { }
        public NativePackage(string directory,int searchK,double temperature)
        {
            if(!ValidSearchK(searchK))throw new InvalidDataException("Unsupported NN search K");
            SearchK=searchK;
            // The archived T1.5 policies are still readable. Live jobs use
            // the T1.0 package with an opening override on the request.
            if(temperature!=1.0 && temperature!=1.5)throw new InvalidDataException("Unsupported package temperature");
            Temperature=temperature;
            Directory=Path.GetFullPath(directory);
            ModelSpec=NativeModel.FromDirectory(Directory);
            var build=JObject.Parse(File.ReadAllText(Path.Combine(Directory,"build.json")));
            if((string)build["format"]!="brass-local-package/1.0.0" || (string)build["backend"]!=ModelSpec.Backend ||
                (string)build["target"]!="x86_64-pc-windows-gnu" || (string)build["scope"]!=ModelSpec.Scope.Substring("part1-".Length)) throw new InvalidDataException("Unsupported native package");
            var files=(JArray)build["files"];
            string[] required={"brass-ai-local.exe","policy.json","policy-k8.json","policy-k32.json","policy-t15.json","policy-k8-t15.json","policy-k32-t15.json","warmup.json","model/manifest.json","model/model.json","model/model.onnx","model/onnxruntime.dll"};
            if(files.Count!=required.Length || required.Any(n=>files.Count(f=>(string)f["path"]==n)!=1)) throw new InvalidDataException("Incomplete native package");
            foreach(var file in files) {
                string name=(string)file["path"];
                if(!required.Contains(name) || Hash(Path.Combine(Directory,name))!=(string)file["sha256"]) throw new InvalidDataException("Native package file changed");
            }
            Source=(string)build["source_sha256"];
            string policyName=searchK==16?"policy":"policy-k"+searchK;
            if(temperature==1.5)policyName+="-t15";
            PolicyPath=Path.Combine(Directory,policyName+".json"); PolicyHash=Hash(PolicyPath);
            Policy=JObject.Parse(File.ReadAllText(PolicyPath));
            ModelManifest=JObject.Parse(File.ReadAllText(Path.Combine(Directory,"model/manifest.json")));
            ValidateAcceptance((JObject)Policy["acceptance"],ModelManifest);
            if((string)ModelManifest["model_id"]!=ModelSpec.Model || (string)Policy["protocol"]!=Protocol || (string)Policy["backend"]!=ModelSpec.Backend ||
                (string)Policy["model_manifest_sha256"]!=Hash(Path.Combine(Directory,"model/manifest.json"))) throw new InvalidDataException("Native package contract changed");
            if(Policy["k"]?.Type!=JTokenType.Integer || (int)Policy["k"]!=searchK)throw new InvalidDataException("NN search K differs");
            if((string)Policy["method"]!=Method)throw new InvalidDataException("Unsupported local search method");
            var simulations=Policy["simulations"] as JArray;
            var c2=Policy["c2_by_simulations"] as JObject;
            if(simulations==null || simulations.Count!=SimulationChoices.Count || simulations.Any(s=>s.Type!=JTokenType.Integer) ||
                !simulations.Select(s=>(int)s).SequenceEqual(SimulationChoices) || c2==null || c2.Count!=SimulationChoices.Count ||
                SimulationChoices.Any(s=>c2[s.ToString(System.Globalization.CultureInfo.InvariantCulture)]==null))
                throw new InvalidDataException("NN simulation choices differ");
            if(Policy["deadline_ms_per_simulation"]?.Type!=JTokenType.Integer || (int)Policy["deadline_ms_per_simulation"]!=NativeJob.DeadlineMillisecondsPerSimulation)
                throw new InvalidDataException("NN search cap differs");
            var caps=Policy["c2_by_q_weight_cap"] as JObject;
            if(caps==null || caps.Count!=QWeightCapChoices.Count || QWeightCapChoices.Any(c=>!CountMap(caps[Key(c)],JTokenType.Float)))
                throw new InvalidDataException("NN Q-weight caps differ");
            if(!CountMap(Policy["separate_trees"]?["simulations_per_tree"],JTokenType.Integer))
                throw new InvalidDataException("NN separate-trees search differs");
            if(((double?)Policy["policy_temperature"]??1.0)!=temperature)throw new InvalidDataException("NN policy temperature differs");
        }
        static string Key(int value) { return value.ToString(System.Globalization.CultureInfo.InvariantCulture); }
        // A value of the given type for every simulation count, and nothing else.
        static bool CountMap(JToken token,JTokenType type)
        {
            var map=token as JObject;
            return map!=null && map.Count==SimulationChoices.Count && SimulationChoices.All(s=>map[Key(s)]?.Type==type);
        }
        public static void ValidateAcceptance(JObject acceptance,JObject model)
        {
            if(model==null)throw new InvalidDataException("Missing NN manifest");
            var spec=NativeModel.FromModel((string)model["model_id"]);
            if((string)model["reward_id"]!=spec.Reward || (double?)model["max_cost"]!=spec.MaxCost)
                throw new InvalidDataException("NN reward identity differs from its registered checkpoint");
            if(spec==NativeModel.IL || spec==NativeModel.Beta2 || spec==NativeModel.Gamma1 || spec==NativeModel.Gamma2) {
                if(acceptance==null || (string)acceptance["version"]!="brass-local-utility-acceptance/1.0.0" ||
                    (string)acceptance["scope"]!=spec.Scope || (string)acceptance["decision"]!=spec.Decision ||
                    (string)acceptance["model_id"]!=spec.Model || (string)acceptance["export_sha256"]!=spec.Export ||
                    (string)model["export_sha256"]!=spec.Export || (string)acceptance["checkpoint_sha256"]!=spec.Checkpoint ||
                    (string)model["checkpoint_sha256"]!=spec.Checkpoint || (bool?)acceptance["final_model"]!=false ||
                    (bool?)model["mechanical_only"]!=true || model["utility_calibration"]?.Type!=JTokenType.Null ||
                    acceptance["utility_calibration"]?.Type!=JTokenType.Null)
                    throw new InvalidDataException(spec.Label+" lacks its exact local export acceptance");
                return;
            }
            if(spec==NativeModel.Beta) {
                if(acceptance==null || (string)acceptance["version"]!="brass-local-utility-acceptance/1.0.0" ||
                    (string)acceptance["scope"]!=spec.Scope || (string)acceptance["decision"]!=spec.Decision ||
                    (string)acceptance["model_id"]!=spec.Model || (string)model["model_id"]!=spec.Model ||
                    (string)acceptance["export_sha256"]!=spec.Export || (string)model["export_sha256"]!=spec.Export ||
                    (string)acceptance["checkpoint_sha256"]!=spec.Checkpoint || (string)model["checkpoint_sha256"]!=spec.Checkpoint ||
                    (bool?)acceptance["final_model"]!=false || (bool?)model["mechanical_only"]!=false ||
                    !NativeModel.BetaReceipt(model["utility_calibration"]) || !JToken.DeepEquals(acceptance["utility_calibration"],model["utility_calibration"]))
                    throw new InvalidDataException("Beta lacks its exact read-only utility validation");
                return;
            }
            if(acceptance==null || model==null || (string)acceptance["version"]!="brass-local-utility-acceptance/1.0.0" ||
                (string)acceptance["scope"]!="part1-local-alpha-test" || (string)acceptance["decision"]!="user-2026-10-25" ||
                (string)acceptance["model_id"]!=Model || (string)acceptance["export_sha256"]!=Export || (string)acceptance["checkpoint_sha256"]!=Checkpoint ||
                (bool?)acceptance["final_model"]!=false || acceptance["utility_calibration"]?.Type!=JTokenType.Null ||
                (string)model["model_id"]!=Model || (string)model["export_sha256"]!=Export || (string)model["checkpoint_sha256"]!=Checkpoint ||
                model["utility_calibration"]?.Type!=JTokenType.Null || (bool?)model["mechanical_only"]!=true)
                throw new InvalidDataException("Model has no exact local utility-head acceptance");
        }
    }
}
