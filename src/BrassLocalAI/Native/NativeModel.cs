using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Newtonsoft.Json.Linq;

namespace BrassLegacyAI.Native
{
    // Registered models can be selected independently for every seat.
    // The legacy constants/package remain valid for existing Alpha Test games.
    public sealed class NativeModel
    {
        public readonly string Key, Label, Backend, Model, Export, Checkpoint, DirectoryName, Scope, Decision;
        public readonly IReadOnlyList<string> Focuses;
        public readonly string NeutralProfile, Description;
        public readonly string Reward;
        public readonly double InsolvencyCost, MaxCost;
        public static readonly NativeModel Alpha = new NativeModel("alpha-test","Alpha Test",NativePackage.Backend,
            NativePackage.Model,NativePackage.Export,NativePackage.Checkpoint,"alpha-g890","part1-local-alpha-test","user-2026-10-25",NativeFocus.Keys);
        public static readonly NativeModel Beta = new NativeModel("beta","Beta","brass-gumbel-is-mcts/beta-g1290-v1",
            "73fd0aa12a7a6496414b03e106ae52367d865767922aed7b40ea88a7940891ff",
            "1ee3340c0279592eb28cf2ce0bdbd24691e63be60f81d0196984bfc27c921424",
            "ed8edb039a1257d591cc0d2e2b87eb7a2d7aa411ce0f7710a2d7f8ad487dc3b0",
            "beta-g1290","part1-local-beta-test","user-2026-11-01",Array.AsReadOnly(new[]{"neutral"}),
            "beta-g1290-neutral/1.0.0", "Checkpoint g1290 · November 2026. From the first joint training run.");
        public static readonly NativeModel IL = new NativeModel("il","IL","brass-gumbel-is-mcts/il-v11-2-v1",
            "c4cdf78a1b90ae9ade7156878009e34ee355ec71ee67226f3fd8a95d09335a94",
            "a42304fa909cbc833cf258bcbe7d046647a272a6a1424def2e6d968bb079a141",
            "657fe1901ab35d144e5d86e16b42e795d281946829c87bcb8e0245927b70a263",
            "il-v11-2","part1-local-il-test","user-2026-11-02",Array.AsReadOnly(new[]{"neutral"}),
            "il-v11-2-neutral/1.0.0", "Imitation-learning model · Neutral context. Search values combine its win, placement and VP predictions.");
        public static readonly NativeModel Beta2 = new NativeModel("beta-2","Beta-Plus","brass-gumbel-is-mcts/beta2-g1190-v1",
            "d872ea925d6643ee3a3eeec99a52d16c6a78c2de1f757617f1aaaa47d175f864",
            "39a536967350d02ffcaa1b9aea6a3239777bae03783fabb58d4ae38e45bb73f9",
            "f228f4dd7f1a913ea11e908cb2ccb53b76cd14ca302da9e2e5479c505d1294f1",
            "beta2-g1190","part1-local-beta2-test","user-2026-11-10",Array.AsReadOnly(new[]{"neutral"}),
            "beta2-g1190-neutral/1.0.0", "Checkpoint g1190 · November 2026. From the restart training run.",
            "49711b4abaa95940928db567fa76ab654a5d60c417e1b5eca8dbb44ffb5327c1",.0025,.025);
        // 1.4.66: the g12310 checkpoint (user, 2026-12-17). Trained with reward 3.0.0 (the 2.0.0 coefficients, the VP paid
        // in two parts); admitted under Beta-Plus's 2.0.0 search reward. Model is the export's ID under that label
        // (training ID 00c4ab44cd13896b7d79c790f0f3e92d2e4976eeb6c9b3d27f29d081507b4407).
        public static readonly NativeModel Gamma1 = new NativeModel("gamma-1","Gamma-1","brass-gumbel-is-mcts/gamma1-g12310-v1",
            "3a8ca40d9ddb7e64556581a486f914fd4544f07c62954781a64e027d93bf0a5d",
            "ac74a4e8a6e7e75ce33bf991e51d421d4c6daaa94e4cf9f2acca8eb53231d97a",
            "62010412ba2b24f9a6ac10cbd69a425445aef1af209bad69971dcdf36fae5ae1",
            "gamma1-g12310","part1-local-gamma1-test","user-2026-12-17",Array.AsReadOnly(new[]{"neutral"}),
            "gamma1-g12310-neutral/1.0.0", "Checkpoint g12310 · December 2026. From the current run.",
            "49711b4abaa95940928db567fa76ab654a5d60c417e1b5eca8dbb44ffb5327c1",.0025,.025);
        // 1.4.67: the g11870 checkpoint of the same run, the default model (user, 2026-12-17). Admitted like Gamma-1
        // (training ID c30e3cc8dc297b21d9dd3232dbc54c73f88c06d27a1303d3863e116c772730f2).
        public static readonly NativeModel Gamma2 = new NativeModel("gamma-2","Gamma-2","brass-gumbel-is-mcts/gamma2-g11870-v1",
            "144ef8777852ea741f948c31969a323189b5fb95712ecd1db3b7a67f78e03b3c",
            "800b003971eeba0d1d5ea252c371e8cc9f00ead727749a5eb79bb43d3eb914f4",
            "024f02eb71874214e88ab84aeae0bde4cd1990ea8d7d0b0669c533970484d641",
            "gamma2-g11870","part1-local-gamma2-test","user-2026-12-17",Array.AsReadOnly(new[]{"neutral"}),
            "gamma2-g11870-neutral/1.0.0", "Checkpoint g11870 · December 2026. The recommended model for new NN seats.",
            "49711b4abaa95940928db567fa76ab654a5d60c417e1b5eca8dbb44ffb5327c1",.0025,.025);
        // 1.4.70: the g12630 checkpoint of the same run (user, 2026-12-18). Admitted like Gamma-1
        // (training ID 6b2b34bc929ecd59ff6039df7ec65a53a18ed177b9d816ab5635723d194ab612).
        public static readonly NativeModel Gamma3 = new NativeModel("gamma-3","Gamma-3","brass-gumbel-is-mcts/gamma3-g12630-v1",
            "686821119b5b3dc16b366c68a3f2f17ee74e3801737597a0930d821543eba6db",
            "fb3bf48bf351cbbb943c972a8f0eaceffd6c7d200fd42ac59af2eda99e239ccf",
            "ae8dba97e4f34c744b5b59111a9ec9a2f43f53bf15fba3da054bfa24828b0569",
            "gamma3-g12630","part1-local-gamma3-test","user-2026-12-18",Array.AsReadOnly(new[]{"neutral"}),
            "gamma3-g12630-neutral/1.0.0", "Checkpoint g12630 · December 2026. The latest checkpoint of the current run.",
            "49711b4abaa95940928db567fa76ab654a5d60c417e1b5eca8dbb44ffb5327c1",.0025,.025);
        // Add future packaged models here, oldest first; the roster, lookup and seat router share this registry.
        public static readonly IReadOnlyList<NativeModel> All = Array.AsReadOnly(new[]{Alpha,Beta,IL,Beta2,Gamma1,Gamma2,Gamma3});
        // The model a new NN seat starts on (user, 2026-12-17: Gamma-2; kept when Gamma-3 was added).
        public static readonly NativeModel Default = Gamma2;
        // The chooser's order: the default model first, then the others most recently added first.
        public static IEnumerable<NativeModel> Listed { get { return new[]{Default}.Concat(All.Reverse().Where(m=>m!=Default)); } }
        NativeModel(string key,string label,string backend,string model,string export,string checkpoint,string directory,string scope,string decision,IReadOnlyList<string> focuses,
            string neutralProfile=null,string description="Current test neural network (g890). Neutral context; this is not the final trained model.",
            string reward="a84a3fccf2421d40aefc71c80d3b8839cf3ff22900eb6c5b917b821b5bb8d72e",double insolvencyCost=.02,double maxCost=.075)
        { Key=key;Label=label;Backend=backend;Model=model;Export=export;Checkpoint=checkpoint;DirectoryName=directory;Scope=scope;Decision=decision;Focuses=focuses;NeutralProfile=neutralProfile;Description=description;Reward=reward;InsolvencyCost=insolvencyCost;MaxCost=maxCost; }
        public string Location { get { return Path.Combine(NativePackage.GameRoot,"BrassNative",DirectoryName); } }
        public bool Enabled { get { return !File.Exists(Path.Combine(NativePackage.GameRoot,"BrassNative","disabled")) && File.Exists(Path.Combine(Location,"build.json")); } }
        public string Profile(string focus)
        {
            if(this==Alpha)return NativeFocus.Profile(focus);
            if(focus!="neutral")throw new InvalidDataException(Label+" supports neutral context only");
            return NeutralProfile;
        }
        public static NativeModel FromChoice(string choice)
        { return All.FirstOrDefault(m=>m.Key==choice) ?? (NativeFocus.FromChoice(choice)!=null?Alpha:throw new InvalidDataException("Unknown NN selection")); }
        public static NativeModel FromBackend(string backend)
        { return All.FirstOrDefault(m=>m.Backend==backend) ?? throw new InvalidDataException("Unknown saved NN backend"); }
        public static NativeModel FromModel(string model)
        { return All.FirstOrDefault(m=>m.Model==model) ?? throw new InvalidDataException("Unknown NN model"); }
        public static NativeModel FromProfile(string profile)
        {
            foreach(var model in All)foreach(string focus in model.Focuses)if(profile==model.Profile(focus))return model;
            throw new InvalidDataException("Unknown NN request profile");
        }
        public static NativeModel FromDirectory(string directory)
        {
            string name=Path.GetFileName(Path.GetFullPath(directory).TrimEnd(Path.DirectorySeparatorChar));
            return All.FirstOrDefault(m=>m.DirectoryName==name) ?? throw new InvalidDataException("Unknown NN package directory");
        }
        public static bool ValidChoice(string choice) { return All.Any(m=>m.Key==choice); }
        public static bool BetaReceipt(JToken r)
        {
            return r!=null && (string)r["version"]=="migration-utility-readonly-validation/1.0.0" &&
                (string)r["mode"]=="read-only-validation" && (bool?)r["ready"]==true && (bool?)r["completed"]==true &&
                (bool?)r["weights_unchanged"]==true && r["steps"]?.Type==JTokenType.Integer && (int)r["steps"]==0 &&
                (string)r["descriptors"]=="all-unknown" && (string)r["source_model_id"]==Beta.Model &&
                (string)r["reward_id"]=="a84a3fccf2421d40aefc71c80d3b8839cf3ff22900eb6c5b917b821b5bb8d72e" &&
                (string)r["request_id"]=="f56bd03a91e661c5be0f941765ec9420c4729ef6caca0f8d294d61b3d3550670" &&
                (string)r["source_checkpoint_sha256"]=="e14d5b7a4596944ac7dec1b30c676b52ab79beb7bbf2e55a8b8540cc8a312937";
        }
    }
}
