using System;
using System.IO;
using System.Linq;
using BrassHost;
using BrassApplication.AI;
using BrassApplication.Game;
using BrassPatch.Persistence;
using Newtonsoft.Json.Linq;

namespace BrassLegacyAI.Native
{
    public sealed class NativeTurnClock
    {
        static readonly System.Runtime.CompilerServices.ConditionalWeakTable<BrassApplicationGame,NativeTurnClock> clocks = new System.Runtime.CompilerServices.ConditionalWeakTable<BrassApplicationGame,NativeTurnClock>();
        string turn;
        public readonly string Instance=Guid.NewGuid().ToString("N");
        public System.Diagnostics.Stopwatch Clock=new System.Diagnostics.Stopwatch();
        int? deadlineMilliseconds;
        public int BindDeadline(int milliseconds) {
            if(milliseconds<0)throw new ArgumentOutOfRangeException("milliseconds");
            deadlineMilliseconds=deadlineMilliseconds.HasValue?Math.Min(deadlineMilliseconds.Value,milliseconds):milliseconds;
            return deadlineMilliseconds.Value;
        }
        public static NativeTurnClock For(BrassApplicationGame app,int actor,bool debt)
        {
            var value=clocks.GetValue(app,g=>new NativeTurnClock());var c=app.Game.GameProgressInformation;
            string key=c.CurrentGameEra+":"+c.CurrentRoundNumber+":"+c.CurrentTurnNumber+":"+actor+":"+debt;
            if(value.turn!=key){value.turn=key;value.Clock=new System.Diagnostics.Stopwatch();value.deadlineMilliseconds=null;}
            return value;
        }
    }
    public static class NativeGameState
    {
        public const string Format="brass-local-native-save/1.0.0";
        // Envelope detection is separate from dispatch, which always reads the actor's row.
        public static bool IsNative(JObject state) {return MixedGameState.IsMixed(state) || (string)state?["format"]==Format || NativeModel.All.Any(m=>m.Backend==(string)state?["runtime"]);}
        public static NativeModel Model(JObject state) { return NativeModel.FromBackend((string)state?["runtime"]); }
        public static NativeModel Model(JObject state,int color)
        { return NativeModel.FromBackend((string)LocalGameState.Assignment(state,color)["backend"]); }
        public static int SearchK(JObject state,int color)
        { return SearchK(MixedGameState.IsMixed(state)?LocalGameState.Assignment(state,color):state); }
        public static double Temperature(JObject state,int color)
        { return Temperature(MixedGameState.IsMixed(state)?LocalGameState.Assignment(state,color):state); }
        public static int QWeightCap(JObject state,int color)
        { return QWeightCap(MixedGameState.IsMixed(state)?LocalGameState.Assignment(state,color):state); }
        public static string Trees(JObject state,int color)
        { return Trees(MixedGameState.IsMixed(state)?LocalGameState.Assignment(state,color):state); }
        // 1.4.69: a seat's Q-weight cap and search. Saves from 1.4.68 and earlier have neither: the default cap 123, one shared tree.
        public static int QWeightCap(JObject state)
        {
            var cap=state["nn_q_weight_cap"];
            if(cap==null)return NativePackage.DefaultQWeightCap;
            if(cap.Type!=JTokenType.Integer || !NativePackage.ValidQWeightCap((int)cap))throw new InvalidDataException("Unsupported saved NN Q-weight cap");
            return (int)cap;
        }
        public static string Trees(JObject state)
        {
            var trees=state["nn_search_trees"];
            if(trees==null)return "shared";
            if(trees.Type!=JTokenType.String || !NativePackage.ValidTrees((string)trees))throw new InvalidDataException("Unsupported saved NN search");
            return (string)trees;
        }
        public static double SearchTemperature(JObject state,int color,JObject context)
        {
            // The standard four-player Canal opening gives every seat one
            // action in round one and two in round two. The full second turn
            // fits inside the opening even when the worker plans both actions.
            int round=(int)context["round"];
            return (string)context["phase"]=="action" && (string)context["era"]=="CanalEra" && (round==1 || round==2)
                ? Temperature(state,color) : 1.0;
        }
        public static bool Supported(GameMetadata metadata) {return metadata!=null && (int)metadata.GameStartConfiguration.NumberOfPlayers==4 && !metadata.GameStartConfiguration.IsIntroductoryGame;}
        static string AssignmentHash(JObject s) {
            var bound=new JObject{["format"]=s["format"],["runtime"]=s["runtime"],["family"]=s["family"],
                ["rules"]=s["rules"],["schema"]=s["schema"],["configuration"]=s["configuration"],["assignments"]=s["assignments"]};
            if(s["nn_search_k"]!=null)bound["nn_search_k"]=s["nn_search_k"].DeepClone();
            if(s["nn_temperature"]!=null)bound["nn_temperature"]=s["nn_temperature"].DeepClone();
            if(s["nn_q_weight_cap"]!=null)bound["nn_q_weight_cap"]=s["nn_q_weight_cap"].DeepClone();
            if(s["nn_search_trees"]!=null)bound["nn_search_trees"]=s["nn_search_trees"].DeepClone();
            return Wire.Hash(bound);
        }
        public static int SearchK(JObject state)
        {
            var k=state["nn_search_k"];
            if(k==null)return 16; // Pre-selector saves retain the installed K16 default.
            if(k.Type!=JTokenType.Integer || !NativePackage.ValidSearchK((int)k))throw new InvalidDataException("Unsupported saved NN search K");
            return (int)k;
        }
        public static JObject Create(GameMetadata metadata,Func<PlayerMetadata,string> difficulty)
        { return Create(metadata,difficulty,16); }
        public static JObject Create(GameMetadata metadata,Func<PlayerMetadata,string> difficulty,int searchK)
        { return Create(metadata,difficulty,searchK,1.0); }
        public static double Temperature(JObject state)
        {
            var temperature=state["nn_temperature"];
            if(temperature==null)return 1.0;
            if(temperature.Type!=JTokenType.Integer && temperature.Type!=JTokenType.Float)
                throw new InvalidDataException("Unsupported saved NN temperature");
            double effective=NativePackage.UpgradeOpeningTemperature((double)temperature);
            if(!NativePackage.ValidTemperature(effective))throw new InvalidDataException("Unsupported saved NN temperature");
            return effective;
        }
        public static JObject Create(GameMetadata metadata,Func<PlayerMetadata,string> difficulty,int searchK,double temperature)
        { return Create(metadata,difficulty,searchK,temperature,p=>"neutral"); }
        public static string Focus(JObject state,int color)
        {
            var row=state["assignments"].Single(r=>(int)r["color"]==color);
            var token=row["nn_focus"];
            if(token==null)return "neutral"; // Pre-tag saves retain neutral context.
            if(token.Type!=JTokenType.String || !NativeFocus.Valid((string)token))throw new InvalidDataException("Unsupported saved NN industry focus");
            return (string)token;
        }
        public static JObject Create(GameMetadata metadata,Func<PlayerMetadata,string> difficulty,int searchK,double temperature,Func<PlayerMetadata,string> focus)
        { return Create(metadata,difficulty,searchK,temperature,focus,NativeModel.Alpha); }
        public static JObject Create(GameMetadata metadata,Func<PlayerMetadata,string> difficulty,int searchK,double temperature,NativeModel model)
        { return Create(metadata,difficulty,searchK,temperature,p=>"neutral",model); }
        public static JObject Create(GameMetadata metadata,Func<PlayerMetadata,string> difficulty,int searchK,double temperature,Func<PlayerMetadata,string> focus,NativeModel model)
        { return Create(metadata,difficulty,searchK,temperature,focus,model,NativePackage.DefaultQWeightCap,"shared"); }
        // 1.4.69: a table-wide Q-weight cap and search, written only when not the defaults (1.4.68 reads a default table).
        public static JObject Create(GameMetadata metadata,Func<PlayerMetadata,string> difficulty,int searchK,double temperature,Func<PlayerMetadata,string> focus,NativeModel model,int qWeightCap,string trees)
        {
            if(!NativePackage.ValidQWeightCap(qWeightCap))throw new InvalidDataException("Unsupported NN Q-weight cap");
            if(!NativePackage.ValidTrees(trees))throw new InvalidDataException("Unsupported NN search");
            if(!Supported(metadata))throw new InvalidDataException("Alpha Test requires standard four-player rules");
            if(!NativePackage.ValidSearchK(searchK))throw new InvalidDataException("Unsupported NN search K");
            if(!NativePackage.ValidTemperature(temperature))throw new InvalidDataException("Unsupported NN temperature");
            var rows=new JArray(metadata.PlayerMetadata.Select(p=>{
                var r=new JObject{["color"]=(int)p.PlayerStartConfiguration.Color,["sitting_order"]=p.PlayerStartConfiguration.SittingOrder,
                    ["kind"]=p.AiType==AIType.Human?"human":"native"};
                if(p.AiType!=AIType.Human){string tag=focus(p);if(!NativeFocus.Valid(tag))throw new InvalidDataException("Unsupported NN industry focus");
                    r["nn_focus"]=tag;r["strategy"]=model.Key;r["backend"]=model.Backend;r["profile"]=model.Profile(tag);
                    r["model_id"]=model.Model;r["export_sha256"]=model.Export;r["execution"]=DifficultyCatalog.Snapshot(difficulty(p));}
                return r;
            }));
            var state=new JObject{["format"]=Format,["runtime"]=model.Backend,["family"]="nn",["rules"]=Wire.Rules,["schema"]=Wire.Version,
                ["game_id"]=metadata.GameId,["created_utc"]=DateTime.UtcNow.ToString("o"),["ready"]=false,
                ["configuration"]=Host.Configuration(metadata.GameStartConfiguration),["assignments"]=rows,["records"]=new JArray()};
            state["nn_search_k"]=searchK;
            state["nn_temperature"]=temperature;
            if(qWeightCap!=NativePackage.DefaultQWeightCap)state["nn_q_weight_cap"]=qWeightCap;
            if(trees!="shared")state["nn_search_trees"]=trees;
            state["assignment_sha256"]=AssignmentHash(state);state["records_sha256"]=Wire.Hash(state["records"]);return state;
        }
        public static JObject Read(GameMetadata metadata,bool pending)
        {
            var s=SaveExtensions.Get(metadata);
            if(MixedGameState.IsMixed(s))return MixedGameState.Read(metadata,pending);
            var model=Model(s);
            if(!Supported(metadata) || (string)s["format"]!=Format || (string)s["runtime"]!=model.Backend || (string)s["family"]!="nn" ||
                (string)s["rules"]!=Wire.Rules || (string)s["schema"]!=Wire.Version || (string)s["game_id"]!=metadata.GameId ||
                (!pending && (bool?)s["ready"]!=true) || !JToken.DeepEquals(s["configuration"],Host.Configuration(metadata.GameStartConfiguration)) ||
                (string)s["assignment_sha256"]!=AssignmentHash(s) || !(s["records"] is JArray) ||
                (string)s["records_sha256"]!=Wire.Hash(s["records"]))throw new InvalidDataException("Incompatible NN table; save preserved");
            SearchK(s);
            Temperature(s);
            QWeightCap(s);
            Trees(s);
            var rows=s["assignments"].ToArray();
            if(rows.Length!=4 || rows.Select(r=>(int)r["color"]).Distinct().Count()!=4)throw new InvalidDataException("Invalid NN seat mapping");
            foreach(var p in metadata.PlayerMetadata) {
                var r=rows.Single(x=>(int)x["color"]==(int)p.PlayerStartConfiguration.Color);bool human=p.AiType==AIType.Human;
                if((int)r["sitting_order"]!=p.PlayerStartConfiguration.SittingOrder || (string)r["kind"]!=(human?"human":"native"))throw new InvalidDataException("Mixed or changed NN table");
                if(human){if(r["execution"]!=null || r["nn_focus"]!=null)throw new InvalidDataException("Unexpected human execution");continue;}
                string focus=Focus(s,(int)p.PlayerStartConfiguration.Color);
                if((string)r["strategy"]!=model.Key || (string)r["backend"]!=model.Backend || (string)r["profile"]!=model.Profile(focus) ||
                    (string)r["model_id"]!=model.Model || (string)r["export_sha256"]!=model.Export)throw new InvalidDataException("Saved NN model differs");
                DifficultyCatalog.Read(r["execution"]);
            }
            return s;
        }
        public static JObject Clock(JObject state,JObject view,string historyHash)
        {
            var c=view["context"];
            return state["records"].OfType<JObject>().LastOrDefault(r=>(int?)r["revision"]==(int)c["revision"] &&
                (int?)r["actor"]==(int)view["seat"] && (string)r["era"]==(string)c["era"] && (int?)r["round"]==(int)c["round"] &&
                (int?)r["turn"]==(int)c["turn"] && (string)r["history_sha256"]==historyHash);
        }
        public static void Record(GameMetadata metadata,JObject view,string historyHash,int remaining,JArray recall)
        {
            var s=Read(metadata,false);var c=view["context"];
            var rows=new JArray(s["records"].Where(r=>(int)r["revision"]<(int)c["revision"]).Select(r=>r.DeepClone()));
            rows.Add(new JObject{["revision"]=c["revision"],["actor"]=view["seat"],["era"]=c["era"],["round"]=c["round"],["turn"]=c["turn"],
                ["history_sha256"]=historyHash,["remaining_ms"]=Math.Max(0,remaining),["recall"]=recall.DeepClone()});
            if(rows.Count>512)throw new InvalidDataException("NN clock journal bound");
            s["records"]=rows;s["records_sha256"]=Wire.Hash(rows);SaveExtensions.Set(metadata,s);
        }
    }
}
