using System;
using System.Diagnostics;
using System.IO;
using System.Linq;
using System.Runtime.InteropServices;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using BrassLegacyAI.Execution;

namespace BrassLegacyAI.Native
{
    // Only the existing scheduler submits jobs. A persistent process retains the
    // model; reads and control writes never hold Unity's main thread.
    public sealed class NativeProcess : IDisposable
    {
        static NativeProcess shared;
        readonly object writes=new object();
        readonly Process process;
        long sequence;
        public readonly NativePackage Package;
        public readonly JObject Readiness;
        public static NativeProcess Shared() { return Shared(16); }
        public static NativeProcess Shared(int searchK)
        { return Shared(searchK,1.0); }
        public static NativeProcess Shared(int searchK,double temperature)
        { return Shared(searchK,temperature,NativeModel.Alpha); }
        public static NativeProcess Shared(int searchK,double temperature,NativeModel model)
        {
            if(!model.Enabled) throw new InvalidOperationException(model.Label+" is disabled. Restore this seat's model to continue.");
            // Only the scheduler's exclusive compute lease selects a worker.
            // Retire the previous seat's process before admitting another model or K.
            if(shared!=null && (shared.Package.ModelSpec!=model || shared.Package.SearchK!=searchK || shared.Package.Temperature!=temperature)){shared.Dispose();shared=null;}
            if(shared==null) shared=new NativeProcess(new NativePackage(model.Location,searchK,temperature));
            if(shared.process.HasExited) {shared.Dispose();shared=null;throw new IOException("Native worker exited; reload the saved game to recover");}
            return shared;
        }
        public NativeProcess(NativePackage package)
        {
            Package=package;
            process=new Process {StartInfo=new ProcessStartInfo {
                FileName=Path.Combine(package.Directory,"brass-ai-local.exe"),
                Arguments="\""+package.PolicyPath+"\" "+package.PolicyHash,
                WorkingDirectory=package.Directory,UseShellExecute=false,CreateNoWindow=true,
                RedirectStandardInput=true,RedirectStandardOutput=true,RedirectStandardError=true }};
            process.StartInfo.EnvironmentVariables["PYTHONPATH"]="";
            try {
                process.Start();
                // Drain diagnostics continuously. Never let a full stderr pipe
                // retain a compute owner or include private input in UI errors.
                process.ErrorDataReceived+=(s,e)=>{};process.BeginErrorReadLine();
                var initial=Task.Run(()=>Read());
                if(!initial.Wait(60000))throw new TimeoutException("Native startup timeout");
                var hello=initial.Result;
                if((long)hello["id"]!=0 || (string)hello["status"]!="ready")throw new IOException("Native readiness failed");
                Readiness=(JObject)hello["data"];
                NativePackage.ValidateAcceptance((JObject)Readiness["utility_acceptance"],Package.ModelManifest);
                if((string)Readiness["backend"]!=package.ModelSpec.Backend || (string)Readiness["build"]["source_sha256"]!=package.Source ||
                    (string)Readiness["model_id"]!=package.ModelSpec.Model || (string)Readiness["export_sha256"]!=package.ModelSpec.Export ||
                    (string)Readiness["method"]!=NativePackage.Method || (int?)Readiness["sessions"]!=1 || ((int?)Readiness["threads"]??0)<1 ||
                    (string)Readiness["provider"]!="CPUExecutionProvider" || (bool?)Readiness["measured_readiness"]["warmup_passed"]!=true)
                    throw new IOException("Native startup identity mismatch");
                if((int?)Readiness["k"]!=package.SearchK || !JToken.DeepEquals(Readiness["simulations"],package.Policy["simulations"]) ||
                    !JToken.DeepEquals(Readiness["c2_by_simulations"],package.Policy["c2_by_simulations"]) ||
                    !JToken.DeepEquals(Readiness["c2_by_q_weight_cap"],package.Policy["c2_by_q_weight_cap"]) ||
                    !JToken.DeepEquals(Readiness["methods"],new JArray(NativePackage.Method,NativePackage.SeparateMethod)) ||
                    !JToken.DeepEquals(Readiness["separate_trees"]?["simulations_per_tree"],package.Policy["separate_trees"]["simulations_per_tree"]) ||
                    (int?)Readiness["deadline_ms_per_simulation"]!=NativeJob.DeadlineMillisecondsPerSimulation)
                    throw new IOException("Native startup search settings mismatch");
                if((double?)Readiness["policy_temperature"]!=package.Temperature || (string)Readiness["temperature_scope"]!="all_nn_policy_evaluations")
                    throw new IOException("Native startup temperature mismatch");
                if((int?)Readiness["delivery_grace_ms"]!=NativeJob.DeliveryGraceMilliseconds || (string)Readiness["host_delivery_reserve_policy"]!="simulations-plus-delivery/1.0.0")
                    throw new IOException("Native startup search/delivery budget mismatch");
                if(!JToken.DeepEquals(Readiness["industry_focuses"],new JArray(package.ModelSpec.Focuses)))
                    throw new IOException("Native industry focus support differs");
                NativeCpu.KeepGameOffPerformanceCores(Readiness["cpu"]);
            } catch {Dispose();throw;}
        }
        JObject Read()
        {
            var stream=process.StandardOutput.BaseStream;var header=Exact(stream,4);int length=BitConverter.ToInt32(header,0);
            if(length<1 || length>1024*1024)throw new IOException("Invalid native frame size");
            var result=JObject.Parse(new UTF8Encoding(false,true).GetString(Exact(stream,length)));
            if((string)result["protocol"]!=NativePackage.Protocol)throw new IOException("Native protocol mismatch");
            return result;
        }
        static byte[] Exact(Stream stream,int length)
        {
            var bytes=new byte[length];int offset=0;
            while(offset<length){int read=stream.Read(bytes,offset,length-offset);if(read==0)throw new EndOfStreamException("Native worker retired transport");offset+=read;}
            return bytes;
        }
        long Write(JObject operation)
        {
            lock(writes) {
                long id=++sequence;
                var request=new JObject{["protocol"]=NativePackage.Protocol,["id"]=id,["request"]=operation};
                var bytes=Encoding.UTF8.GetBytes(request.ToString(Formatting.None));
                if(bytes.Length>1024*1024)throw new InvalidDataException("Native request exceeds bound");
                var stream=process.StandardInput.BaseStream;var header=BitConverter.GetBytes(bytes.Length);
                stream.Write(header,0,header.Length);stream.Write(bytes,0,bytes.Length);stream.Flush();return id;
            }
        }
        public JObject Search(JObject request,CancellationToken cancellation)
        {
            cancellation.ThrowIfCancellationRequested();
            long id=Write(request);long cancelId=0;bool terminal=false;var gate=new object();
            // The worker answers within the turn clock it was sent; past that plus 20 s it is stuck.
            int wait=checked((int)request["deadline_ms"]+20000);
            // Cancellation only sends a control command. It never marks work as
            // complete. The response reader drains the acknowledgement AND the
            // terminal search reply before releasing the scheduler lease.
            using(cancellation.Register(()=>{
                try {lock(gate) {if(!terminal)cancelId=Write(new JObject{["op"]="cancel",["target"]=id});}}
                catch {try{process.Kill();}catch{} }
            })) {
                JObject result=null;long acknowledged=0;
                var read=Task.Run(()=>{
                    while(true){var reply=Read();long replyId=(long)reply["id"];
                        lock(gate) {
                            if(replyId==id) {result=reply;terminal=true;}
                            else if(replyId==cancelId && cancelId>0) acknowledged=replyId;
                            else throw new IOException("Stale native reply");
                            if(result!=null && (cancelId==0 || acknowledged==cancelId))break;
                        }
                    }
                });
                try {if(!read.Wait(wait))throw new TimeoutException("Native worker failed to retire");read.GetAwaiter().GetResult();}
                catch {Terminate();try {read.Wait();}catch{} throw;}
                if(cancellation.IsCancellationRequested)throw new OperationCanceledException(cancellation);
                if((string)result["status"]!="ok" || (bool?)result["data"]["retired"]!=true)throw new IOException("Native search stopped: "+(string)result["data"]["error"]);
                return (JObject)result["data"];
            }
        }
        void Terminate() {try {if(!process.HasExited)process.Kill();process.WaitForExit();}catch{} }
        public void Dispose() {Terminate();process.Dispose();}
    }

    // 1.4.64: on a hybrid CPU the native worker pins itself to the performance cores at High QoS and reports
    // the masks. The game then keeps its own threads on the other cores, so they never compete with a search.
    // This is the game's one direct Windows call. It only narrows this process's affinity, applies once per
    // game session and never fails the game. A worker started later inherits this mask and pins itself again.
    public static class NativeCpu
    {
        [DllImport("kernel32.dll")] static extern IntPtr GetCurrentProcess();
        [DllImport("kernel32.dll",SetLastError=true)] static extern bool SetProcessAffinityMask(IntPtr process,UIntPtr mask);
        static bool applied;
        // The game's mask: every logical processor except the worker's, or null when the worker is not pinned.
        public static ulong? GameMask(JToken cpu)
        {
            var o=cpu as JObject;
            if(o==null || (bool?)o["pinned"]!=true)return null;
            ulong performance,system;
            try {performance=(ulong)o["performance_mask"];system=(ulong)o["system_mask"];} catch(Exception) {return null;}
            ulong rest=system&~performance;
            if(performance==0 || (performance&~system)!=0 || rest==0)return null;
            return rest;
        }
        public static void KeepGameOffPerformanceCores(JToken cpu)
        {
            if(applied)return;
            var mask=GameMask(cpu);
            if(mask==null)return;
            try {applied=SetProcessAffinityMask(GetCurrentProcess(),new UIntPtr(mask.Value));} catch(Exception) {}
        }
    }

    public sealed class NativeJob : IAiExecutionBackend
    {
        public const int DeliveryGraceMilliseconds=1000;
        public const int CommitHeadroomMilliseconds=100;
        // 1.4.65: the search stops at its last completed halving round if it reaches this cap.
        public const int DeadlineMillisecondsPerSimulation=4;
        readonly JObject request;
        readonly Stopwatch clock;
        readonly int deadline;
        readonly int searchK;
        readonly double temperature;
        // 1.4.69: the seat's Q-weight cap and search ("shared" or "separate").
        readonly int qWeightCap;
        readonly string trees;
        readonly NativeModel model;
        NativeProcess worker;
        JObject validationView,validationComposition;
        string validationLifetime;
        long validationGeneration,validationRequest;
        int commitThread;
        public NativeValidation FirstActionValidation {get;private set;}
        // Called by Unity before submission. Only detached JSON and scalar
        // identity cross the scheduler boundary; no live Host/app is retained.
        public void PrepareFirstActionValidation(JObject view,JObject composition,string lifetime,long generation,long requestNumber)
        {
            if(commitThread!=0 || Result!=null)throw new InvalidOperationException("Validation already configured or search completed");
            validationView=(JObject)view.DeepClone();validationComposition=(JObject)composition.DeepClone();
            validationLifetime=lifetime;validationGeneration=generation;validationRequest=requestNumber;
            commitThread=Thread.CurrentThread.ManagedThreadId;
        }
        public string FailureBundle {get;private set;}
        public JObject Result {get;private set;}
        public double ResponseReceivedMilliseconds {get;private set;}=-1;
        public int DeadlineMilliseconds {get{return deadline;}}
        public double DeliveryDeadlineMilliseconds {get{return ResponseReceivedMilliseconds<0?deadline:Math.Min(deadline,ResponseReceivedMilliseconds+DeliveryGraceMilliseconds);}}
        // The turn clock of an NN seat: the search cap, then the delivery grace.
        public static int TurnMilliseconds(int simulations)
        {
            if(!NativePackage.ValidSimulations(simulations))throw new ArgumentOutOfRangeException("simulations");
            return checked(simulations*DeadlineMillisecondsPerSimulation+DeliveryGraceMilliseconds);
        }
        public string Name {get{return model.Backend;}}
        // A whole fresh turn clock for the request's simulations.
        public static NativeJob ForTurn(JObject request,Stopwatch clock,int searchK,double temperature)
        {return ForTurn(request,clock,searchK,temperature,NativePackage.DefaultQWeightCap,"shared");}
        public static NativeJob ForTurn(JObject request,Stopwatch clock,int searchK,double temperature,int qWeightCap,string trees)
        {return new NativeJob(request,clock,TurnMilliseconds((int)request["simulations"]),searchK,temperature,qWeightCap,trees);}
        public static NativeJob WithDeadline(JObject request,Stopwatch clock,int deadlineMilliseconds,int searchK,double temperature)
        {return WithDeadline(request,clock,deadlineMilliseconds,searchK,temperature,NativePackage.DefaultQWeightCap,"shared");}
        public static NativeJob WithDeadline(JObject request,Stopwatch clock,int deadlineMilliseconds,int searchK,double temperature,int qWeightCap,string trees)
        {return new NativeJob(request,clock,deadlineMilliseconds,searchK,temperature,qWeightCap,trees);}
        NativeJob(JObject request,Stopwatch clock,int deadline,int searchK,double temperature,int qWeightCap,string trees)
        {
            if(request["simulations"]?.Type!=JTokenType.Integer || deadline<0 || deadline>TurnMilliseconds((int)request["simulations"]))throw new ArgumentOutOfRangeException("deadline");
            if(!NativePackage.ValidSearchK(searchK))throw new ArgumentOutOfRangeException("searchK");
            if(!NativePackage.ValidTemperature(temperature))throw new ArgumentOutOfRangeException("temperature");
            if(!NativePackage.ValidQWeightCap(qWeightCap))throw new ArgumentOutOfRangeException("qWeightCap");
            if(!NativePackage.ValidTrees(trees))throw new ArgumentOutOfRangeException("trees");
            this.request=(JObject)request.DeepClone();this.clock=clock;this.deadline=deadline;this.searchK=searchK;
            this.temperature=temperature;this.qWeightCap=qWeightCap;this.trees=trees;
            this.request["method"]=NativePackage.MethodFor(trees);
            this.request["q_weight_cap"]=qWeightCap;
            model=NativeModel.FromProfile((string)this.request["ticket"]["profile"]);
        }
        public Task ExecuteAsync(CancellationToken cancellation)
        {
            try { return Execute(cancellation); }
            catch(OperationCanceledException) { throw; }
            catch(Exception error) { RecordFailure("native-search",error.ToString(),null);throw; }
        }
        public void RecordFailure(string stage,string error,string[] path)
        {
            if(FailureBundle!=null)return;
            FailureBundle=NativeFailureBundle.Write(NativeFailureBundle.Location,request,Result,worker?.Package.Policy,
                worker?.Package.ModelManifest,worker?.Readiness,stage,error,clock.Elapsed.TotalMilliseconds,path);
        }
        Task Execute(CancellationToken cancellation)
        {
            // ExecuteAsync is invoked on the scheduler's pool task.
            cancellation.ThrowIfCancellationRequested();worker=NativeProcess.Shared(searchK,1.0,model);cancellation.ThrowIfCancellationRequested();
            if(temperature!=1.0) {
                if((bool?)worker.Readiness["request_policy_temperature"]!=true)throw new IOException("Native worker lacks opening temperature support");
                request["policy_temperature"]=temperature;
            }
            if(!clock.IsRunning)clock.Start();
            request["deadline_ms"]=Math.Max(0,deadline-(long)Math.Ceiling(clock.Elapsed.TotalMilliseconds));
            request["ticket"]["source_sha256"]=worker.Package.Source;
            Result=worker.Search(request,cancellation);
            ResponseReceivedMilliseconds=clock.Elapsed.TotalMilliseconds;
            if(clock.Elapsed.TotalMilliseconds>=deadline)throw new TimeoutException("Native response exceeded the original search-plus-delivery deadline");
            if(!JToken.DeepEquals(Result["ticket"],request["ticket"]) || (string)Result["model_id"]!=model.Model ||
                (string)Result["export_sha256"]!=model.Export || (string)Result["backend"]!=Name)
                throw new IOException("Native response belongs to a different game/request/model");
            if((int?)Result["requested_k"]!=searchK)throw new IOException("Native response used a different search K");
            if((int?)Result["simulations"]!=(int)request["simulations"] || (string)Result["method"]!=NativePackage.MethodFor(trees) ||
                (int?)Result["q_weight_cap"]!=qWeightCap)
                throw new IOException("Native response used a different search");
            if((double?)Result["policy_temperature"]!=temperature || (string)Result["temperature_scope"]!="all_nn_policy_evaluations")
                throw new IOException("Native response used a different NN temperature");
            if(validationView!=null) {
                var ticket=(JObject)request["ticket"];
                var first=NativeInput.Actions(Result).First();
                var binding=NativeValidation.Binding(validationLifetime,(string)ticket["game_instance"],(string)ticket["game_id"],
                    validationGeneration,validationRequest,0,(int)ticket["revision"],(int)ticket["actor"],"action",Result);
                var validation=new NativeValidation(validationView,validationComposition,first,binding,commitThread);
                validation.ExecuteAsync(cancellation).GetAwaiter().GetResult();
                cancellation.ThrowIfCancellationRequested();FirstActionValidation=validation;
            }
            return Task.FromResult(0);
        }
    }
}
